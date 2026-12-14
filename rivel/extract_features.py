import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from config import cfg
from imagebind import data as imagebind_data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType


class OVAVERawDataset(Dataset):
    def __init__(self, split, debug=False):
        metadata = pd.read_csv(cfg.META_CSV_PATH)
        self.metadata = metadata[metadata["split"] == split]
        if debug:
            self.metadata = self.metadata.tail(32)

        with open(cfg.ANNO_JSON_PATH, encoding="utf-8") as file:
            self.annotations = json.load(file)

        self.split = split
        self.raw_data_dir = Path(cfg.DATA_BASE_DIR)
        category_file = (
            cfg.TRAIN_CLOSE_CATEGORY_CSV_PATH
            if split == "train"
            else cfg.TOTAL_CLOSE_OPEN_CATEGORY_CSV_PATH
        )
        self.text_list = pd.read_csv(category_file, header=None)[0].tolist()
        self.background_id = len(self.text_list) - 1

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, index):
        row = self.metadata.iloc[index]
        category = row["cls_name"]
        video_id = row["vid_name"]

        audio_path = (
            self.raw_data_dir
            / self.split
            / "audio"
            / category
            / f"{video_id}.wav"
        )
        frame_dir = (
            self.raw_data_dir
            / self.split
            / "video"
            / category
            / video_id
        )
        frame_paths = sorted(frame_dir.iterdir())
        if len(frame_paths) != 10:
            raise ValueError(
                f"Expected 10 frames for {video_id}, found {len(frame_paths)}"
            )

        audio = imagebind_data.load_and_transform_audio_data([str(audio_path)])
        vision = imagebind_data.load_and_transform_vision_data(
            [str(path) for path in frame_paths]
        )

        avc_label = torch.tensor(
            json.loads(self.annotations[video_id]["label"]),
            dtype=torch.float32,
        )
        segment_labels = torch.full((len(avc_label),), -1, dtype=torch.long)
        if avc_label.sum() == 0:
            category_id = self.background_id
        else:
            category_id = self.text_list.index(category)
            segment_labels[avc_label == 1] = category_id

        return (
            audio,
            vision,
            avc_label,
            torch.tensor([category_id], dtype=torch.long),
            segment_labels,
            category,
            video_id,
        )


def extract_text_features(model, device):
    output_dir = Path(cfg.FEATURE_CACHE_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)
    specifications = [
        ("text_train_with_other.pt", cfg.TRAIN_CLOSE_CATEGORY_CSV_PATH),
        ("text_total_with_other.pt", cfg.TOTAL_CLOSE_OPEN_CATEGORY_CSV_PATH),
    ]
    for filename, category_file in specifications:
        text_list = pd.read_csv(category_file, header=None)[0].tolist()
        text_inputs = imagebind_data.load_and_transform_text(text_list).to(device)
        with torch.no_grad():
            embeddings = model({ModalityType.TEXT: text_inputs})
        torch.save(
            {
                "text_list": text_list,
                "text_features": embeddings[ModalityType.TEXT].cpu(),
            },
            output_dir / filename,
        )


def extract_split(model, split, device, batch_size, debug):
    dataset = OVAVERawDataset(split, debug=debug)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    output_root = Path(cfg.FEATURE_CACHE_DIR)

    for batch in loader:
        (
            audio,
            vision,
            avc_labels,
            category_labels,
            segment_labels,
            categories,
            video_ids,
        ) = batch
        with torch.no_grad():
            embeddings = model(
                {
                    ModalityType.AUDIO: audio.squeeze(1).to(device),
                    ModalityType.VISION: vision.to(device),
                }
            )

        audio_features = embeddings[ModalityType.AUDIO].cpu()
        vision_features = embeddings[ModalityType.VISION].cpu()
        for index, video_id in enumerate(video_ids):
            category = categories[index]
            output_dir = output_root / split / category
            output_dir.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "audio_feature": audio_features[index],
                    "vision_feature": vision_features[index],
                    "avc_label": avc_labels[index],
                    "category_label": category_labels[index],
                    "segment_fg_labels": segment_labels[index],
                    "category": category,
                    "vid_name": video_id,
                },
                output_dir / f"{video_id}.pt",
            )


def main():
    parser = argparse.ArgumentParser(
        description="Extract ImageBind-Huge features for RIVEL."
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=("train", "val", "test"),
        default=("train", "val", "test"),
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = imagebind_model.imagebind_huge(pretrained=True).to(device).eval()
    extract_text_features(model, device)
    for split in args.splits:
        extract_split(
            model,
            split,
            device,
            batch_size=args.batch_size,
            debug=args.debug,
        )


if __name__ == "__main__":
    main()
