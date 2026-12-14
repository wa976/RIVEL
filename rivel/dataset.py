import os.path as osp

import pandas as pd
import torch
from torch.utils.data import Dataset

from config import cfg


class OVAVEDataset(Dataset):
    def __init__(self, split, eval_data_type="total", debug=False):
        meta_df = pd.read_csv(cfg.META_CSV_PATH)
        self.split = split
        self.eval_data_type = {
            "seen": "close",
            "unseen": "open",
        }.get(eval_data_type, eval_data_type)
        self.debug = debug
        self.feature_cache_dir = cfg.FEATURE_CACHE_DIR

        self.split_meta_df = meta_df[meta_df["split"] == self.split]
        if self.split in ["val", "test"] and self.eval_data_type != "total":
            self.split_meta_df = self.split_meta_df[
                self.split_meta_df["cls_type"] == self.eval_data_type
            ]

        if self.debug:
            self.split_meta_df = self.split_meta_df.tail(32)

        text_cache_name = (
            "text_train_with_other.pt"
            if self.split == "train"
            else "text_total_with_other.pt"
        )

        text_cache_path = osp.join(self.feature_cache_dir, text_cache_name)
        if not osp.isfile(text_cache_path):
            raise FileNotFoundError(
                f"Missing cached text features: {text_cache_path}. "
                "Run feature extraction / text cache creation first."
            )

        text_cache = torch.load(text_cache_path, map_location="cpu")
        self.text_features = text_cache["text_features"].float()
        self.text_list = text_cache["text_list"]
        self.bg_flag = len(self.text_list) - 1

    def __len__(self):
        return len(self.split_meta_df)

    def __getitem__(self, idx):
        row = self.split_meta_df.iloc[idx]
        category = row["cls_name"]
        vid_name = row["vid_name"]
        feature_path = osp.join(self.feature_cache_dir, self.split, category, f"{vid_name}.pt")
        if not osp.isfile(feature_path):
            raise FileNotFoundError(
                f"Missing cached feature file: {feature_path}. "
                "Run extract_features.py first."
            )

        sample = torch.load(feature_path, map_location="cpu")
        segment_fg_labels = sample["segment_fg_labels"].long()
        full_label = segment_fg_labels.clone()
        full_label[full_label < 0] = self.bg_flag

        return (
            sample["audio_feature"].float(),
            sample["vision_feature"].float(),
            self.text_features,
            full_label.long(),
            segment_fg_labels.long(),
            sample["avc_label"].float(),
            sample["category_label"].long(),
            vid_name,
        )
