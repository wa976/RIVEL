"""UnAV-100 with one-second ImageBind features.

Videos have up to max_seq_len segments and can contain several events at once.
event_mask [T, 100] holds the multi-label annotation, and segment_labels [T]
keeps the first active class of each segment (100 = background).
"""
import os

import pandas as pd
import torch
from torch.utils.data import Dataset

from config_unav import cfg


UNAV100_CLASSES = [
    "airplane flyby", "ambulance siren", "auto racing", "baby babbling",
    "baby crying", "baby laughter", "basketball bounce", "beat boxing",
    "bird chirping", "bull bellowing", "car passing by", "cat meowing",
    "chainsawing trees", "child singing", "church bell ringing", "dog barking",
    "dog howling", "driving buses", "driving motorcycle", "engine knocking",
    "female singing", "fire truck siren", "fireworks banging", "frog croaking",
    "hair dryer drying", "hammering nails", "helicopter", "horse clip-clop",
    "kid speaking", "lawn mowing", "lions roaring", "machine gun shooting",
    "male singing", "man speaking", "orchestra", "people battle cry",
    "people burping", "people cheering", "people clapping", "people coughing",
    "people crowd", "people eating", "people laughing", "people nose blowing",
    "people running", "people shouting", "people slapping", "people slurping",
    "people sneezing", "people sobbing", "people whispering", "people whistling",
    "playing accordion", "playing acoustic guitar", "playing badminton",
    "playing banjo", "playing base guitar", "playing cello", "playing clarinet",
    "playing cornet", "playing drum kit", "playing electronic organ", "playing erhu",
    "playing flute", "playing harmonica", "playing harp", "playing piano",
    "playing saxophone", "playing snare drum", "playing synthesizer", "playing tabla",
    "playing table tennis", "playing tennis", "playing trombone", "playing trumpet",
    "playing ukulele", "playing violin", "playing volleyball", "playing zither",
    "police car siren", "raining", "rope skipping", "sailing", "sea waves",
    "sheep bleating", "singing choir", "skateboarding", "skidding",
    "striking bowling", "tap dancing", "telephone bell ringing", "thunder",
    "train horning", "train wheels squealing", "typing on computer keyboard",
    "vacuum cleaner cleaning floors", "vehicle honking", "water burbling",
    "wind noise", "woman speaking",
]

CLASS_TO_ID = {name: i for i, name in enumerate(UNAV100_CLASSES)}


class UnAV100Dataset(Dataset):
    def __init__(self, split="train", max_seq_len=60, segment_dur=1.0):
        self.split = split
        self.max_seq_len = max_seq_len
        self.segment_dur = segment_dur
        self.num_classes = cfg.NUM_CLASSES
        self.bg_flag = cfg.BG_CLASS_ID
        self.feature_dir = cfg.FEATURE_DIR
        self.text_list = UNAV100_CLASSES + ["other"]

        split_name = "validation" if split == "val" else split
        ann_path = os.path.join(cfg.ANNOTATION_DIR, f"{split_name}.parquet")
        ann_df = pd.read_parquet(ann_path)

        self.videos = []
        for vid, group in ann_df.groupby("video_id"):
            feat_path = os.path.join(self.feature_dir, f"{vid}.pt")
            if not os.path.exists(feat_path):
                continue
            events = []
            for _, row in group.iterrows():
                cls_name = row["event_label"]
                if cls_name not in CLASS_TO_ID:
                    continue
                t_start, t_end = row["timestamp"]
                events.append({
                    "class_id": CLASS_TO_ID[cls_name],
                    "class_name": cls_name,
                    "start": t_start,
                    "end": t_end,
                })
            if events:
                self.videos.append({
                    "video_id": vid,
                    "duration": group.iloc[0]["duration"],
                    "events": events,
                })

        text_path = os.path.join(self.feature_dir, "text_features.pt")
        if os.path.exists(text_path):
            text_data = torch.load(text_path, map_location="cpu")
            self.text_features = text_data["features"]
        else:
            self.text_features = None

        print(f"UnAV100Dataset [{split}]: {len(self.videos)} videos loaded")

    def __len__(self):
        return len(self.videos)

    def __getitem__(self, idx):
        video = self.videos[idx]
        vid = video["video_id"]
        duration = video["duration"]
        events = video["events"]

        feat_data = torch.load(
            os.path.join(self.feature_dir, f"{vid}.pt"), map_location="cpu"
        )
        audio_feat = feat_data["audio"]
        visual_feat = feat_data["visual"]
        T = min(audio_feat.shape[0], self.max_seq_len)
        audio_feat = audio_feat[:T]
        visual_feat = visual_feat[:T]

        event_mask = torch.zeros(T, self.num_classes)
        for ev in events:
            cid = ev["class_id"]
            seg_start = int(ev["start"] / self.segment_dur)
            seg_end = min(int(ev["end"] / self.segment_dur) + 1, T)
            event_mask[seg_start:seg_end, cid] = 1.0

        segment_labels = torch.full((T,), self.bg_flag, dtype=torch.long)
        for t in range(T):
            active = event_mask[t].nonzero(as_tuple=True)[0]
            if len(active) > 0:
                segment_labels[t] = active[0]

        category_ids = list(set(ev["class_id"] for ev in events))

        avc_labels = (event_mask.sum(dim=-1) > 0).float()

        return {
            "audio_features": audio_feat,
            "visual_features": visual_feat,
            "text_features": self.text_features,
            "event_mask": event_mask,
            "segment_labels": segment_labels,
            "avc_labels": avc_labels,
            "category_ids": category_ids,
            "length": T,
            "video_id": vid,
        }


def collate_fn(batch):
    """Pad to the longest video in the batch."""
    max_len = max(item["length"] for item in batch)
    batch_size = len(batch)

    audio_batch = torch.zeros(batch_size, max_len, 1024)
    visual_batch = torch.zeros(batch_size, max_len, 1024)
    event_mask_batch = torch.zeros(batch_size, max_len, cfg.NUM_CLASSES)
    segment_labels_batch = torch.full((batch_size, max_len), cfg.BG_CLASS_ID, dtype=torch.long)
    avc_labels_batch = torch.zeros(batch_size, max_len)
    lengths = torch.zeros(batch_size, dtype=torch.long)
    padding_mask = torch.zeros(batch_size, max_len, dtype=torch.bool)

    text_features = batch[0]["text_features"]
    category_ids_list = []
    video_ids = []

    for i, item in enumerate(batch):
        T = item["length"]
        audio_batch[i, :T] = item["audio_features"]
        visual_batch[i, :T] = item["visual_features"]
        event_mask_batch[i, :T] = item["event_mask"]
        segment_labels_batch[i, :T] = item["segment_labels"]
        avc_labels_batch[i, :T] = item["avc_labels"]
        lengths[i] = T
        padding_mask[i, :T] = True
        category_ids_list.append(item["category_ids"])
        video_ids.append(item["video_id"])

    return {
        "audio_features": audio_batch,
        "visual_features": visual_batch,
        "text_features": text_features,
        "event_mask": event_mask_batch,
        "segment_labels": segment_labels_batch,
        "avc_labels": avc_labels_batch,
        "lengths": lengths,
        "padding_mask": padding_mask,
        "category_ids": category_ids_list,
        "video_ids": video_ids,
    }
