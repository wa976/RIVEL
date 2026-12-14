"""UnAV-100 restricted to the seen classes of a split (training and checkpoint selection).

Videos with any unseen event are dropped, and the text features contain the
seen classes and background only.
"""
import torch
from torch.utils.data import Dataset

from dataloader_unav100 import UnAV100Dataset


class UnAV100SeenDataset(Dataset):
    def __init__(self, split, spec, max_seq_len=60, segment_dur=1.0):
        self.spec = spec
        self.base = UnAV100Dataset(split=split, max_seq_len=max_seq_len, segment_dur=segment_dur)
        self.num_classes = self.spec.num_seen
        self.bg_flag = self.spec.seen_bg
        self.text_features = self.base.text_features[self.spec.seen_rows].contiguous()

        keep = []
        for i, v in enumerate(self.base.videos):
            if all(not self.spec.is_unseen(ev["class_id"]) for ev in v["events"]):
                keep.append(i)
        self.indices = keep
        n_drop = len(self.base.videos) - len(keep)
        print(f"UnAV100SeenDataset [{split}/{self.spec.name}]: {len(keep)} kept, "
              f"{n_drop} dropped (unseen events) | vocab={self.num_classes}+bg")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        item = self.base[self.indices[idx]]
        em = item["event_mask"][:, self.spec.seen]
        T = em.shape[0]
        seg = torch.full((T,), self.bg_flag, dtype=torch.long)
        for t in range(T):
            act = em[t].nonzero(as_tuple=True)[0]
            if len(act) > 0:
                seg[t] = act[0]
        category_ids = sorted({self.spec.old2new[c] for c in item["category_ids"]})
        return {
            "audio_features": item["audio_features"],
            "visual_features": item["visual_features"],
            "text_features": self.text_features,
            "event_mask": em,
            "segment_labels": seg,
            "avc_labels": item["avc_labels"],
            "category_ids": category_ids,
            "length": item["length"],
            "video_id": item["video_id"],
        }


def make_collate_seen(num_classes, bg_flag):
    def collate_seen(batch):
        max_len = max(item["length"] for item in batch)
        B = len(batch)
        audio = torch.zeros(B, max_len, 1024)
        visual = torch.zeros(B, max_len, 1024)
        event_mask = torch.zeros(B, max_len, num_classes)
        seg = torch.full((B, max_len), bg_flag, dtype=torch.long)
        avc = torch.zeros(B, max_len)
        lengths = torch.zeros(B, dtype=torch.long)
        padding_mask = torch.zeros(B, max_len, dtype=torch.bool)
        text_features = batch[0]["text_features"]
        cat_ids, vids = [], []
        for i, it in enumerate(batch):
            T = it["length"]
            audio[i, :T] = it["audio_features"]
            visual[i, :T] = it["visual_features"]
            event_mask[i, :T] = it["event_mask"]
            seg[i, :T] = it["segment_labels"]
            avc[i, :T] = it["avc_labels"]
            lengths[i] = T
            padding_mask[i, :T] = True
            cat_ids.append(it["category_ids"])
            vids.append(it["video_id"])
        return {
            "audio_features": audio, "visual_features": visual,
            "text_features": text_features, "event_mask": event_mask,
            "segment_labels": seg, "avc_labels": avc, "lengths": lengths,
            "padding_mask": padding_mask, "category_ids": cat_ids, "video_ids": vids,
        }
    return collate_seen
