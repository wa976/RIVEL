"""AVE dataset. AVE_DIR holds trainSet.txt, valSet.txt, testSet.txt and the videos in AVE/."""

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rivel"))
sys.path.insert(0, str(ROOT / "analysis"))

AVE_DIR = Path(os.environ.get("AVE_DIR", ROOT / "data" / "ave"))
FEAT_DIR = Path(os.environ.get("AVE_FEAT_DIR", AVE_DIR / "imagebind_features"))
AVE_CLASSES = [
    "Accordion", "Acoustic guitar", "Baby cry, infant cry", "Banjo", "Bark",
    "Bus", "Cat", "Chainsaw", "Church bell", "Clock",
    "Female speech, woman speaking", "Fixed-wing aircraft, airplane", "Flute",
    "Frying (food)", "Goat", "Helicopter", "Horse",
    "Male speech, man speaking", "Mandolin", "Motorcycle",
    "Race car, auto racing", "Rodents, rats, mice", "Shofar",
    "Toilet flush", "Train horn", "Truck", "Ukulele", "Violin, fiddle",
]
BG = 28  # background


def text_features():
    return torch.load(FEAT_DIR / "text_features.pt", map_location="cpu")["features"].float()


class AVEDataset(Dataset):
    """Returns the same items as rivel/dataset.py."""

    def __init__(self, split="train"):
        name = {"train": "trainSet.txt", "val": "valSet.txt", "test": "testSet.txt"}[split]
        self.text_features = text_features()
        self.bg_flag = BG
        self.samples = []
        for line in open(AVE_DIR / name):
            parts = line.strip().split("&")
            if len(parts) < 5 or parts[0] not in AVE_CLASSES:
                continue
            path = FEAT_DIR / f"{parts[1]}.pt"
            if path.is_file():
                self.samples.append((AVE_CLASSES.index(parts[0]), int(parts[3]), int(parts[4]), path, parts[0]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        cat, start, end, path, _ = self.samples[idx]
        feat = torch.load(path, map_location="cpu")
        audio, visual = feat["audio"][:10], feat["visual"][:10]
        audio = F.pad(audio, (0, 0, 0, 10 - audio.shape[0]))
        visual = F.pad(visual, (0, 0, 0, 10 - visual.shape[0]))
        full = torch.full((10,), BG, dtype=torch.long)
        avc = torch.zeros(10)
        full[start:min(end, 10)] = cat
        avc[start:min(end, 10)] = 1.0
        return audio, visual, self.text_features, full, torch.tensor(0), avc, torch.tensor([cat]), path.stem
