"""ImageBind text features of the VGGSound classes that are not in OV-AVEBench.

    python analysis/vocab_text_features.py --vggsound_csv /path/to/vggsound.csv
"""
import argparse
import csv

import torch

from common import VOCAB_FEATURES

from config import cfg
from imagebind import data as ibd
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

parser = argparse.ArgumentParser()
parser.add_argument("--vggsound_csv", required=True)
args = parser.parse_args()

ov = [r[0] for r in csv.reader(open(cfg.TOTAL_CLOSE_OPEN_CATEGORY_CSV_PATH)) if r and r[0] != "other"]
vgg = sorted({row[2].strip() for row in csv.reader(open(args.vggsound_csv)) if len(row) >= 3})
extra = [c for c in vgg if c not in set(ov)]
print(f"VGGSound classes {len(vgg)} | OV-AVEBench classes {len(ov)} | distractors {len(extra)}")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
model = imagebind_model.imagebind_huge(pretrained=True).to(DEVICE).eval()


@torch.no_grad()
def encode(names):
    out = []
    for i in range(0, len(names), 64):
        tokens = ibd.load_and_transform_text(names[i:i + 64], DEVICE)
        out.append(model({ModalityType.TEXT: tokens})[ModalityType.TEXT].float().cpu())
    return torch.cat(out)


VOCAB_FEATURES.parent.mkdir(parents=True, exist_ok=True)
torch.save({"names": extra, "text_features": encode(extra)}, VOCAB_FEATURES)
print(f"saved {VOCAB_FEATURES}")
