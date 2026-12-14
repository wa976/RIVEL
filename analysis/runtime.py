"""Inference time per video at batch size 1, including ImageBind (Supp. Appendix H).

Reads the raw test videos from data/raw.
"""
import csv
import time
from pathlib import Path

import torch

from common import DEVICE, checkpoint_path, load_model
from config import cfg
from imagebind import data as ibd
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

N, WARMUP = 40, 5


def sync():
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()


def main():
    rows = [r for r in csv.DictReader(open(cfg.META_CSV_PATH)) if r["split"] == "test"][::140][:N]
    encoder = imagebind_model.imagebind_huge(pretrained=True).to(DEVICE).eval()
    rivel = load_model(checkpoint_path(123))
    text = torch.load(Path(cfg.FEATURE_CACHE_DIR) / "text_total_with_other.pt")["text_features"].float().to(DEVICE)
    bg = len(text) - 1
    times = {"preprocessing": [], "ImageBind": [], "RIVEL": []}
    for i, r in enumerate(rows):
        base = Path(cfg.DATA_BASE_DIR) / "test"
        t0 = time.time()
        audio = ibd.load_and_transform_audio_data([str(base / "audio" / r["cls_name"] / f"{r['vid_name']}.wav")])
        frames = sorted(str(p) for p in (base / "video" / r["cls_name"] / r["vid_name"]).glob("*.jpg"))
        vision = ibd.load_and_transform_vision_data(frames)
        with torch.no_grad():
            sync()
            t1 = time.time()
            emb = encoder({ModalityType.AUDIO: audio.squeeze(0).to(DEVICE), ModalityType.VISION: vision.to(DEVICE)})
            sync()
            t2 = time.time()
            rivel(emb[ModalityType.AUDIO][None], emb[ModalityType.VISION][None], text, bg)
            sync()
            t3 = time.time()
        if i >= WARMUP:
            for key, t in zip(times, (t1 - t0, t2 - t1, t3 - t2)):
                times[key].append(t)
    ms = {k: sum(v) / len(v) * 1000 for k, v in times.items()}
    print(" | ".join(f"{k} {v:.0f} ms" for k, v in ms.items()) + f" | total {sum(ms.values()) / 1000:.2f} s per video")
    print(f"ImageBind-Huge parameters: {sum(p.numel() for p in encoder.parameters()) / 1e6:.0f}M | "
          f"RIVEL trainable parameters: {sum(p.numel() for p in rivel.parameters()) / 1e6:.2f}M")


if __name__ == "__main__":
    main()
