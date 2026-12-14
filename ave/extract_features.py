"""ImageBind features of AVE, with the same preprocessing as OV-AVEBench. Needs ffmpeg."""

import shutil
import subprocess
import tempfile
from pathlib import Path

import torch

from ave_data import AVE_CLASSES, AVE_DIR, FEAT_DIR

import imagebind.data as ib_data
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
SEGMENTS = 10


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *args], capture_output=True, timeout=60)


@torch.no_grad()
def main():
    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    model = imagebind_model.imagebind_huge(pretrained=True).eval().to(DEVICE)

    labels = AVE_CLASSES + ["other"]
    tokens = ib_data.load_and_transform_text(labels, DEVICE)
    text = model({ModalityType.TEXT: tokens})[ModalityType.TEXT].cpu()
    torch.save({"features": text, "class_names": labels}, FEAT_DIR / "text_features.pt")

    videos = sorted((AVE_DIR / "AVE").glob("*.mp4"))
    failed = 0
    for i, video in enumerate(videos):
        out = FEAT_DIR / f"{video.stem}.pt"
        if out.is_file():
            continue
        tmp = Path(tempfile.mkdtemp())
        try:
            audio = tmp / "audio.wav"
            ffmpeg("-i", str(video), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "-t", "10", str(audio))
            ffmpeg("-i", str(video), "-vf", "fps=1", "-t", "10", str(tmp / "frame_%04d.jpg"))
            frames = [tmp / f"frame_{t + 1:04d}.jpg" for t in range(SEGMENTS)]
            present = [f for f in frames if f.is_file()]
            if not present or not audio.is_file():
                failed += 1
                continue
            frames = [str(f if f.is_file() else present[0]) for f in frames]
            audio_in = ib_data.load_and_transform_audio_data([str(audio)]).squeeze(0).to(DEVICE)
            vision_in = ib_data.load_and_transform_vision_data(frames).to(DEVICE)
            torch.save({
                "audio": model({ModalityType.AUDIO: audio_in})[ModalityType.AUDIO].cpu(),
                "visual": model({ModalityType.VISION: vision_in})[ModalityType.VISION].cpu(),
            }, out)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(videos)} videos, {failed} failed", flush=True)
    print(f"done: {len(videos)} videos, {failed} failed")


if __name__ == "__main__":
    main()
