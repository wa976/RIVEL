"""ImageBind features of UnAV-100, one audio clip and one frame per second.

    python extract_imagebind_features_unav.py [--max_videos N]
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd
import torch

PROJECT_CODE = Path(__file__).resolve().parents[1] / "rivel"
sys.path.insert(0, str(PROJECT_CODE))
from imagebind.models import imagebind_model
from imagebind.models.imagebind_model import ModalityType
import imagebind.data as ib_data

from config_unav import cfg

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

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


def extract_audio_segments(video_path, duration, segment_dur=1.0):
    tmpdir = tempfile.mkdtemp()
    audio_path = os.path.join(tmpdir, "audio.wav")

    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1",
        "-loglevel", "error", audio_path
    ]
    subprocess.run(cmd, capture_output=True)

    if not os.path.exists(audio_path):
        return None, tmpdir

    n_segments = int(duration / segment_dur)
    segment_paths = []
    for i in range(n_segments):
        seg_path = os.path.join(tmpdir, f"seg_{i:04d}.wav")
        t_start = i * segment_dur
        cmd = [
            "ffmpeg", "-y", "-i", audio_path,
            "-ss", str(t_start), "-t", str(segment_dur),
            "-loglevel", "error", seg_path
        ]
        subprocess.run(cmd, capture_output=True)
        if os.path.exists(seg_path):
            segment_paths.append(seg_path)
        else:
            segment_paths.append(None)

    return segment_paths, tmpdir


def extract_video_frames(video_path, duration, segment_dur=1.0):
    tmpdir = tempfile.mkdtemp()
    n_segments = int(duration / segment_dur)
    frame_paths = []

    for i in range(n_segments):
        t_mid = i * segment_dur + segment_dur / 2
        frame_path = os.path.join(tmpdir, f"frame_{i:04d}.jpg")
        cmd = [
            "ffmpeg", "-y", "-i", video_path,
            "-ss", str(t_mid), "-vframes", "1",
            "-loglevel", "error", frame_path
        ]
        subprocess.run(cmd, capture_output=True)
        if os.path.exists(frame_path):
            frame_paths.append(frame_path)
        else:
            frame_paths.append(None)

    return frame_paths, tmpdir


def cleanup_tmpdir(tmpdir):
    import shutil
    if tmpdir and os.path.exists(tmpdir):
        shutil.rmtree(tmpdir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_videos", type=int, default=0)
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()

    os.makedirs(cfg.FEATURE_DIR, exist_ok=True)

    print("Loading ImageBind model...")
    model = imagebind_model.imagebind_huge(pretrained=True)
    model.eval()
    model.to(DEVICE)

    text_list = UNAV100_CLASSES + ["other"]
    text_path = os.path.join(cfg.FEATURE_DIR, "text_features.pt")
    if not os.path.exists(text_path):
        print(f"Extracting text features for {len(text_list)} classes...")
        text_tensor = ib_data.load_and_transform_text(text_list, DEVICE)
        if not isinstance(text_tensor, torch.Tensor):
            text_tensor = torch.tensor(text_tensor)
        text_tensor = text_tensor.to(DEVICE)
        text_inputs = {ModalityType.TEXT: text_tensor}
        with torch.no_grad():
            text_embeddings = model(text_inputs)
        text_feat = text_embeddings[ModalityType.TEXT].cpu()
        torch.save({"features": text_feat, "class_names": text_list}, text_path)
        print(f"  Saved: {text_feat.shape}")
    else:
        print(f"  Text features already exist: {text_path}")

    video_list = pd.read_csv(os.path.join(cfg.DATA_BASE_DIR, "video_list.csv"))
    if args.max_videos > 0:
        video_list = video_list.head(args.max_videos)

    print(f"\nExtracting features for {len(video_list)} videos...")

    done, skip, fail = 0, 0, 0
    for idx, row in video_list.iterrows():
        vid = row["video_id"]
        duration = row["duration"]
        feat_path = os.path.join(cfg.FEATURE_DIR, f"{vid}.pt")

        if os.path.exists(feat_path):
            skip += 1
            continue

        video_path = os.path.join(cfg.RAW_VIDEO_DIR, f"{vid}.mp4")
        if not os.path.exists(video_path):
            fail += 1
            continue

        n_segments = int(duration / cfg.SEGMENT_DURATION)
        if n_segments < 1:
            fail += 1
            continue

        audio_paths, audio_tmpdir = extract_audio_segments(
            video_path, duration, cfg.SEGMENT_DURATION
        )
        frame_paths, frame_tmpdir = extract_video_frames(
            video_path, duration, cfg.SEGMENT_DURATION
        )

        if audio_paths is None:
            cleanup_tmpdir(audio_tmpdir)
            cleanup_tmpdir(frame_tmpdir)
            fail += 1
            continue

        audio_features = []
        visual_features = []

        for i in range(0, n_segments, args.batch_size):
            batch_end = min(i + args.batch_size, n_segments)

            # segments that could not be decoded are replaced by the first one
            batch_audio = []
            for j in range(i, batch_end):
                if j < len(audio_paths) and audio_paths[j] is not None:
                    batch_audio.append(audio_paths[j])
                else:
                    batch_audio.append(audio_paths[0] if audio_paths else None)

            batch_visual = []
            for j in range(i, batch_end):
                if j < len(frame_paths) and frame_paths[j] is not None:
                    batch_visual.append(frame_paths[j])
                else:
                    batch_visual.append(frame_paths[0] if frame_paths else None)

            if not batch_audio or not batch_visual:
                continue

            try:
                with torch.no_grad():
                    audio_tensor = ib_data.load_and_transform_audio_data(batch_audio, DEVICE)
                    audio_tensor = audio_tensor.to(DEVICE)
                    audio_emb = model({ModalityType.AUDIO: audio_tensor})[ModalityType.AUDIO]
                    # average over the clips returned by the audio loader
                    if audio_emb.dim() == 3:
                        audio_emb = audio_emb.mean(dim=1)
                    audio_features.append(audio_emb.cpu())

                    vision_tensor = ib_data.load_and_transform_vision_data(batch_visual, DEVICE)
                    vision_tensor = vision_tensor.to(DEVICE)
                    visual_emb = model({ModalityType.VISION: vision_tensor})[ModalityType.VISION]
                    visual_features.append(visual_emb.cpu())
            except Exception as e:
                print(f"  Error processing {vid} batch {i}: {e}")
                continue

        cleanup_tmpdir(audio_tmpdir)
        cleanup_tmpdir(frame_tmpdir)

        if audio_features and visual_features:
            audio_feat = torch.cat(audio_features, dim=0)[:n_segments]
            visual_feat = torch.cat(visual_features, dim=0)[:n_segments]
            torch.save({
                "audio": audio_feat,
                "visual": visual_feat,
                "duration": duration,
                "n_segments": n_segments,
            }, feat_path)
            done += 1
        else:
            fail += 1

        if (done + fail) % 100 == 0:
            print(f"  [{done+fail+skip}/{len(video_list)}] done={done} skip={skip} fail={fail}")

    print(f"\nFinished: done={done}, skip={skip}, fail={fail}")


if __name__ == "__main__":
    main()
