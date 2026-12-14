import csv
import difflib
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rivel"))

from config import cfg  # noqa: E402

RAW_DIR = Path(cfg.DATA_BASE_DIR)
CLASSES = [r[0] for r in csv.reader(open(cfg.TOTAL_CLOSE_OPEN_CATEGORY_CSV_PATH)) if r and r[0] != "other"]
PROMPT = (
    "You are given a 10-second video clip as 10 frames sampled at 1 frame per second (frame k covers second k), "
    "together with its audio track.\n"
    "Task: audio-visual event localization. An event counts only in the seconds where it is BOTH audible AND visible.\n"
    f"Candidate event classes: {', '.join(CLASSES)}.\n"
    "1) Choose the one candidate class that best describes the audio-visual event in this clip, or none if no "
    "candidate event is both audible and visible at any time.\n"
    "2) Give the time span in which that event is both audible and visible, as a start second and an end second "
    "between 0 and 10 (the span covers seconds start+1 to end).\n"
    "Reply with exactly one line and nothing else:\n"
    "class: <candidate class name or none>; start: <integer>; end: <integer>"
)


def videos(split):
    rows = csv.DictReader(open(cfg.META_CSV_PATH))
    return [r for r in rows if r["split"] == split]


def frame_paths(split, row):
    frame_dir = RAW_DIR / split / "video" / row["cls_name"] / row["vid_name"]
    return sorted(str(p) for p in frame_dir.glob("*.jpg"))[:10]


def audio_path(split, row):
    return str(RAW_DIR / split / "audio" / row["cls_name"] / f"{row['vid_name']}.wav")


def parse(text):
    """Predicted class (closest candidate name) and a 0/1 flag per second."""
    text = text or ""
    m = re.search(r"class\s*:\s*([^,;\n]+)", text, re.I)
    name = m.group(1).strip().strip(".").lower() if m else ""
    if name in ("none", "") or name.startswith("none"):
        cls = "none"
    elif name in CLASSES:
        cls = name
    else:
        close = difflib.get_close_matches(name, CLASSES, n=1, cutoff=0.6)
        cls = close[0] if close else "none"
    st = re.search(r"start\s*:\s*(\d+)", text, re.I)
    en = re.search(r"end\s*:\s*(\d+)", text, re.I)
    a = min(max(int(st.group(1)), 0), 10) if st else 0
    b = min(max(int(en.group(1)), 0), 10) if en else 10
    return cls, [1 if a <= k < b else 0 for k in range(10)]
