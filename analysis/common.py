import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "rivel"))

from checkpoints import SEEDS, checkpoint_path, run_checkpoints  # noqa: E402,F401
from evaluation import (  # noqa: E402,F401
    DEVICE, READOUTS, load_model, subsets, summarize, video_metrics,
)

DUMP_DIR = ROOT / "outputs" / "dumps"
R = {name: i for i, name in enumerate(READOUTS)}


def load_dump(run="rivel", split="test", target="retrieved", seed=123):
    path = DUMP_DIR / run / f"{split}_{target}_seed{seed}.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run: cd rivel && python evaluate.py --run {run} "
            f"--split {split} --target {target} --dump ../outputs/dumps"
        )
    return dict(np.load(path, allow_pickle=True))


def mean_std(values):
    a = np.asarray(values, dtype=float)
    return a.mean(0), a.std(0)


def fmt(values, digits=1):
    m, s = mean_std(values)
    return f"{m:.{digits}f} ± {s:.{digits}f}"


OUTPUT_DIR = ROOT / "outputs"
# written by vocab_text_features.py
VOCAB_FEATURES = ROOT / "data" / "vggsound_extra_text.pt"


def distractor_features(ov_names):
    import torch

    bank = torch.load(VOCAB_FEATURES, map_location="cpu")
    keep = [i for i, n in enumerate(bank["names"]) if n.split(",")[0].strip() not in set(ov_names)]
    return [bank["names"][i] for i in keep], bank["text_features"][keep].float()
