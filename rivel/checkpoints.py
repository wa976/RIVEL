# checkpoints/<run>/seed<S>/task_RIVEL_best_model.pth.tar, the paper model is run "rivel"

import os
from pathlib import Path

SEEDS = (123, 456, 789)
FILENAME = "task_RIVEL_best_model.pth.tar"
CKPT_ROOT = Path(
    os.environ.get("RIVEL_CKPT_ROOT", Path(__file__).resolve().parents[1] / "checkpoints")
)


def checkpoint_path(seed, run="rivel"):
    path = CKPT_ROOT / run / f"seed{seed}" / FILENAME
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found, see README.md for the checkpoints"
        )
    return str(path)


def run_checkpoints(run="rivel", seeds=SEEDS):
    return {seed: checkpoint_path(seed, run) for seed in seeds}
