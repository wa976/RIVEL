import os
from pathlib import Path

from easydict import EasyDict

cfg = EasyDict()

_THIS_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _THIS_DIR.parent
_DEFAULT_DATA_DIR = _PROJECT_ROOT / "data" / "unav100"

cfg.DATA_BASE_DIR = os.environ.get("UNAV100_DATA_DIR", str(_DEFAULT_DATA_DIR))
cfg.RAW_VIDEO_DIR = os.environ.get(
    "UNAV100_RAW_VIDEO_DIR",
    str(Path(cfg.DATA_BASE_DIR) / "raw_videos"),
)
cfg.FEATURE_DIR = os.environ.get(
    "UNAV100_FEATURE_DIR",
    str(Path(cfg.DATA_BASE_DIR) / "imagebind_features"),
)
cfg.ANNOTATION_DIR = os.environ.get(
    "UNAV100_ANNOTATION_DIR",
    str(Path(cfg.DATA_BASE_DIR) / "annotations"),
)
cfg.METRICS_PATH = os.environ.get(
    "UNAV100_METRICS_PATH",
    str(_PROJECT_ROOT / "external" / "UnAV" / "libs" / "utils" / "metrics.py"),
)
cfg.OUTPUT_DIR = os.environ.get(
    "UNAV100_OUTPUT_DIR",
    str(_THIS_DIR / "outputs"),
)

cfg.NUM_CLASSES = 100
cfg.SEGMENT_DURATION = 1.0  # seconds
cfg.MAX_SEQ_LEN = 60

cfg.FEATURE_DIM = 1024
cfg.HIDDEN_DIM = 128

cfg.TRAIN_BATCH_SIZE = 8
cfg.VAL_BATCH_SIZE = 8
cfg.LR = 2e-5
cfg.N_EPOCH = 5
cfg.CLIP_GRADIENT = 0.8

cfg.BG_CLASS_ID = 100
