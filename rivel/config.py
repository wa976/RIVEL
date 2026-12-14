# Paths can be overridden with the OVAVE_* environment variables.
import os
from pathlib import Path

from easydict import EasyDict as edict

cfg = edict()

_CODE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _CODE_DIR.parent
_DATA_DIR = _PROJECT_ROOT / "data"
_META_DIR = _DATA_DIR / "meta_anno_files"

cfg.DATA_BASE_DIR = os.environ.get("OVAVE_DATA_BASE_DIR", str(_DATA_DIR / "raw"))
cfg.META_CSV_PATH = os.environ.get(
    "OVAVE_META_CSV_PATH",
    str(_META_DIR / "ovave_dataset_meta.csv"),
)
cfg.ANNO_JSON_PATH = os.environ.get(
    "OVAVE_ANNO_JSON_PATH",
    str(_META_DIR / "released_ovavel_dataset_anno.json"),
)
cfg.TOTAL_CLOSE_OPEN_CATEGORY_CSV_PATH = os.environ.get(
    "OVAVE_TOTAL_CATEGORY_CSV_PATH",
    str(_META_DIR / "ovave_total_close_open_categories.csv"),
)
cfg.TRAIN_CLOSE_CATEGORY_CSV_PATH = os.environ.get(
    "OVAVE_TRAIN_CATEGORY_CSV_PATH",
    str(_META_DIR / "ovave_train_close_categories.csv"),
)
cfg.FEATURE_CACHE_DIR = os.environ.get(
    "OVAVE_FEATURE_CACHE_DIR",
    str(_DATA_DIR / "feature_cache" / "imagebind_huge"),
)

# Temporal feature adapter
cfg.TA = edict()
cfg.TA.TA_ATTN_FLAG = True
cfg.TA.SA_LAYER_NUM = 1
cfg.TA.XA_LAYER_NUM = 0  # no cross-attention
cfg.TA.HIDDEN_DIM = 256
cfg.TA.FF_DIM = 512
cfg.TA.HEAD_NUM = 1
cfg.TA.DROPOUT = 0.1
cfg.TA.USE_ADJ_IN_ATTN = False
cfg.TA.GAMMA = 0.6
cfg.TA.BIAS = 0.2
cfg.TA.USE_MASK_IN_ATTN = False
cfg.TA.WIN_SIZE = 5
cfg.TA.NORM_FLAG = None
