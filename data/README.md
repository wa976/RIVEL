# Data

Place the OV-AVEBench files here:

```
data/
├── meta_anno_files/        # from the official OV-AVEL repository
├── raw/                    # preprocessed audio and frames (only for feature extraction)
├── feature_cache/
│   └── imagebind_huge/     # written by rivel/extract_features.py
└── checkpoints/
    └── imagebind_huge.pth  # downloaded automatically on first use
```

All paths can be changed with the `OVAVE_*` variables in `rivel/config.py`.
