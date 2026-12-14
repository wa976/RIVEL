# UnAV-100

Code and results for Appendix F. UnAV-100 is multi-label, so each queried event
is compared with background instead of rival classes. The rest of the model is
imported from `../rivel`.

`results/` has the ten random class splits of the 75/25 and 50/50 settings.
`python validate_results.py` recomputes the means of Supp. Table 13 from them.

## Data

```
UNAV100_DATA_DIR/
  video_list.csv
  raw_videos/<video_id>.mp4
  annotations/{train,validation}.parquet
  imagebind_features/
```

```bash
pip install -r requirements.txt
export UNAV100_DATA_DIR=/path/to/unav100
python extract_imagebind_features_unav.py    # writes imagebind_features/
```

## Training and evaluation

The mAP code is `libs/utils/metrics.py` of the official UnAV repository.

```bash
export UNAV100_METRICS_PATH=/path/to/UnAV/libs/utils/metrics.py
python run_matrix.py 25 10 results/results_75-25.json 75-25
python run_matrix.py 50 10 results/results_50-50.json 50-50
```

Seeds 0-9 define the class splits. Training videos with an unseen event are
removed, and the checkpoint is selected by segment F1 on seen validation classes.
Splits already in the output file are skipped, so write to a new file to train
again.
