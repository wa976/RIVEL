# RIVEL: Target-Rival Contrast for Open-Vocabulary Audio-Visual Event Localization

Official code for the AAAI 2027 paper by Seunggyu Jeong and Seong-Eun Kim.

RIVEL first retrieves a target class for the video. At each one-second segment,
it compares the target with the highest-scoring rival classes, and a temporal
decoder turns the comparison into one score that decides between the target and
background.

## Results on OV-AVEBench (test)

Mean ± standard deviation over seeds 123, 456, and 789.

| | Acc | Seg-F1 | Eve-F1 | Avg |
|---|---:|---:|---:|---:|
| Seen | 77.9 ± 0.3 | 71.8 ± 0.1 | 69.3 ± 0.1 | 73.0 ± 0.2 |
| Unseen | 66.4 ± 0.8 | 59.6 ± 0.7 | 55.5 ± 0.8 | 60.5 ± 0.8 |
| Total | 69.7 ± 0.5 | 63.1 ± 0.5 | 59.5 ± 0.6 | 64.1 ± 0.5 |

## Setup

```bash
conda create -n rivel python=3.11 -y && conda activate rivel
pip install -r requirements.txt
```

We used one RTX A6000 GPU, PyTorch 2.0.1, and CUDA 11.7.

### Data

Download OV-AVEBench and its metadata from the
[official OV-AVEL repository](https://github.com/jasongief/OV-AVEL). Copy
`meta_anno_files/` to `data/meta_anno_files/` and the preprocessed audio and
frames to `data/raw/` (see [data/README.md](data/README.md)). Then cache the
frozen ImageBind-Huge features, about 31 GB:

```bash
cd rivel
python extract_features.py
```

The ImageBind-Huge weights are downloaded to `data/checkpoints/` on first use.

### Checkpoints

Download `rivel.tar.gz` (the paper model) and `variants.tar.gz` (the other runs)
from the [releases page](https://github.com/wa976/RIVEL/releases) and unpack them
into `checkpoints/`. Each run stores seed S at
`checkpoints/<run>/seedS/task_RIVEL_best_model.pth.tar` together with the
`options.json` it was trained with.

## Training and evaluation

```bash
bash scripts/train.sh                  # RIVEL, three seeds -> checkpoints/rivel
cd rivel && python evaluate.py         # Table 2
```

The `seen` and `unseen` rows follow the benchmark split (Table 2), and
`seen_event` and `unseen_event` contain event videos only (Section 5).
`--run` selects another checkpoint folder and `--target oracle` gives Stage 4
the ground-truth class.

`scripts/train_variants.sh` trains the other models in the paper. They are
selected with environment variables:

| Run | Option | Paper |
|---|---|---|
| `ladder/stage{1,2,3}` | `RIVEL_MAX_STAGE=1,2,3` | Table 3 (Stage 4 is `rivel`) |
| `linear_head` | `RIVEL_DECODER=linear` | Section 5.3 |
| `segment_mlp` | `RIVEL_DECODER=segment_mlp` | Section 5.3 |
| `decoder_input/<groups>` | `RIVEL_DECODER_INPUT=<groups>` | Supp. Table 2 |
| `target_{retrieved,mixed,sched,perturb}` | `RIVEL_TARGET_MODE=...` | Supp. Table 16 |

## Analyses

Most scripts read per-video predictions, so save these first:

```bash
cd rivel
for split in val test; do for target in retrieved oracle; do
  python evaluate.py --split $split --target $target --dump ../outputs/dumps
done; done
python evaluate.py --run ladder/stage1 --dump ../outputs/dumps
cd ..
```

| Script | Paper |
|---|---|
| `analysis/pool_size.py` | Figure 2, Supp. Table 4 |
| `analysis/role_swap.py` | Section 5.1, Supp. Table 3 |
| `analysis/seen_unseen.py` | Section 5.2, Figure 4, Supp. Tables 7-9 |
| `analysis/direct_gap.py` | Section 5.3 (direct gap) |
| `analysis/retrieval.py` | Section 5.4, Table 4, Supp. Table 15 |
| `analysis/vocab_expansion.py` | Section 5.4, Supp. Table 5 |
| `analysis/vocab_threshold.py` | Supp. Table 6 |
| `analysis/selective.py` | Section 5.5, Figure 5 |
| `analysis/runtime.py` | Supp. Appendix H (runtime) |
| `mllm/score.py` | Table 2 (Qwen3-Omni, Gemini 3 Flash), Supp. Table 14 |

`vocab_expansion.py` and `vocab_threshold.py` need the text features of the
VGGSound classes outside OV-AVEBench:
`python analysis/vocab_text_features.py --vggsound_csv /path/to/vggsound.csv`.

## Other experiments

### Language models

The answers of Qwen2.5-Omni, Qwen3-Omni and Gemini 3 Flash on the test set are in
`mllm/answers/`. To run the models again, install `mllm/requirements.txt` and use
`mllm/run_qwen_omni.py` or `mllm/run_gemini.py`.

### AVE (Section 4.4, Supp. Tables 10-12)

Set `AVE_DIR` to the [AVE dataset](https://github.com/YapengTian/AVE-ECCV18).

```bash
python ave/extract_features.py
python ave/zero_shot.py                 # OV-AVEBench model on AVE
python ave/train.py --seed 123          # RIVEL trained on AVE (also 456, 789)
python ave/train.py --seed 123 --evaluate
```

### UnAV-100 (Supp. Table 13)

See [unav100/README.md](unav100/README.md).

## Citation

```bibtex
@inproceedings{jeong2027rivel,
  title     = {{RIVEL}: Target-Rival Contrast for Open-Vocabulary Audio-Visual Event Localization},
  author    = {Jeong, Seunggyu and Kim, Seong-Eun},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgments

The data pipeline and temporal adapter build on the
[OV-AVEL](https://github.com/jasongief/OV-AVEL) baseline, and
`rivel/imagebind/` is adapted from
[ImageBind](https://github.com/facebookresearch/ImageBind).

## License

CC BY-NC-SA 4.0, following the OV-AVEL and ImageBind code this repository builds on.
