<h1 align="center">RIVEL: Target-Rival Contrast for<br>Open-Vocabulary Audio-Visual Event Localization</h1>

<p align="center">Seunggyu Jeong and Seong-Eun Kim</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.24100"><img src="https://img.shields.io/badge/arXiv-2612.24100-b31b1b" alt="arXiv"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/AAAI-2027-1f5fa8" alt="AAAI 2027"></a>
  <a href="https://wa976.github.io/projects/rivel-aaai2027/"><img src="https://img.shields.io/badge/project-page-0f766e" alt="Project page"></a>
  <a href="https://github.com/wa976/RIVEL/releases"><img src="https://img.shields.io/badge/checkpoints-v1.0-3f9542" alt="Checkpoints"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-CC%20BY--NC--SA%204.0-8a8d91" alt="License"></a>
</p>

<p align="center">
  <img src="assets/example.png" width="820" alt="RIVEL output on a playing bassoon clip">
</p>

A test clip of *playing bassoon*, a class not seen in training, with the output of
RIVEL (seed 123). The player is in view the whole time but silent for the first
four seconds. RIVEL compares the retrieved class with its closest rivals in every
second. A positive score τ favors the class and a negative one favors background.

## Method

<p align="center">
  <img src="assets/overview.png" width="820" alt="Overview of RIVEL">
</p>

Stages 1 to 3 retrieve one target class for the video from frozen ImageBind
features. Stage 4 picks the highest-scoring rival classes, and a temporal decoder
turns the target-rival comparison into one score per second.

## Results

<p align="center">
  <img src="assets/results.png" width="700" alt="Avg of all methods on the OV-AVEBench test set">
</p>

RIVEL on the test set, mean ± standard deviation over seeds 123, 456, and 789:

| | Acc | Seg-F1 | Eve-F1 | Avg |
|---|---:|---:|---:|---:|
| Seen | 77.9 ± 0.3 | 71.8 ± 0.1 | 69.3 ± 0.1 | 73.0 ± 0.2 |
| Unseen | 66.4 ± 0.8 | 59.6 ± 0.7 | 55.5 ± 0.8 | 60.5 ± 0.8 |
| Total | 69.7 ± 0.5 | 63.1 ± 0.5 | 59.5 ± 0.6 | 64.1 ± 0.5 |

<details>
<summary>Seen and unseen Avg of all methods</summary>

| Method | Seen | Unseen | Total |
|---|---:|---:|---:|
| *Training-free* | | | |
| Video-LLaMA2 | 40.9 | 38.6 | 39.3 |
| Qwen3-Omni † | 51.0 | 55.4 | 54.1 |
| Gemini 3 Flash † | 55.8 | **61.5** | 59.8 |
| CLIP&CLAP | 41.6 | 41.8 | 41.7 |
| ImageBind (TF) | 45.5 | 47.0 | 46.6 |
| AV²A † | 44.3 | 48.0 | 46.9 |
| AV²A (IB) † | 51.1 | 55.7 | 54.4 |
| *Fine-tuning* | | | |
| CMRA | 59.4 | 31.1 | 39.2 |
| AVEL | 65.4 | 34.0 | 42.9 |
| PSP | 67.7 | 28.7 | 39.9 |
| MM-Pyramid | 68.6 | 29.9 | 41.2 |
| ImageBind (FT) | 62.9 | 55.8 | 57.8 |
| RIVEL | **73.0** | 60.5 | **64.1** |

† Our runs. The other baselines are from the OV-AVEBench paper.

</details>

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

Table, figure and section numbers below follow the paper. The
[arXiv version](https://arxiv.org/abs/2612.24100) includes the technical appendix,
where Supp. Table N appears as Table N+4.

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
