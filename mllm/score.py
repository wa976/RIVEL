"""Score the language model answers (Table 2, Supp. Table 14).

Also reads the RIVEL test dumps for the labels and the RIVEL column.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from common import SEEDS, load_dump, subsets, summarize, video_metrics  # noqa: E402

ANSWERS = Path(__file__).resolve().parent / "answers"
MODELS = {"Q2.5-O": "qwen2.5-omni-7b", "Q3-O": "qwen3-omni-30b-a3b", "Gemini": "gemini-3-flash"}


def score(path, d):
    # outside the answered interval, the label is background
    bg, names = int(d["bg_flag"]), list(d["text_list"])
    index = {v: i for i, v in enumerate(d["vid"])}
    n = len(d["vid"])
    metrics, correct = np.zeros((n, 3)), np.zeros(n, dtype=bool)
    none, full = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    seen = np.zeros(n, dtype=bool)
    for line in open(path):
        a = json.loads(line)
        i = index[a["vid_name"]]
        c = names.index(a["pred_class"]) if a["pred_class"] in names else bg
        seconds = np.array(a["seconds"])
        pred = np.where(seconds == 1, c, bg) if c != bg else np.full(10, bg)
        metrics[i] = video_metrics(pred, d["fl"][i], d["al"][i], int(d["cl"][i]), bg)
        correct[i], none[i] = c == d["cl"][i], c == bg
        full[i] = c != bg and seconds.sum() == 10
        seen[i] = True
    assert seen.all(), f"{path} does not cover every test video"
    return metrics, correct, none, full


def main():
    dumps = [load_dump(seed=s) for s in SEEDS]
    d = dumps[0]
    bg = int(d["bg_flag"])
    sub = subsets(d)
    event = d["cl"] != bg
    length = (d["al"] > 0.5).sum(1)
    results = {name: score(ANSWERS / f"{f}_test.jsonl", d) for name, f in MODELS.items()}

    print("Table 2 (seen / unseen / total: Acc Seg-F1 Eve-F1 Avg)")
    for name, (m, *_) in results.items():
        cells = []
        for part in ("seen", "unseen", "total"):
            s = summarize(m[sub[part]])
            cells += [s["acc"], s["seg"], s["eve"], s["avg"]]
        print(f"  {name:7s} " + " ".join(f"{v:5.1f}" for v in cells))

    unseen, seen = sub["unseen_event"], sub["seen_event"]
    groups = {
        "All": sub["total"],
        "Seen events": seen,
        "Unseen events": unseen,
        "  1-6 s": unseen & (length <= 6),
        "  7-9 s": unseen & (length >= 7) & (length <= 9),
        "  10 s": unseen & (length == 10),
        "All events, 1-6 s": event & (length <= 6),
        "Background-only": sub["background_only"],
    }
    rivel = np.mean([x["metrics"][:, 0].mean(-1) for x in dumps], 0) * 100
    rivel_correct = np.mean([x["retrieval_ids"] == x["cl"] for x in dumps], 0) * 100
    per_video = {"RIVEL": rivel, **{n: r[0].mean(-1) * 100 for n, r in results.items()}}
    print("\nSupp. Table 14 (Avg)")
    print(f"  {'Subset':20s} {'Videos':>6s} " + " ".join(f"{n:>7s}" for n in per_video))
    for g, mask in groups.items():
        print(f"  {g:20s} {mask.sum():6d} " + " ".join(f"{v[mask].mean():7.1f}" for v in per_video.values()))
    correct = {"RIVEL": rivel_correct, **{n: r[1] * 100 for n, r in results.items()}}
    for label, mask in (("Class acc., seen", seen), ("Class acc., unseen", unseen)):
        print(f"  {label:20s} {'':6s} " + " ".join(f"{v[mask].mean():7.1f}" for v in correct.values()))
    print(f"  {'None answers':20s} {'':6s} {'--':>7s} " + " ".join(f"{r[2].mean() * 100:7.1f}" for r in results.values()))
    print("\nFull-clip answers on event videos (%): "
          + ", ".join(f"{n} {r[3][event].mean() * 100:.1f}" for n, r in results.items()))
    print(f"Unseen event videos spanning all ten segments: {np.mean(length[unseen] == 10) * 100:.1f}%")


if __name__ == "__main__":
    main()
