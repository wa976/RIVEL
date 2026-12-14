"""Evaluate a run over the paper seeds.

    python evaluate.py                          # Table 2
    python evaluate.py --run ladder/stage2      # Table 3
    python evaluate.py --target oracle
    python evaluate.py --dump ../outputs/dumps  # save per-video predictions
"""

import argparse
from pathlib import Path

import numpy as np

from checkpoints import SEEDS, checkpoint_path
from evaluation import load_model, predict, subsets, summarize

ROWS = ("total", "seen", "unseen", "seen_event", "unseen_event", "background_only")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="rivel", help="checkpoint directory under checkpoints/")
    parser.add_argument("--split", default="test", choices=("val", "test"))
    parser.add_argument("--target", default="retrieved", choices=("retrieved", "oracle"))
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--dump", default="", help="save per-video predictions under this directory")
    args = parser.parse_args()

    from dataset import OVAVEDataset

    dataset = None
    results = {row: [] for row in ROWS}
    retrieval = []
    for seed in map(int, args.seeds.split(",")):
        model = load_model(checkpoint_path(seed, args.run))
        if dataset is None:
            dataset = OVAVEDataset(split=args.split, eval_data_type="total")
        arrays = predict(model, dataset, target=args.target)
        if args.dump:
            out = Path(args.dump) / args.run / f"{args.split}_{args.target}_seed{seed}.npz"
            out.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out, **arrays)
        metrics = arrays["metrics"][:, 0].astype(float)
        for row, mask in subsets(arrays).items():
            s = summarize(metrics[mask])
            results[row].append([s["acc"], s["seg"], s["eve"], s["avg"]])
        retrieval.append((arrays["retrieval_ids"] == arrays["cl"]).mean() * 100)
        total = results["total"][-1]
        print(f"seed {seed}: Acc {total[0]:.2f} Seg-F1 {total[1]:.2f} Eve-F1 {total[2]:.2f} "
              f"Avg {total[3]:.2f} | retrieval {retrieval[-1]:.2f}", flush=True)

    print(f"\n{args.run}, {args.split}, {args.target} target")
    print(f"{'':16s}{'Acc':>15s}{'Seg-F1':>15s}{'Eve-F1':>15s}{'Avg':>15s}")
    for row in ROWS:
        a = np.array(results[row])
        cells = "".join(f"{m:9.2f} ±{s:4.2f}" for m, s in zip(a.mean(0), a.std(0)))
        print(f"{row:16s}{cells}")
    print(f"{'retrieval acc':16s}{np.mean(retrieval):9.2f} ±{np.std(retrieval):4.2f}")


if __name__ == "__main__":
    main()
