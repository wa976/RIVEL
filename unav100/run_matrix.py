"""UnAV-100 study over random class splits (Supp. Table 13).

    python run_matrix.py 25 10 results/results_75-25.json 75-25
    python run_matrix.py 50 10 results/results_50-50.json 50-50

Splits already in the output file are skipped.
"""
import argparse
import os
import json
import time
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from config_unav import cfg
from dataloader_unav100 import UnAV100Dataset, collate_fn
import ov_split as ov
import ov_pipeline as P


def load_done(output_path):
    if output_path.exists():
        with output_path.open() as file:
            return json.load(file)
    return []


def agg(results):
    def ms(vals):
        a = np.array(vals, float)
        return round(float(a.mean()), 4), round(float(a.std()), 4)
    keys_flat = ["oracle_loc_f1_seen", "oracle_loc_f1_unseen",
                 "recall5_seen", "recall5_unseen", "recall1_seen", "recall1_unseen"]
    out = {}
    for k in keys_flat:
        out[k] = ms([r[k] for r in results])
    for mk in ("e2e_map", "oracle_map"):
        for g in ("seen", "unseen", "all"):
            out[f"{mk}_{g}"] = ms([r[mk][g] for r in results])
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Run the UnAV-100 seen/unseen class-split study."
    )
    parser.add_argument("n_unseen", type=int)
    parser.add_argument("n_seeds", type=int)
    parser.add_argument("output_json", type=Path)
    parser.add_argument("tag", nargs="?", default=None)
    args = parser.parse_args()
    if not 1 <= args.n_unseen < 100:
        parser.error("n_unseen must be between 1 and 99")
    if args.n_seeds < 1:
        parser.error("n_seeds must be positive")

    tag = args.tag or f"{100 - args.n_unseen}-{args.n_unseen}"
    output_path = args.output_json
    output_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = Path(cfg.OUTPUT_DIR) / "checkpoints" / "matrix"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[{tag}] n_unseen={args.n_unseen} "
        f"seeds=0..{args.n_seeds - 1} -> {output_path}"
    )
    val_ds = UnAV100Dataset(split="val")
    val_loader = DataLoader(val_ds, batch_size=cfg.VAL_BATCH_SIZE, shuffle=False,
                            num_workers=0, pin_memory=True, collate_fn=collate_fn)
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    gt_path = os.path.join(cfg.OUTPUT_DIR, f"gt_validation_matrix_{tag}.json")
    P.build_gt_json(gt_path)
    anet = P.load_anet()

    results = load_done(output_path)
    done_seeds = {r["seed"] for r in results}

    for seed in range(args.n_seeds):
        if seed in done_seeds:
            print(f"[{tag} seed {seed}] already done, skip")
            continue
        t0 = time.time()
        spec = ov.OVSplit.random(
            seed,
            args.n_unseen,
            name=f"{tag}_s{seed}",
        )
        ckpt = checkpoint_dir / f"{tag}_s{seed}.pth.tar"
        best = P.train_seen(spec, ckpt, n_epoch=cfg.N_EPOCH, quiet=True)
        res = P.eval_decompose(ckpt, spec, val_loader, gt_path, anet, topk=5)
        res["seed"] = seed; res["seen_val_f1"] = round(best, 4); res["sec"] = round(time.time() - t0, 1)
        results.append(res)
        output_path.write_text(json.dumps(results, indent=2) + "\n")
        try:
            os.remove(ckpt)
        except OSError:
            pass
        print(f"[{tag} seed {seed}] {res['sec']}s | "
              f"oracle-loc seen/unseen {res['oracle_loc_f1_seen']:.3f}/{res['oracle_loc_f1_unseen']:.3f} | "
              f"R@5 {res['recall5_seen']:.3f}/{res['recall5_unseen']:.3f} | "
              f"e2e mAP seen/unseen {res['e2e_map']['seen']:.2f}/{res['e2e_map']['unseen']:.2f}",
              flush=True)

    print(f"\n[{tag}] mean +/- std over {len(results)} splits")
    a = agg(results)
    for k, (m, s) in a.items():
        print(f"  {k:<22} {m:.4f} +/- {s:.4f}")
    aggregate_path = output_path.with_name(f"{output_path.stem}_agg.json")
    aggregate_path.write_text(
        json.dumps(
            {"tag": tag, "n_runs": len(results), "agg": a},
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
