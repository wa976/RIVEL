"""Direct gap readout (Section 5.3): beta * (target - rival PV logit - c) in place of tau.

beta and c are selected per seed on validation Avg.
"""

import numpy as np

from common import SEEDS, fmt, load_dump, subsets, summarize, video_metrics

BETAS = (0.5, 1, 2, 4, 8, 16)


def readout(d, beta, c):
    bg = int(d["bg_flag"])
    logits = d["pv_logits"].astype(np.float32).copy()
    push = beta * (-d["rival_minus_target"].astype(np.float32) - c)
    n = np.arange(len(logits))[:, None]
    t = np.arange(logits.shape[1])[None, :]
    logits[n, t, d["decode_ids"][:, None]] += push
    logits[:, :, bg] -= push
    return logits.argmax(-1)


def metrics(d, pred):
    bg = int(d["bg_flag"])
    return np.array([video_metrics(pred[i], d["fl"][i], d["al"][i], int(d["cl"][i]), bg)
                     for i in range(len(pred))])


def main():
    total, unseen = [], []
    for seed in SEEDS:
        val = load_dump("rivel", "val", "retrieved", seed)
        test = load_dump("rivel", "test", "retrieved", seed)
        margin = -val["rival_minus_target"].astype(np.float32)
        cs = [round(float(np.quantile(margin, q)), 3) for q in (0.3, 0.5, 0.7)] + [0.0]
        best = max(((summarize(metrics(val, readout(val, b, c)))["avg"], b, c) for b in BETAS for c in cs),
                   key=lambda x: x[0])
        m = metrics(test, readout(test, best[1], best[2]))
        total.append(summarize(m)["avg"])
        unseen.append(summarize(m[subsets(test)["unseen_event"]])["avg"])
        print(f"seed {seed}: beta {best[1]}, c {best[2]} (val {best[0]:.2f}) -> "
              f"test Avg {total[-1]:.2f}, unseen events {unseen[-1]:.2f}")
    print(f"\nDirect gap, test Avg {fmt(total)}, unseen event videos {np.mean(unseen):.1f}")


if __name__ == "__main__":
    main()
