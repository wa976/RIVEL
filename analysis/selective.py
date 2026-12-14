"""Selective prediction (Section 5.5, Figure 5).

Videos are ranked by the maximum softmax probability averaged over segments.
"""

import numpy as np

from common import SEEDS, load_dump

COVERAGES = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)


def confidence(logits):
    z = logits.astype(np.float32)
    z = z - z.max(-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(-1, keepdims=True)
    return p.max(-1).mean(-1)


def curve(avg, score):
    order = np.argsort(-score, kind="stable")
    return [avg[order[: max(1, int(c * len(avg)))]].mean() * 100 for c in COVERAGES]


def main():
    rng = np.random.RandomState(0)
    print("coverage (%)          " + "".join(f"{c * 100:>13.0f}" for c in COVERAGES))
    for name, run in (("RIVEL", "rivel"), ("ImageBind-FT", "ladder/stage1")):
        rows = {"confidence": [], "oracle": [], "random": []}
        for seed in SEEDS:
            d = load_dump(run, "test", "retrieved", seed)
            avg = d["metrics"][:, 0].mean(-1)
            rows["confidence"].append(curve(avg, confidence(d["final_logits"])))
            rows["oracle"].append(curve(avg, avg))
            rows["random"].append(np.mean([curve(avg, rng.rand(len(avg))) for _ in range(20)], axis=0))
        for ranking, r in rows.items():
            if name != "RIVEL" and ranking != "confidence":
                continue
            r = np.array(r)
            print(f"{name:12s} {ranking:10s}" + "".join(f"{m:8.1f} ±{s:3.1f}" for m, s in zip(r.mean(0), r.std(0))))


if __name__ == "__main__":
    main()
