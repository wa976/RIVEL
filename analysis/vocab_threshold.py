"""Foreground thresholds retuned for each vocabulary size (Supp. Table 6).

--readout margin thresholds the top event logit minus the background logit,
--readout prob the softmax probability of the top event. The threshold is tuned
on validation Avg.
"""
import argparse
import json
import os
import time

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--ks", default="0,243")
parser.add_argument("--draws", type=int, default=3)
parser.add_argument("--batch_size", type=int, default=8)
parser.add_argument("--workers", type=int, default=8)
parser.add_argument("--readout", default="margin", choices=["margin", "prob"],
                    help="margin: top event logit minus background logit; prob: softmax probability of the top event")
args = parser.parse_args()

import torch  # noqa: E402

torch.set_num_threads(4)

from common import (  # noqa: E402
    DEVICE, OUTPUT_DIR, SEEDS, checkpoint_path, distractor_features, load_model, summarize, video_metrics,
)
from dataset import OVAVEDataset  # noqa: E402

OUT = OUTPUT_DIR / "vocab_threshold"
METHODS = ("IB (FT)", "PV", "RIVEL")
CUR = None


def load_split(split):
    ds = OVAVEDataset(split=split, eval_data_type="total", debug=False)
    A, V, FL, AL, CL = [], [], [], [], []
    for i in range(len(ds)):
        a, v, _, fl, _, al, cl, _ = ds[i]
        A.append(a); V.append(v); FL.append(fl); AL.append(al); CL.append(int(cl))
    return ds, dict(A=torch.stack(A), V=torch.stack(V), FL=torch.stack(FL).numpy(), AL=torch.stack(AL).numpy(), CL=np.array(CL))


def margin_cls(logits, bg):
    ev = logits.clone()
    ev[..., bg] = -float("inf")
    top, cls = ev.max(-1)
    if args.readout == "prob":
        return torch.gather(logits.softmax(-1), -1, cls.unsqueeze(-1)).squeeze(-1).cpu(), cls.cpu()
    return (top - logits[..., bg]).cpu(), cls.cpu()


@torch.no_grad()
def run_logits(model, A, V, text, bg, max_stage):
    os.environ["RIVEL_MAX_STAGE"] = str(max_stage)
    outs = {}
    for s in range(0, len(A), args.batch_size):
        o = model(A[s:s + args.batch_size].to(DEVICE), V[s:s + args.batch_size].to(DEVICE), text, bg)
        heads = {"final": o["final_logits"]} if max_stage == 1 else {"final": o["final_logits"], "pv": o["pv_logits"]}
        for name, lg in heads.items():
            m, c = margin_cls(lg.float(), bg)
            outs.setdefault(name, ([], []))
            outs[name][0].append(m); outs[name][1].append(c)
    os.environ.pop("RIVEL_MAX_STAGE", None)
    return {k: (torch.cat(v[0]).numpy(), torch.cat(v[1]).numpy()) for k, v in outs.items()}


def avg_for(theta):
    margin, cls, d, bg = CUR
    pred = np.where(margin > theta, cls, bg)
    fl = np.where(d["FL"] == 67, bg, d["FL"])
    cl = np.where(d["CL"] == 67, bg, d["CL"])
    m = [video_metrics(pred[i], fl[i], d["AL"][i], int(cl[i]), bg) for i in range(len(pred))]
    return summarize(np.array(m))["avg"]


def sweep(margin, cls, d, bg, thetas):
    global CUR
    CUR = (margin, cls, d, bg)
    with Pool(args.workers) as p:
        return p.map(avg_for, list(thetas))


def tune(margin, cls, d, bg):
    coarse = np.unique(np.concatenate([np.quantile(margin, np.linspace(0.02, 0.98, 41)), [0.0 if args.readout == "margin" else 0.5]]))
    vals = sweep(margin, cls, d, bg, coarse)
    i = int(np.argmax(vals))
    lo, hi = coarse[max(i - 1, 0)], coarse[min(i + 1, len(coarse) - 1)]
    fine = np.linspace(lo, hi, 21)
    vals_f = sweep(margin, cls, d, bg, fine)
    j = int(np.argmax(vals_f))
    return float(fine[j]), float(vals_f[j])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ds_v, val = load_split("val")
    ds_t, test = load_split("test")
    ov_text = ds_t.text_features
    names, extra = distractor_features(ds_t.text_list[:67])
    rivel = {s: load_model(checkpoint_path(s, "rivel")) for s in SEEDS}
    ft = {s: load_model(checkpoint_path(s, "ladder/stage1")) for s in SEEDS}
    ks = [int(x) for x in args.ks.split(",")]
    theta68 = {}
    rows = []
    for k in ks:
        for draw in range(1 if k in (0, len(names)) else args.draws):
            t0 = time.time()
            sel = np.random.RandomState(1000 + 10 * k + draw).choice(len(names), size=k, replace=False) if k else []
            text = torch.cat([ov_text[:67], extra[sel] if k else ov_text[:0], ov_text[67:]]).to(DEVICE)
            bg = text.shape[0] - 1
            for s in SEEDS:
                out = {}
                for split, d in (("val", val), ("test", test)):
                    r = run_logits(rivel[s], d["A"], d["V"], text, bg, 4)
                    f = run_logits(ft[s], d["A"], d["V"], text, bg, 1)
                    out[split] = {"IB (FT)": f["final"], "PV": r["pv"], "RIVEL": r["final"]}
                for meth in METHODS:
                    mv, cv = out["val"][meth]
                    mt, ct = out["test"][meth]
                    th, val_avg = tune(mv, cv, val, bg)
                    if k == 0:
                        theta68[(meth, s)] = th
                    th68 = theta68.get((meth, s), 0.0)
                    t_zero, t_tuned, t_fixed = sweep(mt, ct, test, bg, [0.0 if args.readout == "margin" else 0.5, th, th68])
                    row = dict(k=k, draw=draw, M=bg + 1, seed=s, method=meth, theta=th, val_avg=val_avg,
                               test_argmax=t_zero, test_tuned=t_tuned, theta68=th68, test_theta68=t_fixed)
                    rows.append(row)
                    print(f"M={bg + 1:3d} d{draw} seed {s} {meth:13s}: theta {th:+.3f} | test argmax {t_zero:.2f} "
                          f"| tuned at this M {t_tuned:.2f} | theta from M=68 {t_fixed:.2f}", flush=True)
                (OUT / ("summary.json" if args.readout == "margin" else "summary_prob.json")).write_text(json.dumps(rows, indent=1))
            print(f"K={k} draw {draw} done ({time.time() - t0:.0f}s)", flush=True)
    print("\n=== test Avg, mean over seeds (and draws) ===")
    for M in sorted({r["M"] for r in rows}):
        for meth in METHODS:
            rs = [r for r in rows if r["M"] == M and r["method"] == meth]
            f = lambda key: (np.mean([r[key] for r in rs]), np.std([r[key] for r in rs]))
            a, t, x = f("test_argmax"), f("test_tuned"), f("test_theta68")
            print(f"M={M:3d} {meth:13s} argmax {a[0]:.2f} ± {a[1]:.2f} | tuned at M {t[0]:.2f} ± {t[1]:.2f} "
                  f"| theta from M=68 {x[0]:.2f} ± {x[1]:.2f}")


if __name__ == "__main__":
    main()
