"""Softmax probability and target-rival gap for different candidate pool sizes
(Figure 2, Supp. Table 4).

A pool of size M holds the ground-truth class, background and M-2 random classes.
"""
import numpy as np
import torch
from torch.utils.data import DataLoader

from common import DEVICE, checkpoint_path, load_model

from dataset import OVAVEDataset

RNG = np.random.RandomState(123)


def auc(score, y):
    o = np.argsort(score); r = np.empty(len(score), float); r[o] = np.arange(1, len(score) + 1)
    p, n = y.sum(), (y == 0).sum()
    return 0.5 if p == 0 or n == 0 else (r[y == 1].sum() - p * (p + 1) / 2) / (p * n)


def bal_acc(score, y, thr):
    pred = score > thr
    tpr = (pred & (y == 1)).sum() / max((y == 1).sum(), 1)
    tnr = (~pred & (y == 0)).sum() / max((y == 0).sum(), 1)
    return 0.5 * (tpr + tnr)


def best_thr(score, y):
    cand = np.quantile(score, np.linspace(0.02, 0.98, 49))
    return max(cand, key=lambda t: bal_acc(score, y, t))


@torch.no_grad()
def main():
    ds = OVAVEDataset(split="test", eval_data_type="total")
    dl = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)
    bg = ds.bg_flag; C1 = bg + 1
    model = load_model(checkpoint_path(123))

    L, T, Y = [], [], []  # fused logits, target class, foreground label per segment
    for af, vf, tf, fl, _, al, cl, _ in dl:
        af, vf, tf = af.to(DEVICE), vf.to(DEVICE), tf[0].to(DEVICE)
        cl = cl.squeeze(1)
        o = model(af, vf, tf, bg)
        lg = o["fused_logits"].cpu().numpy()
        for i in range(af.shape[0]):
            c = int(cl[i].item())
            if c == bg:
                continue
            for t in range(10):
                L.append(lg[i, t]); T.append(c); Y.append(int(al[i, t].item()))
    L = np.stack(L); T = np.array(T); Y = np.array(Y)
    others = [j for j in range(C1) if j != bg]
    print(f"fg-video segments: {len(Y)} (fg={Y.sum()} bg={(Y==0).sum()}) | classes={len(others)} bg={bg}")

    pool_sizes = [2, 4, 8, 16, 32, C1]
    R = 5
    print(f"\n{'M':>4} | {'softmax(tgt) fg-mean':>20} | {'margin fg-mean':>15} | {'AUC sm':>7} | {'AUC mg':>7}")
    cache = {}
    for pool_size in pool_sizes:
        sm_fg, mg_fg, auc_sm, auc_mg = [], [], [], []
        sm_all, mg_all = [], []
        for r in range(R):
            sm = np.empty(len(Y)); mg = np.empty(len(Y))
            for n in range(len(Y)):
                tgt = T[n]
                pool = [tgt, bg]
                if pool_size > 2:
                    pool += list(RNG.choice([o for o in others if o != tgt], size=pool_size - 2, replace=False))
                lp = L[n, pool]
                ex = np.exp(lp - lp.max()); sm[n] = ex[0] / ex.sum()
                rival = max(lp[1:])
                mg[n] = L[n, tgt] - rival
            sm_fg.append(sm[Y == 1].mean()); mg_fg.append(mg[Y == 1].mean())
            auc_sm.append(auc(sm, Y)); auc_mg.append(auc(mg, Y))
            sm_all.append(sm); mg_all.append(mg)
        cache[pool_size] = (np.mean(sm_all, 0), np.mean(mg_all, 0))
        print(f"{pool_size:>4} | {np.mean(sm_fg):>20.4f} | {np.mean(mg_fg):>15.4f} | {np.mean(auc_sm):>7.4f} | {np.mean(auc_mg):>7.4f}")

    # threshold tuned at M=8, then kept fixed
    calibration_size = 8
    full_size = C1
    sm_s, mg_s = cache[calibration_size]; sm_f, mg_f = cache[full_size]
    th_sm, th_mg = best_thr(sm_s, Y), best_thr(mg_s, Y)
    print(f"\nCalibration transfer (threshold tuned at M={calibration_size}, applied at M={full_size}):")
    print(f"  softmax: balAcc {bal_acc(sm_s,Y,th_sm)*100:.1f}% @M{calibration_size} -> {bal_acc(sm_f,Y,th_sm)*100:.1f}% @M{full_size}  "
          f"(drop {(bal_acc(sm_s,Y,th_sm)-bal_acc(sm_f,Y,th_sm))*100:+.1f}pp)")
    print(f"  margin : balAcc {bal_acc(mg_s,Y,th_mg)*100:.1f}% @M{calibration_size} -> {bal_acc(mg_f,Y,th_mg)*100:.1f}% @M{full_size}  "
          f"(drop {(bal_acc(mg_s,Y,th_mg)-bal_acc(mg_f,Y,th_mg))*100:+.1f}pp)")

    print(f"\nth_sm={th_sm:.4f} th_mg={th_mg:.4f}")
    print(f"\nBalanced FG/BG accuracy vs M (threshold tuned at M={calibration_size}, applied at each M):")
    print(f"{'M':>4} | {'sm balAcc':>10} | {'mg balAcc':>10} | {'sm predFG%':>11} | {'sm TPR':>7} | {'sm TNR':>7}")
    for pool_size in pool_sizes:
        if pool_size < calibration_size:
            continue
        sm_k, mg_k = cache[pool_size]
        pred = (sm_k > th_sm)
        predfg = pred.mean() * 100
        tpr = pred[Y == 1].mean() * 100
        tnr = (~pred[Y == 0]).mean() * 100
        print(f"{pool_size:>4} | {bal_acc(sm_k, Y, th_sm) * 100:>10.1f} | {bal_acc(mg_k, Y, th_mg) * 100:>10.1f} | {predfg:>11.1f} | {tpr:>7.1f} | {tnr:>7.1f}")
    softmax_ratio = cache[2][0][Y == 1].mean() / max(cache[full_size][0][Y == 1].mean(), 1e-9)
    margin_drift = cache[full_size][1][Y == 1].mean() - cache[2][1][Y == 1].mean()
    print(f"\nForeground-mean change M2->M{full_size}: softmax shrinks {softmax_ratio:.2f}x | margin shifts {margin_drift:+.4f}")


if __name__ == "__main__":
    main()
