"""Seen-unseen comparison on event videos (Section 5.2, Figure 4, Supp. Tables 7-9)."""

import numpy as np
from scipy import stats

from common import SEEDS, fmt, load_dump, subsets, summarize

MARGINS = (1, 2, 3, 5)


def tost(x1, x2, margin, alpha=0.05):
    """Welch TOST. Returns the mean difference, its 90% CI and the p-value."""
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    v1, v2 = x1.var(ddof=1) / len(x1), x2.var(ddof=1) / len(x2)
    se = np.sqrt(v1 + v2)
    df = (v1 + v2) ** 2 / (v1 ** 2 / (len(x1) - 1) + v2 ** 2 / (len(x2) - 1))
    diff = x1.mean() - x2.mean()
    t = stats.t.ppf(1 - alpha, df)
    p = max(stats.t.sf((diff + margin) / se, df), stats.t.sf((margin - diff) / se, df))
    return diff, (diff - t * se, diff + t * se), p


def main():
    pooled = {"seen": [], "unseen": []}
    agree, tost_rows, acc_diff, cls_diff = [], [], [], []
    ladder, false_alarm = {}, []
    gaps = {"retrieved": [], "oracle": []}
    for seed in SEEDS:
        d = load_dump("rivel", "test", "retrieved", seed)
        bg = int(d["bg_flag"])
        tau = d["contrast_score"].astype(np.float32)
        final = d["preds"][:, 0]
        av = d["al"] > 0.5
        event = d["cl"] != bg
        seen = d["cls_type"] == "close"
        correct = d["retrieval_ids"] == d["cl"]
        has_fg = av.any(1)

        # correctly retrieved videos
        keep = event & correct & has_fg
        rate = {"seen": [], "unseen": []}
        loc_acc = {"seen": [], "unseen": []}
        per_class = {}
        n_agree = n_fg = 0
        for i in np.where(keep)[0]:
            split = "seen" if seen[i] else "unseen"
            fg, bgs = tau[i][av[i]], tau[i][~av[i]]
            pooled[split].append(fg)
            rate[split].append((fg > 0).mean() * 100)
            loc_acc[split].append(np.concatenate([fg > 0, bgs < 0]).mean() * 100)
            c = per_class.setdefault(int(d["cl"][i]), [0, 0, split])
            c[0] += int((fg > 0).sum())
            c[1] += len(fg)
            sign_pred = np.where(tau[i] > 0, d["decode_ids"][i], bg)
            n_agree += (sign_pred == final[i])[av[i]].sum()
            n_fg += av[i].sum()
        agree.append(n_agree / n_fg * 100)
        row = [seed, np.mean(rate["seen"]), len(rate["seen"]), np.mean(rate["unseen"]), len(rate["unseen"])]
        for m in MARGINS:
            diff, ci, p = tost(rate["seen"], rate["unseen"], m)
            row.append((diff, ci, p))
        tost_rows.append(row)
        acc_diff.append(np.mean(loc_acc["seen"]) - np.mean(loc_acc["unseen"]))
        cls = {s: [pos / n * 100 for pos, n, sp in per_class.values() if sp == s] for s in ("seen", "unseen")}
        cls_diff.append(np.mean(cls["seen"]) - np.mean(cls["unseen"]))

        # Supp. Table 9
        tpr_final = np.array([(final[i][av[i]] == d["cl"][i]).mean() * 100 if has_fg[i] else np.nan
                              for i in range(len(final))])
        tpr_sign = np.array([((tau[i] > 0) & (d["decode_ids"][i] == d["cl"][i]))[av[i]].mean() * 100
                             if has_fg[i] else np.nan for i in range(len(final))])
        for videos, mask in (("correct retrieval", event & correct & has_fg),
                             ("incorrect retrieval", event & ~correct & has_fg),
                             ("all event videos", event & has_fg)):
            for decision, val in (("sign of tau", tpr_sign), ("final", tpr_final)):
                ladder.setdefault((videos, decision), []).append(
                    [np.mean(val[mask & seen]), np.mean(val[mask & ~seen])])
        ladder.setdefault(("retrieval error rate", ""), []).append(
            [(~correct[event & seen]).mean() * 100, (~correct[event & ~seen]).mean() * 100])
        fa = [np.mean([(final[i][~av[i]] != bg).mean() * 100 for i in np.where(event & s & (~av).any(1))[0]])
              for s in (seen, ~seen)]
        false_alarm.append(fa)

        # end-to-end gap, with retrieved and oracle targets
        for target in ("retrieved", "oracle"):
            dt = d if target == "retrieved" else load_dump("rivel", "test", "oracle", seed)
            masks = subsets(dt)
            m = dt["metrics"][:, 0].astype(float)
            s, u = summarize(m[masks["seen_event"]]), summarize(m[masks["unseen_event"]])
            gaps[target].append([s["avg"], u["avg"], s["avg"] - u["avg"], s["seg"] - u["seg"], s["eve"] - u["eve"]])

    s, u = np.concatenate(pooled["seen"]), np.concatenate(pooled["unseen"])
    pooled_sd = np.sqrt(((len(s) - 1) * s.var(ddof=1) + (len(u) - 1) * u.var(ddof=1)) / (len(s) + len(u) - 2))
    print("Foreground tau of correctly retrieved event videos, pooled over seeds (Figure 4)")
    print(f"  mean seen {s.mean():.2f}, unseen {u.mean():.2f}, Cohen's d {(s.mean() - u.mean()) / pooled_sd:.2f}")
    print(f"  tau > 0: seen {(s > 0).mean() * 100:.1f}%, unseen {(u > 0).mean() * 100:.1f}%")
    print(f"  sign of tau agrees with the final prediction: {fmt(agree)}%")

    print("\nVideo-level TOST of foreground true-positive rates (Supp. Tables 7 and 8)")
    for seed, ms, ns, mu, nu, *res in tost_rows:
        diff, ci, _ = res[MARGINS.index(2)]
        ps = "  ".join(f"±{m}: {r[2]:.1e}" for m, r in zip(MARGINS, res))
        print(f"  seed {seed}: seen {ms:.1f} ({ns}), unseen {mu:.1f} ({nu}), "
              f"diff {diff:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | p {ps}")
    print(f"  seen-minus-unseen difference: {fmt([r[5][0] for r in tost_rows], 2)}")
    print(f"  sign-based localization accuracy difference: {fmt(acc_diff, 2)}")
    print(f"  class-level detection rate difference: {fmt(cls_diff, 2)}")

    print("\nForeground true-positive rate on event videos (Supp. Table 9): seen / unseen / diff")
    for (videos, decision), rows in ladder.items():
        m = np.mean(rows, axis=0)
        print(f"  {videos:22s} {decision:12s} {m[0]:5.1f} {m[1]:5.1f} {m[0] - m[1]:+5.1f}")
    fa = np.mean(false_alarm, axis=0)
    print(f"  false alarms on background segments of event videos: seen {fa[0]:.1f}, unseen {fa[1]:.1f}")

    print("\nSeen-unseen Avg gap on event videos")
    for target, rows in gaps.items():
        r = np.array(rows)
        print(f"  {target:9s} seen {r[:, 0].mean():.1f}, unseen {r[:, 1].mean():.1f}, gap {fmt(r[:, 2])} "
              f"(Seg-F1 gap {r[:, 3].mean():.1f}, Eve-F1 gap {r[:, 4].mean():.1f})")


if __name__ == "__main__":
    main()
