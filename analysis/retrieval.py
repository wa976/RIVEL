"""Retrieval analysis (Section 5.4, Table 4, Supp. Table 15)."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import DEVICE, SEEDS, checkpoint_path, fmt, load_dump, load_model, subsets, summarize, video_metrics

from dataset import OVAVEDataset

BETAS = np.round(np.arange(0.0, 1.01, 0.1), 1)


def outcome_masks(d):
    bg = int(d["bg_flag"])
    event, ret = d["cl"] != bg, d["retrieval_ids"]
    return {
        "event, correct": event & (ret == d["cl"]),
        "event, other event": event & (ret != d["cl"]) & (ret != bg),
        "event, background": event & (ret == bg),
        "background-only, correct": ~event & (ret == bg),
        "background-only, event": ~event & (ret != bg),
        "all": np.ones(len(event), dtype=bool),
    }


def accuracy(pred, d):
    bg = int(d["bg_flag"])
    ok = pred == d["cl"]
    seen, event = d["cls_type"] == "close", d["cl"] != bg
    return [ok.mean() * 100, ok[event & seen].mean() * 100, ok[event & ~seen].mean() * 100,
            ok[~event].mean() * 100]


@torch.no_grad()
def localize(model, dataset, target_ids):
    """Metrics when Stage 4 gets the given target classes."""
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    bg, rows, start = dataset.bg_flag, [], 0
    for af, vf, tf, fl, _, al, cl, _ in loader:
        ids = torch.as_tensor(target_ids[start:start + len(af)], device=DEVICE)
        start += len(af)
        out = model(af.to(DEVICE), vf.to(DEVICE), tf[0].to(DEVICE), bg, oracle_ids=ids)
        pred = out["final_logits"].argmax(-1).cpu().numpy()
        for i in range(len(af)):
            rows.append(video_metrics(pred[i], fl[i].numpy(), al[i].numpy(), int(cl[i]), bg))
    return np.array(rows)


def main():
    # Supp. Table 15
    table = {}
    for seed in SEEDS:
        d = load_dump("rivel", "test", "retrieved", seed)
        o = load_dump("rivel", "test", "oracle", seed)
        for name, mask in outcome_masks(d).items():
            table.setdefault(name, []).append([
                mask.mean() * 100,
                summarize(d["metrics"][mask, 0])["avg"],
                summarize(d["metrics"][mask, 2])["avg"],
                summarize(o["metrics"][mask, 0])["avg"],
            ])
        ok = d["retrieval_ids"] == d["cl"]
        table.setdefault("correct retrieval", []).append(
            [ok.mean() * 100, summarize(d["metrics"][ok, 0])["avg"], np.nan, np.nan])
        table.setdefault("incorrect retrieval", []).append(
            [(~ok).mean() * 100, summarize(d["metrics"][~ok, 0])["avg"], np.nan, np.nan])
    print("Test Avg by retrieval outcome: share / RIVEL / PV / oracle target")
    for name, rows in table.items():
        print(f"  {name:26s}" + "".join(f"{v:7.1f}" for v in np.mean(rows, axis=0)))

    # Table 4
    curves, cached = {}, {}
    for seed in SEEDS:
        val = load_dump("rivel", "val", "retrieved", seed)
        test = load_dump("rivel", "test", "retrieved", seed)
        bg = int(val["bg_flag"])
        mean = val["retrieval_logits"].mean(0, keepdims=True)
        mean[:, bg] = 0.0
        fg = val["cl"] != bg
        for beta in BETAS:
            cal = val["retrieval_logits"] - beta * mean
            cal[:, bg] = -1e9
            curves.setdefault(beta, []).append((cal.argmax(1)[fg] == val["cl"][fg]).mean())
        cached[seed] = (test, mean)
    beta = min(BETAS, key=lambda b: (-np.mean(curves[b]), b))
    print(f"\nSelected beta = {beta} (validation event-class retrieval accuracy)")

    rows = {"raw": [], "calibration only": [], "oracle FG/BG only": [], "oracle FG/BG + cal.": []}
    loc = {"total": [], "unseen_event": []}
    dataset = OVAVEDataset(split="test", eval_data_type="total")
    for seed, (test, mean) in cached.items():
        bg = int(test["bg_flag"])
        logits = test["retrieval_logits"]

        def event_argmax(b):
            cal = logits - b * mean
            cal[:, bg] = -1e9
            return cal.argmax(1)

        calibrated = (logits - beta * mean).argmax(1)
        preds = {
            "raw": logits.argmax(1),
            "calibration only": calibrated,
            "oracle FG/BG only": np.where(test["cl"] == bg, bg, event_argmax(0.0)),
            "oracle FG/BG + cal.": np.where(test["cl"] == bg, bg, event_argmax(beta)),
        }
        for name, pred in preds.items():
            rows[name].append(accuracy(pred, test))
        m = localize(load_model(checkpoint_path(seed)), dataset, calibrated)
        masks = subsets(test)
        loc["total"].append(summarize(m)["avg"])
        loc["unseen_event"].append(summarize(m[masks["unseen_event"]])["avg"])
    print("Retrieval accuracy (%): total / seen events / unseen events / background-only")
    for name, r in rows.items():
        m, s = np.mean(r, 0), np.std(r, 0)
        print(f"  {name:20s}" + "".join(f"{a:7.1f} ±{b:4.1f}" for a, b in zip(m, s)))
    print(f"Calibrated targets: test Avg {fmt(loc['total'])}, unseen event videos {fmt(loc['unseen_event'])}")


if __name__ == "__main__":
    main()
