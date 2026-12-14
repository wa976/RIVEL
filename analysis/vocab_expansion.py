"""Vocabulary expansion with VGGSound classes (Section 5.4, Supp. Table 5).

M = 67 events + K added classes + background. For intermediate K, results are
averaged over three random draws, shared by all methods.
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from common import DEVICE, SEEDS, checkpoint_path, distractor_features, load_model, summarize, video_metrics

from dataset import OVAVEDataset

parser = argparse.ArgumentParser()
parser.add_argument("--ks", default="0,30,60,120,180,243")
parser.add_argument("--draws", type=int, default=3)
parser.add_argument("--batch_size", type=int, default=8)
args = parser.parse_args()


def load_split():
    ds = OVAVEDataset(split="test", eval_data_type="total")
    A, V, FL, AL, CL = [], [], [], [], []
    for i in range(len(ds)):
        a, v, _, fl, _, al, cl, _ = ds[i]
        A.append(a); V.append(v); FL.append(fl); AL.append(al); CL.append(int(cl))
    return ds, torch.stack(A), torch.stack(V), torch.stack(FL).numpy(), torch.stack(AL).numpy(), np.array(CL)


@torch.no_grad()
def run_model(model, A, V, text, bg):
    outs = {"final": [], "pv": [], "decode": []}
    for s in range(0, len(A), args.batch_size):
        o = model(A[s:s + args.batch_size].to(DEVICE), V[s:s + args.batch_size].to(DEVICE), text, bg)
        outs["final"].append(o["final_logits"].argmax(-1).cpu())
        outs["pv"].append(o["pv_logits"].argmax(-1).cpu())
        outs["decode"].append(o["decode_ids"].cpu())
    return {k: torch.cat(v).numpy() for k, v in outs.items()}


@torch.no_grad()
def training_free(A, V, text, bg):
    """Training-free baseline of OV-AVEBench: audio and visual top-1 must agree."""
    preds = []
    t = F.normalize(text, dim=-1)
    for s in range(0, len(A), 64):
        a = F.normalize(A[s:s + 64].to(DEVICE), dim=-1) @ t.T
        v = F.normalize(V[s:s + 64].to(DEVICE), dim=-1) @ t.T
        ta, tv = a.argmax(-1), v.argmax(-1)
        agree = ta == tv
        for i in range(len(ta)):
            p = torch.full((ta.shape[1],), bg, dtype=torch.long)
            pos = torch.nonzero(agree[i]).flatten()
            if len(pos):
                c = int(ta[i, pos[0]])
                if c != bg:
                    p[agree[i].cpu()] = c
            preds.append(p)
    return torch.stack(preds).numpy()


def metrics(pred, FL, AL, CL, bg):
    fl = np.where(FL == 67, bg, FL)  # background is the last class
    cl = np.where(CL == 67, bg, CL)
    return np.array([video_metrics(pred[i], fl[i], AL[i], int(cl[i]), bg) for i in range(len(pred))]), cl


def main():
    ds, A, V, FL, AL, CL = load_split()
    ov_text = ds.text_features
    names, extra = distractor_features(ds.text_list[:67])
    rivel = {s: load_model(checkpoint_path(s, "rivel")) for s in SEEDS}
    finetuned = {s: load_model(checkpoint_path(s, "ladder/stage1")) for s in SEEDS}
    table = {}
    for k in [int(x) for x in args.ks.split(",")]:
        for draw in range(1 if k in (0, len(names)) else args.draws):
            sel = np.random.RandomState(1000 + 10 * k + draw).choice(len(names), size=k, replace=False) if k else []
            text = torch.cat([ov_text[:67], extra[sel] if k else ov_text[:0], ov_text[67:]]).to(DEVICE)
            bg = text.shape[0] - 1
            row = {}
            for s in SEEDS:
                os.environ["RIVEL_MAX_STAGE"] = "4"
                o = run_model(rivel[s], A, V, text, bg)
                m, cl = metrics(o["final"], FL, AL, CL, bg)
                ok = o["decode"] == cl
                row.setdefault("RIVEL", []).append(summarize(m)["avg"])
                row.setdefault("PV", []).append(summarize(metrics(o["pv"], FL, AL, CL, bg)[0])["avg"])
                row.setdefault("retrieval acc", []).append(ok.mean() * 100)
                row.setdefault("RIVEL, correct retrieval", []).append(summarize(m[ok])["avg"])
                row.setdefault("RIVEL, incorrect retrieval", []).append(summarize(m[~ok])["avg"])
                os.environ["RIVEL_MAX_STAGE"] = "1"
                row.setdefault("IB (FT)", []).append(
                    summarize(metrics(run_model(finetuned[s], A, V, text, bg)["final"], FL, AL, CL, bg)[0])["avg"])
            os.environ["RIVEL_MAX_STAGE"] = "4"
            row["IB (TF)"] = [summarize(metrics(training_free(A, V, text, bg), FL, AL, CL, bg)[0])["avg"]]
            table.setdefault(bg + 1, []).append({key: np.mean(v) for key, v in row.items()})
            print(f"M={bg + 1} draw {draw}: " + ", ".join(f"{key} {np.mean(v):.2f}" for key, v in row.items()),
                  flush=True)

    columns = ["RIVEL", "PV", "IB (FT)", "IB (TF)", "retrieval acc",
               "RIVEL, correct retrieval", "RIVEL, incorrect retrieval"]
    print("\nTest Avg by vocabulary size M (mean over seeds and draws)")
    print("   M " + "".join(f"{c[:14]:>15s}" for c in columns))
    means = {M: {c: np.mean([r[c] for r in rows]) for c in columns} for M, rows in sorted(table.items())}
    for M, r in means.items():
        print(f" {M:3d} " + "".join(f"{r[c]:15.2f}" for c in columns))
    first, last = means[min(means)], means[max(means)]
    print("drop " + "".join(f"{first[c] - last[c]:15.2f}" for c in columns[:4]))
    print("rel. " + "".join(f"{(first[c] - last[c]) / first[c] * 100:14.1f}%" for c in columns[:4]))


if __name__ == "__main__":
    main()
