"""Train RIVEL on AVE (Supp. Table 11).

    python ave/train.py --seed 123
    python ave/train.py --seed 123 --evaluate   # test on AVE and OV-AVEBench
"""

import argparse
import json
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from ave_data import BG, ROOT, AVEDataset

from common import DEVICE, summarize, video_metrics
from config import cfg
from dataset import OVAVEDataset
from localizer import RIVEL

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--epochs", type=int, default=10)
parser.add_argument("--evaluate", action="store_true")
args = parser.parse_args()
OUT = ROOT / "checkpoints" / "ave" / f"seed{args.seed}"
CKPT = OUT / "task_RIVEL_best_model.pth.tar"


def state_targets(outputs, avc_labels):
    target = avc_labels.float()
    support = (torch.sigmoid(2.0 * outputs["rival_minus_target"].detach())
               * torch.sigmoid(2.0 * outputs["pv_rival_logit"].detach()))
    targets = torch.stack([target, (1.0 - target) * support, (1.0 - target) * (1.0 - support)], dim=-1)
    return targets / targets.sum(dim=-1, keepdim=True).clamp_min(1e-6)


@torch.no_grad()
def evaluate(model, loader, bg):
    model.eval()
    metrics = []
    for af, vf, tf, fl, _, al, cl, _ in loader:
        out = model(af.to(DEVICE), vf.to(DEVICE), tf[0].to(DEVICE), bg)
        pred = out["final_logits"].argmax(-1).cpu().numpy()
        cl = cl.view(-1).numpy()
        for i in range(len(pred)):
            metrics.append(video_metrics(pred[i], fl[i].numpy(), al[i].numpy(), int(cl[i]), bg))
    return np.array(metrics)


def train(model, loaders):
    opt = torch.optim.Adam(model.parameters(), lr=5e-5)
    best = -1.0
    for epoch in range(args.epochs):
        model.train()
        for af, vf, tf, fl, _, al, cl, _ in loaders["train"]:
            af, vf, tf, fl, al = af.to(DEVICE), vf.to(DEVICE), tf[0].to(DEVICE), fl.to(DEVICE), al.to(DEVICE)
            cl = cl.view(-1).to(DEVICE)
            out = model(af, vf, tf, BG, oracle_ids=cl)
            loss = (F.cross_entropy(out["final_logits"].permute(0, 2, 1), fl)
                    + 0.5 * F.cross_entropy(out["pv_logits"].permute(0, 2, 1), fl)
                    + 1.0 * F.cross_entropy(out["retrieval_logits"], cl)
                    + 0.5 * F.kl_div(F.log_softmax(out["state_logits"], -1), state_targets(out, al),
                                     reduction="batchmean")
                    + 0.5 * F.binary_cross_entropy_with_logits(out["contrast_score"], al.float()))
            opt.zero_grad()
            loss.backward()
            clip_grad_norm_(model.parameters(), 0.8)
            opt.step()
        val = summarize(evaluate(model, loaders["val"], BG))
        print(f"epoch {epoch}: val Avg {val['avg']:.2f}", flush=True)
        if val["avg"] > best:
            best = val["avg"]
            torch.save(model.state_dict(), CKPT)


def main():
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    OUT.mkdir(parents=True, exist_ok=True)
    loaders = {s: DataLoader(AVEDataset(s), batch_size=32, shuffle=(s == "train"), num_workers=0)
               for s in ("train", "val", "test")}
    model = RIVEL(cfg).to(DEVICE)
    if not args.evaluate:
        train(model, loaders)
    model.load_state_dict(torch.load(CKPT, map_location=DEVICE))
    ave = summarize(evaluate(model, loaders["test"], BG))
    ov_ds = OVAVEDataset(split="test", eval_data_type="total")
    ov = evaluate(model, DataLoader(ov_ds, batch_size=32, shuffle=False), ov_ds.bg_flag)
    bg_only = np.array([int(ov_ds[i][6]) == ov_ds.bg_flag for i in range(len(ov_ds))])
    result = {"AVE acc": ave["acc"], "OV-AVEBench Avg": summarize(ov)["avg"],
              "OV-AVEBench background-only Avg": summarize(ov[bg_only])["avg"]}
    (OUT / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
