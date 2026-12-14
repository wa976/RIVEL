"""Training on the seen classes and evaluation on all classes of UnAV-100."""
import os
import sys
import json
import importlib.util
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from config_unav import cfg
from dataloader_unav100 import CLASS_TO_ID
from dataloader_unav100_ov import UnAV100SeenDataset, make_collate_seen

PROJECT_CODE = Path(__file__).resolve().parents[1] / "rivel"
sys.path.insert(0, str(PROJECT_CODE))
from config import cfg as ovave_cfg
from rivel_multilabel import RIVELMultiLabel

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
BG_FULL = cfg.BG_CLASS_ID
TIOUS = np.linspace(0.1, 0.9, 9)


# metrics.py imports the compiled nms extension, which the mAP code does not need
def load_anet():
    sys.modules.setdefault("nms", types.ModuleType("nms"))
    metrics_path = Path(cfg.METRICS_PATH)
    if not metrics_path.is_file():
        raise FileNotFoundError(
            "UnAV evaluation metrics were not found. Set UNAV100_METRICS_PATH "
            "to the official UnAV libs/utils/metrics.py file."
        )
    spec = importlib.util.spec_from_file_location("metrics_ov", metrics_path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.ANETdetection


def build_gt_json(out_path):
    ann = pd.read_parquet(os.path.join(cfg.ANNOTATION_DIR, "validation.parquet"))
    db = {}
    for vid, group in ann.groupby("video_id"):
        anns = []
        for _, row in group.iterrows():
            if row["event_label"] not in CLASS_TO_ID:
                continue
            ts, te = row["timestamp"]
            anns.append({"segment": [float(ts), float(te)], "label_id": CLASS_TO_ID[row["event_label"]]})
        if anns:
            db[vid] = {"subset": "validation", "annotations": anns}
    with open(out_path, "w") as f:
        json.dump({"database": db}, f)
    return out_path


def segments_from_scores(scores, threshold=0.0, dur=1.0):
    props, inev, st, run = [], False, 0, []
    for t in range(len(scores)):
        if scores[t] > threshold:
            if not inev:
                st, run, inev = t * dur, [], True
            run.append(scores[t])
        elif inev:
            props.append((st, t * dur, float(np.mean(run)))); inev = False
    if inev:
        props.append((st, len(scores) * dur, float(np.mean(run))))
    return props


def f1(tp, fp, fn):
    p = tp / max(tp + fp, 1e-9); r = tp / max(tp + fn, 1e-9)
    return 2 * p * r / max(p + r, 1e-9), p, r


def train_seen(spec, ckpt_path, n_epoch=5, lr=2e-5, seed=123, quiet=True):
    import random
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

    BG = spec.seen_bg
    collate = make_collate_seen(spec.num_seen, BG)
    train_ds = UnAV100SeenDataset(split="train", spec=spec)
    val_ds = UnAV100SeenDataset(split="val", spec=spec)
    tl = DataLoader(train_ds, batch_size=cfg.TRAIN_BATCH_SIZE, shuffle=True, num_workers=0,
                    pin_memory=True, collate_fn=collate)
    vl = DataLoader(val_ds, batch_size=cfg.VAL_BATCH_SIZE, shuffle=False, num_workers=0,
                    pin_memory=True, collate_fn=collate)

    model = RIVELMultiLabel(ovave_cfg).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = CosineAnnealingLR(opt, T_max=n_epoch, eta_min=1e-6)
    best = -1

    for epoch in range(n_epoch):
        model.train()
        for batch in tl:
            audio = batch["audio_features"].to(DEVICE); visual = batch["visual_features"].to(DEVICE)
            text = batch["text_features"].to(DEVICE)
            if text.dim() == 3:
                text = text[0]
            event_mask = batch["event_mask"].to(DEVICE); lengths = batch["lengths"].to(DEVICE)
            cats = batch["category_ids"]
            total = audio.new_tensor(0.0); n = 0
            for b in range(audio.shape[0]):
                L = lengths[b].item()
                for cid in cats[b]:
                    o = model(audio[b:b+1], visual[b:b+1], text, BG,
                              oracle_ids=torch.full((1,), cid, dtype=torch.long, device=DEVICE))
                    cls_avc = event_mask[b, :L, cid]
                    score = o["contrast_score"][0, :L]
                    contrast = F.binary_cross_entropy_with_logits(score, cls_avc)
                    fl = torch.full((L,), BG, dtype=torch.long, device=DEVICE); fl[cls_avc > 0.5] = cid
                    final = F.cross_entropy(o["final_logits"][0, :L], fl)
                    ret = F.cross_entropy(o["retrieval_logits"], torch.tensor([cid], device=DEVICE))
                    pv = F.cross_entropy(o["pv_logits"][0, :L], fl)
                    foreground = F.binary_cross_entropy(
                        o["target_state_prob"][0, :L].clamp(1e-6, 1 - 1e-6),
                        cls_avc,
                    )
                    bd = torch.zeros(L, device=DEVICE)
                    if L > 1:
                        bd[1:] = (cls_avc[1:] != cls_avc[:-1]).float()
                    bdl = F.binary_cross_entropy(o["boundary_prob"][0, :L].clamp(1e-6, 1 - 1e-6), bd)
                    total = total + final + 0.5 * pv + ret + 0.5 * contrast + 0.5 * foreground + 0.2 * bdl
                    n += 1
            if n == 0:
                continue
            loss = total / n
            opt.zero_grad()
            if not torch.isfinite(loss):
                continue
            loss.backward()
            if cfg.CLIP_GRADIENT > 0:
                clip_grad_norm_(model.parameters(), cfg.CLIP_GRADIENT)
            opt.step()
        # checkpoint selection: segment F1 on seen validation videos
        model.eval(); tp = fpp = fn = 0
        with torch.no_grad():
            for batch in vl:
                audio = batch["audio_features"].to(DEVICE); visual = batch["visual_features"].to(DEVICE)
                text = batch["text_features"].to(DEVICE)
                if text.dim() == 3:
                    text = text[0]
                event_mask = batch["event_mask"].to(DEVICE); lengths = batch["lengths"].to(DEVICE)
                cats = batch["category_ids"]
                for b in range(audio.shape[0]):
                    L = lengths[b].item()
                    for cid in cats[b]:
                        o = model(audio[b:b+1], visual[b:b+1], text, BG,
                                  oracle_ids=torch.tensor([cid], device=DEVICE))
                        pred = (o["contrast_score"][0, :L] > 0).cpu(); gt = (event_mask[b, :L, cid] > 0.5).cpu()
                        tp += int((pred & gt).sum()); fpp += int((pred & ~gt).sum()); fn += int((~pred & gt).sum())
        sf1 = f1(tp, fpp, fn)[0]
        if not quiet:
            print(f"  [{spec.name}] epoch {epoch}: seen val oracle-loc F1 {sf1:.4f}")
        if sf1 > best:
            best = sf1
            torch.save(model.state_dict(), ckpt_path)
        sched.step()
    return best


@torch.no_grad()
def eval_decompose(ckpt_path, spec, val_loader_full, gt_path, anet_cls, topk=5):
    """Localization, retrieval and end-to-end metrics for seen and unseen classes."""
    model = RIVELMultiLabel(ovave_cfg).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()

    oloc = {g: [0, 0, 0] for g in ("seen", "unseen")}  # tp, fp, fn
    ret = {g: {1: 0, 3: 0, 5: 0, "n": 0} for g in ("seen", "unseen")}
    e2e_rows = []  # (video, start, end, class, score)
    orc_rows = []

    def grp(c):
        return "unseen" if c in spec.unseen_set else "seen"

    for batch in val_loader_full:
        audio = batch["audio_features"].to(DEVICE); visual = batch["visual_features"].to(DEVICE)
        text = batch["text_features"].to(DEVICE)
        if text.dim() == 3:
            text = text[0]
        lengths = batch["lengths"].to(DEVICE); event_mask = batch["event_mask"].to(DEVICE)
        cats = batch["category_ids"]; vids = batch["video_ids"]
        for b in range(audio.shape[0]):
            L = lengths[b].item(); vid = vids[b]
            gt_classes = list(dict.fromkeys(cats[b]))
            ob = model(audio[b:b+1], visual[b:b+1], text, BG_FULL)
            topk_ids = ob["retrieval_logits"][0, :cfg.NUM_CLASSES].topk(k=topk).indices.tolist()
            # tau for the annotated and the retrieved classes
            need = set(gt_classes) | set(topk_ids)
            tau_cache = {}
            for c in need:
                oc = model(audio[b:b+1], visual[b:b+1], text, BG_FULL,
                           oracle_ids=torch.tensor([c], device=DEVICE))
                tau_cache[c] = oc["contrast_score"][0, :L].cpu().numpy()
            # recall, and localization given the annotated classes
            for c in gt_classes:
                g = grp(c); ret[g]["n"] += 1
                for k in (1, 3, 5):
                    if c in topk_ids[:k]:
                        ret[g][k] += 1
                tau = tau_cache[c]; pred = tau > 0
                gt = (event_mask[b, :L, c] > 0.5).cpu().numpy()
                oloc[g][0] += int((pred & gt).sum()); oloc[g][1] += int((pred & ~gt).sum())
                oloc[g][2] += int((~pred & gt).sum())
                for st, en, sc in segments_from_scores(tau):
                    orc_rows.append((vid, st, en, c, sc))
            # end to end: localize the top-k retrieved classes
            for c in topk_ids:
                for st, en, sc in segments_from_scores(tau_cache[c]):
                    e2e_rows.append((vid, st, en, c, sc))

    def map_split(rows):
        if not rows:
            return {"seen": 0.0, "unseen": 0.0, "all": 0.0}
        df = pd.DataFrame(rows, columns=["video-id", "t-start", "t-end", "label", "score"])
        det = anet_cls(gt_path, split="validation", tiou_thresholds=TIOUS)
        det.evaluate(df, verbose=False)
        ai = det.activity_index  # class id -> column
        sc = [col for lbl, col in ai.items() if lbl in spec.seen_set]
        uc = [col for lbl, col in ai.items() if lbl in spec.unseen_set]
        return {
            "seen": float(det.ap[:, sc].mean()) * 100 if sc else 0.0,
            "unseen": float(det.ap[:, uc].mean()) * 100 if uc else 0.0,
            "all": float(det.ap.mean()) * 100,
        }

    res = {"split": spec.name, "n_seen": spec.num_seen, "n_unseen": len(spec.unseen)}
    for g in ("seen", "unseen"):
        F1, P, R = f1(*oloc[g])
        n = max(ret[g]["n"], 1)
        res[f"oracle_loc_f1_{g}"] = round(F1, 4)
        res[f"recall1_{g}"] = round(ret[g][1] / n, 4)
        res[f"recall5_{g}"] = round(ret[g][5] / n, 4)
        res[f"n_gt_{g}"] = ret[g]["n"]
    res["e2e_map"] = {k: round(v, 3) for k, v in map_split(e2e_rows).items()}
    res["oracle_map"] = {k: round(v, 3) for k, v in map_split(orc_rows).items()}
    return res
