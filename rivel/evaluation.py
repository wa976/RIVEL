import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from utils.eval_metrics import event_level, segment_level

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# *_restrict: only the target and background can be predicted
READOUTS = ("final", "stage1_fused", "stage2_pv", "stage3_restrict", "stage4_restrict")
DUMP_KEYS = (
    "retrieval_logits", "retrieval_ids", "decode_ids", "rival_ids", "contrast_score",
    "pv_target_logit", "rival_minus_target", "temporal_input", "pv_logits", "final_logits",
)


def apply_options(checkpoint):
    """Restore the RIVEL_* variables the checkpoint was trained with."""
    for key in [k for k in os.environ if k.startswith("RIVEL_")]:
        if key not in ("RIVEL_CKPT_ROOT", "RIVEL_OUTPUT_DIR"):
            del os.environ[key]
    path = Path(checkpoint).with_name("options.json")
    options = json.loads(path.read_text()) if path.is_file() else {}
    os.environ.update(options)
    return options


def load_model(checkpoint):
    apply_options(checkpoint)
    from config import cfg
    from localizer import RIVEL

    model = RIVEL(cfg).to(DEVICE)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE))
    return model.eval()


def video_metrics(pred, full_label, avc_label, category, bg_flag):
    """Acc, Seg-F1 and Eve-F1 of one video."""
    steps = len(pred)
    pred_mat = np.zeros((bg_flag + 1, steps))
    pred_mat[pred, np.arange(steps)] = 1.0
    gt_mat = np.zeros((bg_flag + 1, steps))
    if category != bg_flag:
        gt_mat[category] = avc_label
    gt_mat[bg_flag] = 1 - avc_label
    acc = float((pred == full_label).mean())
    return acc, segment_level(pred_mat, gt_mat), event_level(pred_mat, gt_mat)


def readout_predictions(outputs, bg_flag):
    """Predicted labels, [B, len(READOUTS), T]."""
    decode = outputs["decode_ids"]
    num_classes = outputs["pv_logits"].shape[-1]
    keep = torch.zeros(decode.shape[0], 1, num_classes, device=decode.device)
    keep.scatter_(-1, decode.view(-1, 1, 1), 1.0)
    keep[..., bg_flag] = 1.0

    def restrict(logits):
        return logits * keep + (1.0 - keep) * (-1e4)

    preds = [
        outputs["final_logits"].argmax(-1),
        outputs["fused_logits"].argmax(-1),
        outputs["pv_logits"].argmax(-1),
        restrict(outputs["pv_logits"]).argmax(-1),
        restrict(outputs["final_logits"]).argmax(-1),
    ]
    return torch.stack(preds, dim=1)


@torch.no_grad()
def predict(model, dataset, target="retrieved", batch_size=32):
    """Outputs and metrics of every video, as arrays."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    bg = dataset.bg_flag
    store = {k: [] for k in DUMP_KEYS}
    store.update(cl=[], fl=[], al=[], vid=[], preds=[], metrics=[])
    for af, vf, tf, fl, _, al, cl, vid in loader:
        af, vf, tf = af.to(DEVICE), vf.to(DEVICE), tf[0].to(DEVICE)
        cl = cl.squeeze(1).to(DEVICE)
        oracle = cl.clamp(max=bg) if target == "oracle" else None
        out = model(af, vf, tf, bg, oracle_ids=oracle)
        preds = readout_predictions(out, bg).cpu().numpy()
        fl_np, al_np, cl_np = fl.numpy(), al.numpy(), cl.cpu().numpy()
        for i in range(len(cl_np)):
            store["metrics"].append([
                video_metrics(preds[i, r], fl_np[i], al_np[i], int(cl_np[i]), bg)
                for r in range(len(READOUTS))
            ])
        for k in DUMP_KEYS:
            v = out[k].float().cpu().numpy() if out[k].is_floating_point() else out[k].cpu().numpy()
            store[k].append(v.astype(np.float16) if k in ("pv_logits", "final_logits", "temporal_input") else v)
        store["cl"].append(cl_np)
        store["fl"].append(fl_np)
        store["al"].append(al_np)
        store["vid"].extend(vid)
        store["preds"].append(preds.astype(np.int16))
    arrays = {k: np.concatenate(v) for k, v in store.items() if k not in ("vid", "metrics")}
    arrays["vid"] = np.array(store["vid"])
    arrays["metrics"] = np.array(store["metrics"], dtype=np.float32)
    arrays["cls_type"] = dataset.split_meta_df["cls_type"].values.astype(str)
    arrays["cls_name"] = dataset.split_meta_df["cls_name"].values.astype(str)
    arrays["readouts"] = np.array(READOUTS)
    arrays["bg_flag"] = np.array(bg)
    arrays["text_list"] = np.array(dataset.text_list)
    return arrays


def subsets(arrays):
    """Video masks.

    seen/unseen is the benchmark split, including background-only videos (Table 2).
    seen_event/unseen_event has event videos only (Section 5).
    """
    cls_type = arrays["cls_type"]
    event = arrays["cl"] != int(arrays["bg_flag"])
    return {
        "total": np.ones(len(event), dtype=bool),
        "seen": cls_type == "close",
        "unseen": cls_type == "open",
        "seen_event": event & (cls_type == "close"),
        "unseen_event": event & (cls_type == "open"),
        "background_only": ~event,
    }


def summarize(metrics):
    m = np.asarray(metrics).mean(axis=0) * 100
    return {"acc": m[0], "seg": m[1], "eve": m[2], "avg": m.mean()}
