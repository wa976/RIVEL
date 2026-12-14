"""OV-AVEBench model on AVE without training (Section 4.4, Supp. Tables 10 and 12)."""

import numpy as np
import torch
from torch.utils.data import DataLoader

from ave_data import AVE_CLASSES, BG, AVEDataset

from common import DEVICE, SEEDS, checkpoint_path, fmt, load_model, summarize, video_metrics
from dataset import OVAVEDataset

# AVE classes that also exist in OV-AVEBench, possibly under another name
# (Cat: cat purring, Horse: horse clip-clop)
SEEN_OVERLAP = {"Acoustic guitar", "Banjo", "Cat", "Female speech, woman speaking",
                "Fixed-wing aircraft, airplane", "Horse", "Mandolin", "Race car, auto racing", "Violin, fiddle"}
UNSEEN_OVERLAP = {"Bark", "Bus", "Chainsaw", "Church bell", "Helicopter", "Train horn"}
GROUPS = {
    "all": set(AVE_CLASSES),
    "overlap seen classes": SEEN_OVERLAP,
    "overlap unseen classes only": UNSEEN_OVERLAP,
    "absent from OV-AVEBench": set(AVE_CLASSES) - SEEN_OVERLAP - UNSEEN_OVERLAP,
}


@torch.no_grad()
def run(model, loader, bg, exclude_bg=False):
    """exclude_bg: never retrieve background as the target."""
    preds, retrieved = [], []
    for af, vf, tf, *_ in loader:
        af, vf, tf = af.to(DEVICE), vf.to(DEVICE), tf[0].to(DEVICE)
        out = model(af, vf, tf, bg)
        if exclude_bg:
            target = out["retrieval_logits"][:, :bg].argmax(-1)
            out = model(af, vf, tf, bg, oracle_ids=target)
        preds.append(out["final_logits"].argmax(-1).cpu())
        retrieved.append(out["retrieval_ids"].cpu())
    return torch.cat(preds).numpy(), torch.cat(retrieved).numpy()


def main():
    ave = AVEDataset("test")
    ave_loader = DataLoader(ave, batch_size=32, shuffle=False)
    gt = np.stack([ave[i][3].numpy() for i in range(len(ave))])
    names = np.array([s[4] for s in ave.samples])
    ov = OVAVEDataset(split="test", eval_data_type="total")
    ov_loader = DataLoader(ov, batch_size=32, shuffle=False)
    rows = {k: [] for k in ("acc", "retrieved bg", "acc, no bg retrieval", "OV-AVEBench Avg, no bg retrieval")}
    groups = {g: [] for g in GROUPS}
    for seed in SEEDS:
        model = load_model(checkpoint_path(seed))
        pred, retrieved = run(model, ave_loader, BG)
        pred_ev, _ = run(model, ave_loader, BG, exclude_bg=True)
        correct = pred == gt
        rows["acc"].append(correct.mean() * 100)
        rows["retrieved bg"].append((retrieved == BG).mean() * 100)
        rows["acc, no bg retrieval"].append((pred_ev == gt).mean() * 100)
        for g, classes in GROUPS.items():
            groups[g].append(correct[np.isin(names, list(classes))].mean() * 100)
        ov_pred, _ = run(model, ov_loader, ov.bg_flag, exclude_bg=True)
        m = []
        for i in range(len(ov)):
            _, _, _, fl, _, al, cl, _ = ov[i]
            m.append(video_metrics(ov_pred[i], fl.numpy(), al.numpy(), int(cl), ov.bg_flag))
        rows["OV-AVEBench Avg, no bg retrieval"].append(summarize(np.array(m))["avg"])
        print(f"seed {seed}: " + ", ".join(f"{k} {v[-1]:.2f}" for k, v in rows.items()), flush=True)
    print("\nAVE test, mean ± std over seeds")
    for k, v in rows.items():
        print(f"  {k:34s} {fmt(v)}")
    print("Accuracy by class overlap: classes / videos / accuracy")
    for g, classes in GROUPS.items():
        print(f"  {g:28s} {len(classes):3d} {np.isin(names, list(classes)).sum():4d}  {fmt(groups[g])}")


if __name__ == "__main__":
    main()
