"""Target-rival role swap (Section 5.1, Supp. Table 3).

full swap: exchange target and rival features and negate their difference.
difference kept: full swap, but the difference keeps its sign.
difference only: negate the difference and nothing else.
"""

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import DEVICE, fmt, load_model, run_checkpoints

from dataset import OVAVEDataset
from rival_selection import compute_fused_logits, extract_top1_features
from temporal_adapter import compute_cross_modal_similarity

NORMAL = ["a_t", "v_t", "f_t", "pv_t", "ap_t", "vp_t", "fp_t", "f_r", "pv_r", "fp_r", "diff",
          "margin_f", "same", "a_is_t", "vf_is_t", "a_is_r", "vf_is_r", "conf_t", "conf_r",
          "ret_margin", "entropy", "a_r", "v_r"]
FULL_SWAP = ["a_r", "v_r", "f_r", "pv_r", "ap_r", "vp_r", "fp_r", "f_t", "pv_t", "fp_t", "-diff",
             "margin_f", "same", "a_is_r", "vf_is_r", "a_is_t", "vf_is_t", "conf_t", "conf_r",
             "ret_margin", "entropy", "a_t", "v_t"]
CONDITIONS = {
    "full swap": FULL_SWAP,
    "difference kept": [c if c != "-diff" else "diff" for c in FULL_SWAP],
    "difference only": [c if c != "diff" else "-diff" for c in NORMAL],
}


def named_features(model, out, af, vf, tf):
    """Decoder input features by name, with rival versions of the target-only ones."""
    a, v = model.temporal_adapter(af, vf)
    al, vl = compute_cross_modal_similarity(a, tf), compute_cross_modal_similarity(v, tf)
    fl = compute_fused_logits(al, vl)
    ap, a_top, _, _, _ = extract_top1_features(al)
    vp, v_top, _, _, _ = extract_top1_features(vl)
    fp, f_top, _, f_margin, _ = extract_top1_features(fl)
    b, t, _ = fl.shape
    dec, riv, attn = out["decode_ids"], out["rival_ids"], out["rival_attn"]
    tg = dec.view(b, 1, 1).expand(b, t, 1)
    rg = riv.unsqueeze(1).expand(b, t, riv.shape[1])

    def tgt(x):
        return torch.gather(x, -1, tg).squeeze(-1)

    def rvl(x):
        return (attn * torch.gather(x, -1, rg)).sum(-1)

    def is_t(top):
        return (top == dec.unsqueeze(1)).float()

    def is_r(top):
        return (top.unsqueeze(-1) == riv.unsqueeze(1)).any(-1).float()

    pv = out["pv_logits"]
    f = dict(a_t=tgt(al), v_t=tgt(vl), f_t=tgt(fl), pv_t=tgt(pv), ap_t=tgt(ap), vp_t=tgt(vp), fp_t=tgt(fp),
             a_r=rvl(al), v_r=rvl(vl), f_r=rvl(fl), pv_r=rvl(pv), ap_r=rvl(ap), vp_r=rvl(vp), fp_r=rvl(fp))
    f["diff"] = f["pv_r"] - f["pv_t"]
    f["-diff"] = -f["diff"]
    f.update(margin_f=f_margin, same=(a_top == v_top).float(),
             a_is_t=is_t(a_top), vf_is_t=is_t(v_top) + is_t(f_top),
             a_is_r=is_r(a_top), vf_is_r=is_r(v_top) + is_r(f_top),
             conf_t=out["retrieval_conf"].unsqueeze(1).expand(b, t),
             conf_r=out["rival_conf"].unsqueeze(1).expand(b, t),
             ret_margin=out["retrieval_margin"].unsqueeze(1).expand(b, t),
             entropy=out["rival_attn_entropy"])
    return f


@torch.no_grad()
def main():
    dataset = OVAVEDataset(split="test", eval_data_type="total")
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    bg = dataset.bg_flag
    flips = {name: [] for name in CONDITIONS}
    changes = {name: [] for name in CONDITIONS}
    for seed, ckpt in run_checkpoints("rivel").items():
        model = load_model(ckpt)
        count = {name: [0, 0, 0] for name in CONDITIONS}  # segments, sign flips, label changes
        for af, vf, tf, _, _, al, _, _ in loader:
            af, vf, tf, al = af.to(DEVICE), vf.to(DEVICE), tf[0].to(DEVICE), al.to(DEVICE)
            out = model(af, vf, tf, bg)
            feats = named_features(model, out, af, vf, tf)
            rebuilt = torch.stack([feats[k] for k in NORMAL], dim=-1)
            assert (rebuilt - out["temporal_input"]).abs().max() < 1e-4
            tau = out["contrast_score"]
            num_classes = out["pv_logits"].shape[-1]
            dec = out["decode_ids"]
            direction = (torch.nn.functional.one_hot(dec, num_classes)
                         - torch.nn.functional.one_hot(torch.full_like(dec, bg), num_classes)).float().unsqueeze(1)
            pred = out["final_logits"].argmax(-1)
            fg = al == 1
            for name, order in CONDITIONS.items():
                x = torch.stack([feats[k] for k in order], dim=-1)
                score = model.contrast_scale * model.temporal_decoder(x)["causal_score"]
                swapped_pred = (out["pv_logits"] + score.unsqueeze(-1) * direction).argmax(-1)
                count[name][0] += fg.sum().item()
                count[name][1] += ((tau > 0) & (score < 0) & fg).sum().item()
                count[name][2] += ((swapped_pred != pred) & fg).sum().item()
        for name, (n, flip, change) in count.items():
            flips[name].append(100 * flip / n)
            changes[name].append(100 * change / n)
            print(f"seed {seed} {name:16s} sign flip {flips[name][-1]:5.1f}  label change {changes[name][-1]:5.1f}")
    print("\nForeground test segments (%), mean ± std over seeds")
    for name in CONDITIONS:
        print(f"  {name:16s} tau sign flip {fmt(flips[name])}   label change {fmt(changes[name])}")


if __name__ == "__main__":
    main()
