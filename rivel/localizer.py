import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from temporal_adapter import (
    BaselineTemporalFeatureAdapter,
    compute_cross_modal_similarity,
)
from rival_selection import (
    compute_fused_logits,
    extract_top1_features,
    MLP,
)
from retriever import AttentionWeightedRetriever


def _rivel_env(name, default=""):
    return os.environ.get(f"RIVEL_{name}", default)


# Indices into the 23-dim decoder input (temporal_input in RIVEL.forward), see Table 1
_TARGET_IDX = [0, 1, 2, 3, 4, 5, 6]
_RIVAL_IDX = [7, 8, 9, 10, 21, 22]
_CONTEXT_IDX = list(range(11, 21))
# RIVEL_DECODER_INPUT (Supp. Table 2): feature groups set to zero
_ZERO_MASK = {
    "context_only": _TARGET_IDX + _RIVAL_IDX,
    "target_rival": _CONTEXT_IDX,
    "target_context": _RIVAL_IDX,
    "rival_context": _TARGET_IDX,
}
# single-group inputs: only the audio, visual, fused and PV logits of that group
_STRICT_KEEP = {
    "target_only": [0, 1, 2, 3],
    "rival_only": [7, 8, 21, 22],
}


def _decoder_input():
    value = _rivel_env("DECODER_INPUT", "full")
    if value != "full" and value not in _ZERO_MASK and value not in _STRICT_KEEP:
        raise ValueError(f"Unknown RIVEL_DECODER_INPUT: {value}")
    return value


class LinearContrastDecoder(nn.Module):
    """Linear head of Section 5.3."""

    def __init__(self, in_dim):
        super().__init__()
        self.causal_score = nn.Linear(in_dim, 1)

    def forward(self, x):
        return {"causal_score": self.causal_score(x).squeeze(-1)}


class TemporalContrastDecoder(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, dropout=0.1, n_heads=4):
        super().__init__()
        # segment_mlp (Section 5.3): same layers, no mixing across segments
        self.segment_wise = _rivel_env("DECODER", "temporal") == "segment_mlp"
        kernel_size = 1 if self.segment_wise else 3
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.conv1 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=kernel_size, padding=kernel_size // 2)
        self.norm1 = nn.BatchNorm1d(hidden_dim)
        self.norm2 = nn.BatchNorm1d(hidden_dim)

        self.attn_norm = nn.LayerNorm(hidden_dim)
        self.self_attn = nn.MultiheadAttention(hidden_dim, n_heads, dropout=dropout, batch_first=True)
        self.attn_ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.ffn_norm = nn.LayerNorm(hidden_dim)

        self.causal_score = nn.Linear(hidden_dim, 1)  # tau before scaling
        self.state_logits = nn.Linear(hidden_dim, 3)
        self.boundary = nn.Linear(hidden_dim, 1)  # only trained on UnAV-100

    def forward(self, x):
        h = self.in_proj(x)
        h_t = h.transpose(1, 2)
        h_t = self.norm1(self.conv1(h_t))
        h_t = F.gelu(h_t)
        h_t = self.norm2(self.conv2(h_t))
        h_t = F.gelu(h_t)
        h = h + h_t.transpose(1, 2)

        h2 = self.attn_norm(h)
        attn_mask = None
        if self.segment_wise:
            steps = h2.shape[1]
            attn_mask = ~torch.eye(steps, dtype=torch.bool, device=h2.device)
        attn_out, _ = self.self_attn(h2, h2, h2, attn_mask=attn_mask)
        h = h + attn_out
        h2 = self.ffn_norm(h)
        h = h + self.attn_ffn(h2)

        return {
            "causal_score": self.causal_score(h).squeeze(-1),
            "state_logits": self.state_logits(h),
            "boundary_logit": self.boundary(h).squeeze(-1),
        }


class RIVEL(nn.Module):
    def __init__(self, cfg, hidden_dim=128, dropout=0.1, rival_k=3):
        super().__init__()
        self.rival_k = rival_k
        self.temporal_adapter = BaselineTemporalFeatureAdapter(cfg)
        self.audio_proposal_head = MLP(in_dim=5, hidden_dim=hidden_dim, out_dim=1, dropout=dropout)
        self.visual_proposal_head = MLP(in_dim=5, hidden_dim=hidden_dim, out_dim=1, dropout=dropout)
        self.visual_verify_head = MLP(in_dim=8, hidden_dim=hidden_dim, out_dim=1, dropout=dropout)
        self.audio_verify_head = MLP(in_dim=8, hidden_dim=hidden_dim, out_dim=1, dropout=dropout)
        self.retriever = AttentionWeightedRetriever(hidden_dim=hidden_dim, dropout=dropout)
        self.rival_attn_head = MLP(in_dim=8, hidden_dim=hidden_dim, out_dim=1, dropout=dropout)
        self.decoder_input = _decoder_input()
        decoder_in_dim = len(_STRICT_KEEP.get(self.decoder_input, range(23)))
        decoder_type = _rivel_env("DECODER", "temporal")
        if decoder_type == "linear":
            self.temporal_decoder = LinearContrastDecoder(decoder_in_dim)
        elif decoder_type in ("temporal", "segment_mlp"):
            self.temporal_decoder = TemporalContrastDecoder(
                in_dim=decoder_in_dim,
                hidden_dim=hidden_dim,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown RIVEL_DECODER: {decoder_type}")

        self.rival_attn_prior_scale = nn.Parameter(torch.tensor(2.0))
        self.rival_attn_pv_scale = nn.Parameter(torch.tensor(1.5))
        self.rival_attn_hard_mix = nn.Parameter(torch.tensor(1.25))
        self.rival_attn_temp_raw = nn.Parameter(torch.tensor(-2.0))

        self.causal_scale = nn.Parameter(torch.tensor(1.0))

    @property
    def contrast_scale(self):
        return self.causal_scale

    def forward(self, audio_features, visual_features, text_features, bg_flag, oracle_ids=None):
        adapted_audio, adapted_visual = self.temporal_adapter(audio_features, visual_features)
        audio_logits = compute_cross_modal_similarity(adapted_audio, text_features)
        visual_logits = compute_cross_modal_similarity(adapted_visual, text_features)
        fused_logits = compute_fused_logits(audio_logits, visual_logits)

        audio_probs, audio_top1_idx, audio_top1_conf, audio_margin, audio_entropy = extract_top1_features(audio_logits)
        visual_probs, visual_top1_idx, visual_top1_conf, visual_margin, visual_entropy = extract_top1_features(visual_logits)
        fused_probs, fused_top1_idx, fused_top1_conf, fused_margin, fused_entropy = extract_top1_features(fused_logits)

        batch_size, time_steps, num_classes = fused_logits.shape
        same_top1 = (audio_top1_idx == visual_top1_idx).float()

        audio_summary = torch.stack([audio_top1_conf, audio_margin, audio_entropy, same_top1], dim=-1)
        visual_summary = torch.stack([visual_top1_conf, visual_margin, visual_entropy, same_top1], dim=-1)
        audio_summary_exp = audio_summary.unsqueeze(2).expand(batch_size, time_steps, num_classes, audio_summary.shape[-1])
        visual_summary_exp = visual_summary.unsqueeze(2).expand(batch_size, time_steps, num_classes, visual_summary.shape[-1])

        audio_prop_input = torch.cat(
            [audio_logits.unsqueeze(-1), audio_probs.unsqueeze(-1), audio_summary_exp[..., :2], fused_logits.unsqueeze(-1)],
            dim=-1,
        )
        visual_prop_input = torch.cat(
            [visual_logits.unsqueeze(-1), visual_probs.unsqueeze(-1), visual_summary_exp[..., :2], fused_logits.unsqueeze(-1)],
            dim=-1,
        )
        class_pair = torch.stack(
            [
                audio_logits, visual_logits, fused_logits,
                torch.abs(audio_logits - visual_logits),
                F.relu(audio_logits * visual_logits),
                0.5 * (audio_logits + visual_logits),
                audio_probs, visual_probs,
            ],
            dim=-1,
        )

        audio_proposal = self.audio_proposal_head(audio_prop_input.reshape(-1, audio_prop_input.shape[-1])).reshape(batch_size, time_steps, num_classes)
        visual_proposal = self.visual_proposal_head(visual_prop_input.reshape(-1, visual_prop_input.shape[-1])).reshape(batch_size, time_steps, num_classes)
        visual_verify = self.visual_verify_head(class_pair.reshape(-1, class_pair.shape[-1])).reshape(batch_size, time_steps, num_classes)
        audio_verify = self.audio_verify_head(class_pair.reshape(-1, class_pair.shape[-1])).reshape(batch_size, time_steps, num_classes)

        a2v_score = audio_proposal * torch.sigmoid(visual_verify)
        v2a_score = visual_proposal * torch.sigmoid(audio_verify)
        pv_logits = fused_logits + 0.5 * (a2v_score + v2a_score)

        retrieval_logits = self.retriever(audio_logits, visual_logits, fused_logits, pv_logits)
        retrieval_probs = F.softmax(retrieval_logits, dim=-1)
        retrieved_ids = retrieval_logits.argmax(dim=-1)
        if oracle_ids is None:
            decode_ids = retrieved_ids
        else:
            # -1: use the retrieved target
            decode_ids = torch.where(oracle_ids >= 0, oracle_ids, retrieved_ids)

        retrieval_logits_masked = retrieval_logits.clone()
        retrieval_logits_masked.scatter_(1, decode_ids.unsqueeze(-1), -1e9)
        rival_k = min(self.rival_k, max(1, num_classes - 1))
        rival_topk = retrieval_logits_masked.topk(k=rival_k, dim=-1)
        rival_ids = rival_topk.indices
        rival_prior_logits = rival_topk.values
        decode_conf = torch.gather(retrieval_probs, -1, decode_ids.unsqueeze(-1)).squeeze(-1)
        rival_conf_all = torch.gather(retrieval_probs, -1, rival_ids)
        rival_top1_conf = rival_conf_all[:, 0]
        retrieval_margin = decode_conf - rival_top1_conf

        target_gather = decode_ids.view(batch_size, 1, 1).expand(batch_size, time_steps, 1)
        rival_gather = rival_ids.unsqueeze(1).expand(batch_size, time_steps, rival_k)

        audio_target_logit = torch.gather(audio_logits, -1, target_gather).squeeze(-1)
        visual_target_logit = torch.gather(visual_logits, -1, target_gather).squeeze(-1)
        fused_target_logit = torch.gather(fused_logits, -1, target_gather).squeeze(-1)
        pv_target_logit = torch.gather(pv_logits, -1, target_gather).squeeze(-1)
        audio_target_prob = torch.gather(audio_probs, -1, target_gather).squeeze(-1)
        visual_target_prob = torch.gather(visual_probs, -1, target_gather).squeeze(-1)
        fused_target_prob = torch.gather(fused_probs, -1, target_gather).squeeze(-1)

        audio_rival_logits = torch.gather(audio_logits, -1, rival_gather)
        visual_rival_logits = torch.gather(visual_logits, -1, rival_gather)
        fused_rival_logits = torch.gather(fused_logits, -1, rival_gather)
        pv_rival_logits = torch.gather(pv_logits, -1, rival_gather)
        fused_rival_probs = torch.gather(fused_probs, -1, rival_gather)
        rival_minus_target_all = pv_rival_logits - pv_target_logit.unsqueeze(-1)

        if self.decoder_input == "rival_only":
            # drop everything that depends on the target
            zeros = torch.zeros_like(pv_rival_logits)
            rival_attn_input = torch.stack(
                [
                    audio_rival_logits, visual_rival_logits, fused_rival_logits, pv_rival_logits,
                    zeros, zeros,
                    rival_prior_logits.unsqueeze(1).expand(batch_size, time_steps, rival_k),
                    zeros,
                ],
                dim=-1,
            )
        else:
            rival_attn_input = torch.stack(
                [
                    audio_rival_logits, visual_rival_logits, fused_rival_logits, pv_rival_logits,
                    fused_rival_probs, rival_minus_target_all,
                    rival_conf_all.unsqueeze(1).expand(batch_size, time_steps, rival_k),
                    retrieval_margin.unsqueeze(1).unsqueeze(-1).expand(batch_size, time_steps, rival_k),
                ],
                dim=-1,
            )
        rival_attn_logits = self.rival_attn_head(
            rival_attn_input.reshape(-1, rival_attn_input.shape[-1])
        ).reshape(batch_size, time_steps, rival_k)
        rival_attn_logits = (
            rival_attn_logits
            + self.rival_attn_prior_scale * rival_prior_logits.unsqueeze(1)
            + self.rival_attn_pv_scale * pv_rival_logits
        )
        rival_attn_temp = 0.1 + F.softplus(self.rival_attn_temp_raw)
        rival_attn_soft = F.softmax(rival_attn_logits / rival_attn_temp, dim=-1)
        rival_hard_idx = rival_attn_soft.argmax(dim=-1, keepdim=True)
        rival_attn_hard = torch.zeros_like(rival_attn_soft).scatter_(-1, rival_hard_idx, 1.0)
        rival_attn_st = rival_attn_hard - rival_attn_soft.detach() + rival_attn_soft
        hard_mix = torch.sigmoid(self.rival_attn_hard_mix)
        rival_attn = hard_mix * rival_attn_st + (1.0 - hard_mix) * rival_attn_soft

        audio_rival_logit = (rival_attn * audio_rival_logits).sum(dim=-1)
        visual_rival_logit = (rival_attn * visual_rival_logits).sum(dim=-1)
        fused_rival_logit = (rival_attn * fused_rival_logits).sum(dim=-1)
        pv_rival_logit = (rival_attn * pv_rival_logits).sum(dim=-1)
        fused_rival_prob = (rival_attn * fused_rival_probs).sum(dim=-1)
        rival_minus_target = (rival_attn * rival_minus_target_all).sum(dim=-1)

        audio_is_target = (audio_top1_idx == decode_ids.unsqueeze(1)).float()
        visual_is_target = (visual_top1_idx == decode_ids.unsqueeze(1)).float()
        fused_is_target = (fused_top1_idx == decode_ids.unsqueeze(1)).float()
        audio_is_rival = (audio_top1_idx.unsqueeze(-1) == rival_ids.unsqueeze(1)).any(dim=-1).float()
        visual_is_rival = (visual_top1_idx.unsqueeze(-1) == rival_ids.unsqueeze(1)).any(dim=-1).float()
        fused_is_rival = (fused_top1_idx.unsqueeze(-1) == rival_ids.unsqueeze(1)).any(dim=-1).float()
        rival_attn_entropy = -(rival_attn * torch.log(rival_attn.clamp_min(1e-8))).sum(dim=-1)

        temporal_input = torch.stack(
            [
                audio_target_logit,
                visual_target_logit,
                fused_target_logit,
                pv_target_logit,
                audio_target_prob,
                visual_target_prob,
                fused_target_prob,
                fused_rival_logit,
                pv_rival_logit,
                fused_rival_prob,
                rival_minus_target,
                fused_margin,
                same_top1,
                audio_is_target,
                visual_is_target + fused_is_target,
                audio_is_rival,
                visual_is_rival + fused_is_rival,
                decode_conf.unsqueeze(1).expand(batch_size, time_steps),
                rival_top1_conf.unsqueeze(1).expand(batch_size, time_steps),
                retrieval_margin.unsqueeze(1).expand(batch_size, time_steps),
                rival_attn_entropy,
                audio_rival_logit,
                visual_rival_logit,
            ],
            dim=-1,
        )
        if self.decoder_input in _STRICT_KEEP:
            temporal_input = temporal_input[..., _STRICT_KEEP[self.decoder_input]]
        elif self.decoder_input in _ZERO_MASK:
            temporal_input = temporal_input.clone()
            temporal_input[..., _ZERO_MASK[self.decoder_input]] = 0.0
        decoder_out = self.temporal_decoder(temporal_input)

        contrast_score = self.contrast_scale * decoder_out["causal_score"]
        if "state_logits" not in decoder_out:
            # linear head: derive the states from the score
            decoder_out["state_logits"] = torch.stack(
                [contrast_score, -contrast_score, torch.zeros_like(contrast_score)], dim=-1
            )
            decoder_out["boundary_logit"] = torch.zeros_like(contrast_score)

        state_probs = F.softmax(decoder_out["state_logits"], dim=-1)
        state_probs = torch.nan_to_num(state_probs, nan=1.0 / 3.0, posinf=1.0, neginf=0.0).clamp(1e-6, 1.0 - 1e-6)
        state_probs = state_probs / state_probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        target_state_prob = state_probs[..., 0]
        rival_state_prob = state_probs[..., 1]
        background_state_prob = state_probs[..., 2]
        boundary_prob = torch.sigmoid(decoder_out["boundary_logit"])
        boundary_prob = torch.nan_to_num(boundary_prob, nan=0.5, posinf=1.0, neginf=0.0).clamp(1e-6, 1.0 - 1e-6)

        # Eq. 7: +tau on the target, -tau on background
        target_onehot = F.one_hot(decode_ids, num_classes=num_classes).float().unsqueeze(1)
        bg_onehot = F.one_hot(torch.full_like(decode_ids, bg_flag), num_classes=num_classes).float().unsqueeze(1)

        final_logits = pv_logits + contrast_score.unsqueeze(-1) * (target_onehot - bg_onehot)

        # Table 3: stop after stage 1, 2 or 3
        max_stage = int(_rivel_env("MAX_STAGE", "4"))
        if max_stage <= 1:
            final_logits = fused_logits
        elif max_stage == 2:
            final_logits = pv_logits
        elif max_stage == 3:
            # only the retrieved class and background can be predicted
            keep = target_onehot + bg_onehot
            final_logits = pv_logits * keep + (1.0 - keep) * (-1e4)
        target_final_logit = (final_logits * target_onehot).sum(dim=-1)
        bg_final_logit = (final_logits * bg_onehot).sum(dim=-1)

        return {
            "audio_logits": audio_logits,
            "visual_logits": visual_logits,
            "fused_logits": fused_logits,
            "pv_logits": pv_logits,
            "final_logits": final_logits,
            "audio_top1_idx": audio_top1_idx,
            "visual_top1_idx": visual_top1_idx,
            "fused_top1_idx": fused_top1_idx,
            "pv_top1_idx": pv_logits.argmax(dim=-1),
            "final_top1_idx": final_logits.argmax(dim=-1),
            "same_top1": same_top1,
            "target_state_prob": target_state_prob,
            "rival_state_prob": rival_state_prob,
            "background_state_prob": background_state_prob,
            "boundary_prob": boundary_prob,
            "state_logits": decoder_out["state_logits"],
            "contrast_score": contrast_score,
            "retrieval_logits": retrieval_logits,
            "retrieval_ids": retrieved_ids,
            "decode_ids": decode_ids,
            "rival_ids": rival_ids,
            "retrieval_conf": decode_conf,
            "rival_conf": rival_top1_conf,
            "retrieval_margin": retrieval_margin,
            "rival_attn": rival_attn,
            "rival_attn_entropy": rival_attn_entropy,
            "audio_is_target": audio_is_target,
            "visual_is_target": visual_is_target,
            "fused_is_target": fused_is_target,
            "audio_is_rival": audio_is_rival,
            "visual_is_rival": visual_is_rival,
            "fused_is_rival": fused_is_rival,
            "pv_target_logit": pv_target_logit,
            "pv_rival_logit": pv_rival_logit,
            "rival_minus_target": rival_minus_target,
            "target_final_logit": target_final_logit,
            "bg_final_logit": bg_final_logit,
            "target_bg_margin": target_final_logit - bg_final_logit,
            "temporal_input": temporal_input.detach(),
        }
