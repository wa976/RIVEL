"""RIVEL for UnAV-100, where several events can overlap.

Each queried class is compared with background instead of rival classes.
"""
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
from localizer import TemporalContrastDecoder


class RIVELMultiLabel(nn.Module):
    def __init__(self, cfg, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.temporal_adapter = BaselineTemporalFeatureAdapter(cfg)
        self.audio_proposal_head = MLP(in_dim=5, hidden_dim=hidden_dim, out_dim=1, dropout=dropout)
        self.visual_proposal_head = MLP(in_dim=5, hidden_dim=hidden_dim, out_dim=1, dropout=dropout)
        self.visual_verify_head = MLP(in_dim=8, hidden_dim=hidden_dim, out_dim=1, dropout=dropout)
        self.audio_verify_head = MLP(in_dim=8, hidden_dim=hidden_dim, out_dim=1, dropout=dropout)
        self.retriever = AttentionWeightedRetriever(hidden_dim=hidden_dim, dropout=dropout)

        self.temporal_decoder = TemporalContrastDecoder(
            in_dim=23,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.contrast_scale = nn.Parameter(torch.tensor(1.0))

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
        audio_summary_exp = audio_summary.unsqueeze(2).expand(batch_size, time_steps, num_classes, 4)
        visual_summary_exp = visual_summary.unsqueeze(2).expand(batch_size, time_steps, num_classes, 4)

        audio_prop_input = torch.cat([audio_logits.unsqueeze(-1), audio_probs.unsqueeze(-1), audio_summary_exp[..., :2], fused_logits.unsqueeze(-1)], dim=-1)
        visual_prop_input = torch.cat([visual_logits.unsqueeze(-1), visual_probs.unsqueeze(-1), visual_summary_exp[..., :2], fused_logits.unsqueeze(-1)], dim=-1)
        class_pair = torch.stack([audio_logits, visual_logits, fused_logits, torch.abs(audio_logits - visual_logits), F.relu(audio_logits * visual_logits), 0.5 * (audio_logits + visual_logits), audio_probs, visual_probs], dim=-1)

        audio_proposal = self.audio_proposal_head(audio_prop_input.reshape(-1, 5)).reshape(batch_size, time_steps, num_classes)
        visual_proposal = self.visual_proposal_head(visual_prop_input.reshape(-1, 5)).reshape(batch_size, time_steps, num_classes)
        visual_verify = self.visual_verify_head(class_pair.reshape(-1, 8)).reshape(batch_size, time_steps, num_classes)
        audio_verify = self.audio_verify_head(class_pair.reshape(-1, 8)).reshape(batch_size, time_steps, num_classes)

        a2v_score = audio_proposal * torch.sigmoid(visual_verify)
        v2a_score = visual_proposal * torch.sigmoid(audio_verify)
        pv_logits = fused_logits + 0.5 * (a2v_score + v2a_score)

        retrieval_logits = self.retriever(audio_logits, visual_logits, fused_logits, pv_logits)
        retrieval_probs = F.softmax(retrieval_logits, dim=-1)
        retrieved_ids = retrieval_logits.argmax(dim=-1)
        decode_ids = oracle_ids if oracle_ids is not None else retrieved_ids

        decode_conf = torch.gather(retrieval_probs, -1, decode_ids.unsqueeze(-1)).squeeze(-1)

        target_gather = decode_ids.view(batch_size, 1, 1).expand(batch_size, time_steps, 1)
        audio_target_logit = torch.gather(audio_logits, -1, target_gather).squeeze(-1)
        visual_target_logit = torch.gather(visual_logits, -1, target_gather).squeeze(-1)
        fused_target_logit = torch.gather(fused_logits, -1, target_gather).squeeze(-1)
        pv_target_logit = torch.gather(pv_logits, -1, target_gather).squeeze(-1)
        audio_target_prob = torch.gather(audio_probs, -1, target_gather).squeeze(-1)
        visual_target_prob = torch.gather(visual_probs, -1, target_gather).squeeze(-1)
        fused_target_prob = torch.gather(fused_probs, -1, target_gather).squeeze(-1)

        # background takes the place of the rival
        bg_gather = torch.full_like(target_gather, bg_flag)
        null_audio_logit = torch.gather(audio_logits, -1, bg_gather).squeeze(-1)
        null_visual_logit = torch.gather(visual_logits, -1, bg_gather).squeeze(-1)
        null_fused_logit = torch.gather(fused_logits, -1, bg_gather).squeeze(-1)
        null_pv_logit = torch.gather(pv_logits, -1, bg_gather).squeeze(-1)
        null_fused_prob = torch.gather(fused_probs, -1, bg_gather).squeeze(-1)
        null_minus_target = null_pv_logit - pv_target_logit

        audio_is_target = (audio_top1_idx == decode_ids.unsqueeze(1)).float()
        visual_is_target = (visual_top1_idx == decode_ids.unsqueeze(1)).float()
        fused_is_target = (fused_top1_idx == decode_ids.unsqueeze(1)).float()
        audio_is_bg = (audio_top1_idx == bg_flag).float()
        visual_is_bg = (visual_top1_idx == bg_flag).float()
        fused_is_bg = (fused_top1_idx == bg_flag).float()
        # same order as temporal_input in rivel/localizer.py
        temporal_input = torch.stack([
            audio_target_logit, visual_target_logit, fused_target_logit, pv_target_logit,
            audio_target_prob, visual_target_prob, fused_target_prob,
            null_fused_logit, null_pv_logit, null_fused_prob, null_minus_target,
            fused_margin, same_top1,
            audio_is_target, visual_is_target + fused_is_target,
            audio_is_bg, visual_is_bg + fused_is_bg,
            decode_conf.unsqueeze(1).expand(batch_size, time_steps),
            torch.zeros(batch_size, time_steps, device=audio_features.device),  # rival confidence
            decode_conf.unsqueeze(1).expand(batch_size, time_steps),  # retrieval margin
            torch.zeros(batch_size, time_steps, device=audio_features.device),  # rival attention entropy
            null_audio_logit, null_visual_logit,
        ], dim=-1)

        decoder_out = self.temporal_decoder(temporal_input)

        state_probs = F.softmax(decoder_out["state_logits"], dim=-1)
        state_probs = torch.nan_to_num(state_probs, nan=1.0/3.0, posinf=1.0, neginf=0.0).clamp(1e-6, 1.0-1e-6)
        state_probs = state_probs / state_probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        target_state_prob = state_probs[..., 0]
        alternative_state_prob = state_probs[..., 1]
        background_state_prob = state_probs[..., 2]
        boundary_prob = torch.sigmoid(decoder_out["boundary_logit"])
        boundary_prob = torch.nan_to_num(boundary_prob, nan=0.5, posinf=1.0, neginf=0.0).clamp(1e-6, 1.0-1e-6)

        contrast_score = self.contrast_scale * decoder_out["causal_score"]
        final_logits = pv_logits.clone()
        target_onehot = F.one_hot(decode_ids, num_classes=num_classes).float().unsqueeze(1)
        bg_onehot = F.one_hot(torch.full_like(decode_ids, bg_flag), num_classes=num_classes).float().unsqueeze(1)
        final_logits = (
            final_logits
            + contrast_score.unsqueeze(-1) * (target_onehot - bg_onehot)
        )

        target_final_logit = (final_logits * target_onehot).sum(dim=-1)
        bg_final_logit = (final_logits * bg_onehot).sum(dim=-1)

        return {
            "audio_logits": audio_logits, "visual_logits": visual_logits,
            "fused_logits": fused_logits, "pv_logits": pv_logits, "final_logits": final_logits,
            "audio_top1_idx": audio_top1_idx, "visual_top1_idx": visual_top1_idx,
            "fused_top1_idx": fused_top1_idx, "pv_top1_idx": pv_logits.argmax(dim=-1),
            "final_top1_idx": final_logits.argmax(dim=-1), "same_top1": same_top1,
            "target_state_prob": target_state_prob,
            "alternative_state_prob": alternative_state_prob,
            "background_state_prob": background_state_prob,
            "boundary_prob": boundary_prob,
            "state_logits": decoder_out["state_logits"],
            "contrast_score": contrast_score,
            "retrieval_logits": retrieval_logits, "retrieval_ids": retrieved_ids,
            "decode_ids": decode_ids,
            "retrieval_conf": decode_conf,
            "pv_target_logit": pv_target_logit,
            "pv_rival_logit": null_pv_logit,
            "rival_minus_target": null_minus_target,
            "target_final_logit": target_final_logit, "bg_final_logit": bg_final_logit,
            "target_bg_margin": target_final_logit - bg_final_logit,
        }
