import torch.nn as nn
import torch.nn.functional as F

from layers.temporal_av_attn_layer import TemporalAttentionModule


def compute_cross_modal_similarity(modality_features, text_features):
    batch_size, time_steps, feature_dim = modality_features.shape
    if text_features.dim() == 2:
        text_features = text_features.unsqueeze(0).expand(batch_size, -1, -1)
    elif text_features.dim() == 3 and text_features.shape[0] == 1:
        text_features = text_features.expand(batch_size, -1, -1)
    elif text_features.dim() != 3:
        raise ValueError(
            "text_features must have shape [C, D] or [B, C, D], "
            f"got {tuple(text_features.shape)}"
        )

    num_classes = text_features.shape[1]
    modality_expanded = modality_features.unsqueeze(2).expand(
        batch_size,
        time_steps,
        num_classes,
        feature_dim,
    )
    text_expanded = text_features.unsqueeze(1).expand(
        batch_size,
        time_steps,
        num_classes,
        feature_dim,
    )
    return F.cosine_similarity(modality_expanded, text_expanded, dim=-1)


class BaselineTemporalFeatureAdapter(nn.Module):
    """Temporal attention of the OV-AVEL baseline."""

    def __init__(self, cfg):
        super().__init__()
        self.enabled = cfg.TA.TA_ATTN_FLAG
        if self.enabled:
            self.temporal_av_layer = TemporalAttentionModule(
                cfg.TA.SA_LAYER_NUM,
                cfg.TA.XA_LAYER_NUM,
                feat_dim=1024,
                hid_dim=cfg.TA.HIDDEN_DIM,
                d_ff=cfg.TA.FF_DIM,
                head_num=cfg.TA.HEAD_NUM,
                dropout=cfg.TA.DROPOUT,
                use_adj_in_attn=cfg.TA.USE_ADJ_IN_ATTN,
                gamma=cfg.TA.GAMMA,
                bias=cfg.TA.BIAS,
                use_mask_in_attn=cfg.TA.USE_MASK_IN_ATTN,
                win_size=cfg.TA.WIN_SIZE,
                norm_flag=cfg.TA.NORM_FLAG,
            )

    def forward(self, audio_features, visual_features):
        if not self.enabled:
            return audio_features, visual_features
        return self.temporal_av_layer(audio_features, visual_features)
