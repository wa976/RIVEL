import torch
import torch.nn as nn
import torch.nn.functional as F

from rival_selection import MLP


class AttentionWeightedRetriever(nn.Module):
    """Video-level class scores from attention over time (Stage 3)."""

    def __init__(self, hidden_dim=128, dropout=0.1):
        super().__init__()
        self.time_scorer = nn.Sequential(
            nn.Linear(5, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.class_scorer = MLP(
            in_dim=12,
            hidden_dim=hidden_dim,
            out_dim=1,
            dropout=dropout,
        )
        self.prior_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, audio_logits, visual_logits, fused_logits, pv_logits):
        batch_size, time_steps, num_classes = pv_logits.shape

        time_features = torch.stack(
            [
                audio_logits,
                visual_logits,
                fused_logits,
                pv_logits,
                torch.abs(audio_logits - visual_logits),
            ],
            dim=-1,
        )
        attention_scores = self.time_scorer(
            time_features.reshape(-1, time_features.shape[-1])
        ).reshape(batch_size, time_steps, num_classes)
        attention = F.softmax(attention_scores, dim=1)

        attended = [
            (attention * logits).sum(dim=1)
            for logits in (audio_logits, visual_logits, fused_logits, pv_logits)
        ]
        means = [
            logits.mean(dim=1)
            for logits in (audio_logits, visual_logits, fused_logits, pv_logits)
        ]
        maxima = [
            logits.max(dim=1).values
            for logits in (audio_logits, visual_logits, fused_logits, pv_logits)
        ]
        class_features = torch.stack(attended + means + maxima, dim=-1)
        residual = self.class_scorer(
            class_features.reshape(-1, class_features.shape[-1])
        ).reshape(batch_size, num_classes)

        return self.prior_scale * attended[-1] + residual
