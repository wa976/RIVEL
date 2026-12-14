import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_fused_logits(audio_logits, visual_logits):
    """Eq. 3: geometric mean of the two similarities, min-max normalized per segment."""
    fused_logits = torch.sqrt(F.relu(audio_logits * visual_logits))
    minimum = fused_logits.min(dim=-1, keepdim=True).values
    maximum = fused_logits.max(dim=-1, keepdim=True).values
    return (fused_logits - minimum) / (maximum - minimum + 1e-8)


def extract_top1_features(logits):
    probabilities = F.softmax(logits, dim=-1)
    topk = probabilities.topk(k=min(2, probabilities.shape[-1]), dim=-1)
    top1_confidence = topk.values[..., 0]
    top1_index = topk.indices[..., 0]
    if probabilities.shape[-1] > 1:
        margin = topk.values[..., 0] - topk.values[..., 1]
    else:
        margin = top1_confidence
    entropy = -(
        probabilities * torch.log(probabilities.clamp_min(1e-8))
    ).sum(dim=-1)
    return probabilities, top1_index, top1_confidence, margin, entropy


class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim=1, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, inputs):
        return self.net(inputs)
