import torch.nn as nn
import torch.nn.functional as F


class Img_encoder(nn.Module):
    def __init__(self, input_dim, feat_dim=256):
        super(Img_encoder, self).__init__()

        self.proj = nn.Linear(input_dim, feat_dim, bias=False)
        self.ln = nn.LayerNorm(feat_dim)

        # Preserve the initialization sequence used by the reported runs.
        bottleneck = feat_dim // 4
        nn.Sequential(
            nn.Linear(feat_dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, feat_dim),
        )

        self.view_scorer = nn.Sequential(
            nn.Linear(input_dim, input_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(input_dim // 4, 1),
        )

    def forward(self, features):
        if features.dim() == 3:
            scores = self.view_scorer(features)
            weights = F.softmax(scores, dim=1)
            features = (features * weights).sum(dim=1)
        return self.ln(self.proj(features))
