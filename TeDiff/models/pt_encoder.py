import torch.nn as nn


class Pt_encoder(nn.Module):
    def __init__(self, pc_dim, depth_dim, feat_dim=256):
        super(Pt_encoder, self).__init__()

        self.proj_a = nn.Linear(pc_dim, feat_dim, bias=False)
        self.ln_a = nn.LayerNorm(feat_dim)
        self._advance_adapter_rng(feat_dim)
        self.proj_b = nn.Linear(depth_dim, feat_dim, bias=False)
        self.ln_b = nn.LayerNorm(feat_dim)
        self._advance_adapter_rng(feat_dim)

    @staticmethod
    def _advance_adapter_rng(feat_dim):
        bottleneck = feat_dim // 4
        nn.Sequential(
            nn.Linear(feat_dim, bottleneck),
            nn.SiLU(),
            nn.Linear(bottleneck, feat_dim),
        )

    @staticmethod
    def _pool_views(x):
        return x.mean(dim=1) if x.dim() == 3 else x

    def forward(self, features):
        pc_feat, depth_feat = features
        pc_feat = self._pool_views(pc_feat)
        depth_feat = self._pool_views(depth_feat)

        pc_feat = self.ln_a(self.proj_a(pc_feat))
        depth_feat = self.ln_b(self.proj_b(depth_feat))
        return pc_feat, depth_feat
