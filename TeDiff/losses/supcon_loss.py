import torch
import torch.nn as nn
import torch.nn.functional as F


class SupConLoss(nn.Module):
    def __init__(self, temperature=0.1, base_temperature=0.07):
        super(SupConLoss, self).__init__()
        self.temperature = temperature
        self.base_temperature = base_temperature

    def forward(self, features, labels):
        features = features.unsqueeze(1)
        batch_size = features.shape[0]
        labels = labels.contiguous().view(-1, 1)
        if labels.shape[0] != batch_size:
            raise ValueError("Labels and features must have the same batch size")

        positive_mask = torch.eq(labels, labels.T).float().to(features.device)
        contrast_count = features.shape[1]
        contrast_features = torch.cat(torch.unbind(features, dim=1), dim=0)
        contrast_features = F.normalize(contrast_features, p=2, dim=1)
        anchor_count = contrast_count

        logits = contrast_features @ contrast_features.T / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()
        positive_mask = positive_mask.repeat(anchor_count, contrast_count)
        logits_mask = torch.scatter(
            torch.ones_like(positive_mask),
            1,
            torch.arange(batch_size * anchor_count).view(-1, 1).to(features.device),
            0,
        )
        positive_mask = positive_mask * logits_mask

        exp_logits = torch.exp(logits) * logits_mask
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True) + 1e-6)
        positive_count = positive_mask.sum(dim=1)
        positive_count = torch.where(
            positive_count < 1e-6,
            torch.ones_like(positive_count),
            positive_count,
        )
        mean_log_prob = (
            (positive_mask * log_prob).sum(dim=1) / positive_count
        )
        loss = -(self.temperature / self.base_temperature) * mean_log_prob
        return loss.view(anchor_count, batch_size).mean()
