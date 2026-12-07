import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalLoss(nn.Module):
    def __init__(self, temp=0.1):
        super(CrossModalLoss, self).__init__()
        self.temp = temp

    def forward(self, features):
        features = F.normalize(features, p=2, dim=1)
        batch_size = features.shape[0] // 2
        similarities = (features @ features.T / self.temp).exp()
        similarities = similarities - similarities.diag().diag()

        modal_sum = similarities[:, :batch_size] + similarities[:, batch_size:]
        positives_a = modal_sum[:batch_size].diag()
        positives_b = modal_sum[batch_size:].diag()
        positives = torch.cat([positives_a, positives_b])

        loss_a = -(positives / similarities.sum(dim=1)).log().mean()

        sample_sum = similarities[:batch_size] + similarities[batch_size:]
        positives_a = sample_sum[:, :batch_size].diag()
        positives_b = sample_sum[:, batch_size:].diag()
        positives = torch.cat([positives_a, positives_b])
        loss_b = -(positives / similarities.sum(dim=1)).log().mean()
        return loss_a + loss_b
