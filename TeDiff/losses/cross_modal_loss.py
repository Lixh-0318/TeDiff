import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalLoss(nn.Module):
    """Bidirectional cross-modal contrastive loss (Eq. (3) of the paper).

    ``features`` is the concatenation of the two modalities along ``dim=0``:
    the first half is modality A, the second half modality B, and sample ``i``
    of A is matched with sample ``i`` of B.

    Parameters
    ----------
    temp : float
        Temperature ``tau`` of Eq. (3).
    denominator : {"batch", "modal"}
        ``"batch"`` (default, the released behaviour) normalises the softmax
        over all ``2B - 1`` other samples of the batch, i.e. samples of the
        *same* modality act as negatives too.  ``"modal"`` normalises only over
        the ``B`` samples of the other modality, which is what Eq. (3) writes
        down.  The two are not related by a constant factor.
    two_directions : bool
        ``True`` (default, the released behaviour) returns ``2 * loss``.

    Notes
    -----
    The released implementation built two "directions" explicitly::

        modal_sum  = similarities[:, :B] + similarities[:, B:]      # columns
        ...
        sample_sum = similarities[:B]     + similarities[B:]        # rows
        ...
        return loss_a + loss_b

    ``similarities`` is symmetric and both terms use the same row/column sum,
    so ``loss_b`` is *identically* ``loss_a`` (checked: max |loss_a - loss_b|
    is exactly 0.0).  The duplicated term is removed here and the factor two
    is applied explicitly, which is bit-identical to the original return value
    (multiplication by two is exact in IEEE 754).  ``modal_sum`` was also
    computed and discarded on lines 18-20 of the original file.
    """

    def __init__(self, temp=0.1, denominator="batch", two_directions=True):
        super(CrossModalLoss, self).__init__()
        if denominator not in ("batch", "modal"):
            raise ValueError("denominator must be 'batch' or 'modal'")
        self.temp = temp
        self.denominator = denominator
        self.two_directions = two_directions

    def forward(self, features):
        features = F.normalize(features, p=2, dim=1)
        batch_size = features.shape[0] // 2
        similarities = (features @ features.T / self.temp).exp()
        similarities = similarities - similarities.diag().diag()

        # positive pair of every anchor: the same index in the other modality
        modal_part = similarities[:batch_size, batch_size:]
        positives = torch.cat([modal_part.diag(), modal_part.t().diag()])

        if self.denominator == "modal":
            denominator = torch.cat([modal_part.sum(dim=1),
                                     modal_part.sum(dim=0)])
        else:
            denominator = similarities.sum(dim=1)

        loss = -(positives / denominator).log().mean()
        return 2.0 * loss if self.two_directions else loss
