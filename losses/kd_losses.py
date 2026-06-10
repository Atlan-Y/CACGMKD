"""KD loss functions with category-aware and channel-aware weighting."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedDistillKL(nn.Module):
    """KL divergence with per-sample per-teacher weights.

    For each sample j with ground-truth class c:
        L_KD^j = sum_i w_i^c * KL(p_s^j || p_t^{(i),j})

    where w_i^c is the category-aware weight for teacher i on class c
    (e.g., category Shapley value).

    Args:
        T: temperature for softening (default 4.0).
    """

    def __init__(self, T: float = 4.0):
        super().__init__()
        self.T = T

    def forward(
        self,
        logit_s: torch.Tensor,
        logit_t_list: list[torch.Tensor],
        teacher_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute weighted KL divergence.

        Args:
            logit_s: student logits, shape (B, C).
            logit_t_list: list of teacher logits, each (B, C).
            teacher_weights: per-sample teacher weights, shape (B, n_teachers).

        Returns:
            scalar loss (mean over batch).
        """
        B = logit_s.size(0)
        p_s = F.log_softmax(logit_s / self.T, dim=1)  # (B, C)

        losses = []
        for logit_t in logit_t_list:
            p_t = F.softmax(logit_t / self.T, dim=1)  # (B, C)
            # Per-sample KL: sum over classes
            kl_per_sample = F.kl_div(p_s, p_t, reduction='none').sum(dim=1)  # (B,)
            kl_per_sample = kl_per_sample * (self.T ** 2)
            losses.append(kl_per_sample)

        # Stack: (n_teachers, B)
        losses = torch.stack(losses, dim=0)  # (T, B)
        # Weighted sum: (T, B) * (T, B) -> sum over teachers -> (B,)
        weighted = (teacher_weights.t() * losses).sum(dim=0)  # (B,)
        return weighted.mean()


class WeightedHintLoss(nn.Module):
    """Per-channel weighted MSE feature matching loss.

    lambda_{i,k}^{c,(l)} = w_i^c * beta_{i,k}^{(l)}

    The loss for one (teacher, layer) pair is:
        sum_k lambda_{i,k} * mean_{h,w} (f_s[k] - f_t[k])^2
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        feat_s: torch.Tensor,
        feat_t: torch.Tensor,
        channel_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Compute weighted MSE for one teacher-layer pair.

        Args:
            feat_s: student projected feature, shape (B, C, H, W).
            feat_t: teacher feature (detached), shape (B, C, H, W).
            channel_weights: per-sample per-channel weights, shape (B, C).

        Returns:
            scalar loss (mean over batch and channels).
        """
        diff_sq = (feat_s - feat_t) ** 2  # (B, C, H, W)
        # Spatial mean per channel
        spatial_mean = diff_sq.mean(dim=[2, 3])  # (B, C)
        weighted = channel_weights * spatial_mean  # (B, C)
        return weighted.mean()


def compute_entropy_weights(logit_t_list: list[torch.Tensor]) -> torch.Tensor:
    """Compute DE-MKD entropy-based teacher weights.

    w_i = (1 - H_i / sum_j H_j) / (n-1)  normalized so sum_i w_i = 1
    where H_i is the prediction entropy of teacher i.

    Lower entropy → higher confidence → higher weight.

    Args:
        logit_t_list: list of teacher logits, each (B, C).

    Returns:
        weights of shape (B, n_teachers), sum to 1 per sample.
    """
    n = len(logit_t_list)
    entropies = []
    for logit_t in logit_t_list:
        p = F.softmax(logit_t, dim=1)
        # Entropy: -sum p * log(p)
        log_p = F.log_softmax(logit_t, dim=1)
        H = -(p * log_p).sum(dim=1)  # (B,)
        entropies.append(H)

    H_stack = torch.stack(entropies, dim=1)  # (B, n)
    H_sum = H_stack.sum(dim=1, keepdim=True)  # (B, 1)
    # Avoid division by zero
    H_sum = H_sum.clamp(min=1e-8)
    weights = (1.0 - H_stack / H_sum) / (n - 1)  # (B, n)
    # Normalize to sum 1
    weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-8)
    return weights
