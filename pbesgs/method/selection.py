"""M2: late exact-cardinality forward and matching source-order export.

The native masked-rasterizer/Gumbel derivative is a biased straight-through
proxy, not the derivative of discrete TopK. Unselected nodes retain gradients.
"""

import numpy as np
import torch


def select_ids(logits, k):
    logits = np.asarray(logits)
    if (
        not isinstance(k, (int, np.integer))
        or logits.ndim != 2
        or logits.shape[1] != 2
        or not 1 <= k <= len(logits)
        or not np.isfinite(logits).all()
    ):
        raise ValueError("Invalid finite logits or budget")
    margin = logits[:, 0].astype(np.float64) - logits[:, 1].astype(np.float64)
    ranked = np.lexsort((np.arange(len(margin)), -margin))[:k]
    return np.sort(ranked)


class _ForwardOnly(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hard, surrogate):
        return hard

    @staticmethod
    def backward(ctx, gradient):
        return None, gradient


def hard_mask(logits, k):
    """Exact binary TopK, including deterministic threshold-tie completion."""
    if (
        logits.ndim != 2
        or logits.shape[1] != 2
        or not isinstance(k, int)
        or not 1 <= k <= len(logits)
    ):
        raise ValueError("Invalid logits/budget")
    with torch.no_grad():
        # Match the persisted CPU exporter even for close FP32 input logits.
        margin = logits[:, 0].to(torch.float64) - logits[:, 1].to(torch.float64)
        if not torch.isfinite(margin).all():
            raise ValueError("Nonfinite logits")
        threshold = torch.topk(margin, k, sorted=False).values.min()
        above = margin > threshold
        ties = margin == threshold
        remaining = k - above.sum()
        first_ties = ties & (torch.cumsum(ties.to(torch.int32), dim=0) <= remaining)
        return (above | first_ties).to(logits.dtype).reshape(-1, 1)


def make_mask(logits, k, native_gate):
    if native_gate.shape != (len(logits), 1):
        raise ValueError("Native gate shape differs")
    return _ForwardOnly.apply(hard_mask(logits, k), native_gate)


def active(settings, iteration, smoke=False):
    if not settings:
        return False
    return (
        (2 if smoke else settings["start_iteration"])
        <= iteration
        <= (2 if smoke else settings["last_iteration"])
    )
