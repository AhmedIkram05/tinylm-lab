"""Loss and metric definitions"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch.nn import functional as F


class EvalResult(NamedTuple):
    """One fixed-set evaluation: scalar loss/acc + per-position and per-example diagnostics."""

    loss: float
    acc: float
    per_pos_loss: list[float]
    per_pos_acc: list[float]
    span_ce: list[float]
    reproduced: list[int]


def causal_lm_loss(
    logits: torch.Tensor, targets: torch.Tensor, answer_only: bool = False
) -> torch.Tensor:
    """Next-token CE over positions 1..T-1. answer_only: final prediction only.

    Full loss also asks for b from [a, PLUS] on modadd, which is impossible and
    dilutes the answer signal.
    """
    if answer_only:
        return F.cross_entropy(logits[:, -2], targets[:, -1])

    return F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.shape[-1]), targets[:, 1:].reshape(-1)
    )


def compute_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    period: int,
    answer_only: bool = False,
) -> tuple[float, float]:
    """Mean CE; accuracy over copyable positions period..T-1. answer_only changes loss only."""
    loss = causal_lm_loss(logits, targets, answer_only).item()

    preds = logits[:, :-1].argmax(dim=-1)  # (B, T-1): predictions for positions 1..T-1
    # preds index j-1 predicts target j (same convention as per_position_metrics), so
    # the accuracy window starts one earlier on preds than on targets
    acc = (preds[:, period - 1 :] == targets[:, period:]).float().mean().item()

    return loss, acc


def per_position_metrics(
    logits: torch.Tensor, targets: torch.Tensor
) -> tuple[list[float], list[float]]:
    """CE and argmax accuracy per predicted position; length T-1.

    Index j-1 is target j. targets[:, 0] is never predicted. All positions
    reported: pre-copy positions at chance are the diagnostic.
    """
    logits = logits[:, :-1]  # (B, T-1, V): distribution for targets[:, 1:]
    tgt = targets[:, 1:]  # (B, T-1)

    losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="none"
    ).reshape(tgt.shape)

    per_pos_loss = losses.mean(dim=0).tolist()
    per_pos_acc = (logits.argmax(dim=-1) == tgt).float().mean(dim=0).tolist()

    return per_pos_loss, per_pos_acc


def per_example_span_metrics(
    logits: torch.Tensor, targets: torch.Tensor, period: int
) -> tuple[list[float], list[int]]:
    """Per-example span CE (mean over span) and exact-reproduction flag.

    Span is target period..T-1. Span CE is not comparable to the metrics loss.
    Reproduction needs argmax match at every span position.
    """
    seq_len = logits.shape[1]
    if not 1 <= period < seq_len:
        raise ValueError(f"period must be in [1, {seq_len - 1}], got {period}")

    span_logits = logits[:, period - 1 : -1]  # (B, T-period, V)
    span_targets = targets[:, period:]  # (B, T-period)

    losses = F.cross_entropy(
        span_logits.reshape(-1, span_logits.shape[-1]),
        span_targets.reshape(-1),
        reduction="none",
    ).reshape(span_targets.shape)

    span_ce = losses.mean(dim=1).tolist()
    reproduced = (span_logits.argmax(dim=-1) == span_targets).all(dim=1).int().tolist()

    return span_ce, reproduced
