"""PyTorch CrossEntropyLoss supervision probes and gradient observation.

All loss participation and supervised-channel evidence in MaskRoute comes from
differentiating the real ``torch.nn.CrossEntropyLoss(reduction="none")`` with
respect to synthetic logits.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

_TORCH_CONFIGURED = False


def _configure_torch() -> None:
    global _TORCH_CONFIGURED
    if not _TORCH_CONFIGURED:
        torch.set_num_threads(1)
        _TORCH_CONFIGURED = True


def gradient_probe(values: list[int], num_classes: int, ignore_index: int) -> dict[int, dict[str, Any]]:
    """Probe loss participation for each distinct processed label value.

    Uses one column per distinct value in a tiny synthetic logits tensor and
    differentiates ``nn.CrossEntropyLoss(reduction="none")``.  Out-of-range
    labels are reported as ``loss_error`` because PyTorch CE raises for them.
    """
    _configure_torch()
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
        raise ValueError(f"num_classes must be a positive integer, got {num_classes!r}")
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise ValueError(f"ignore_index must be an integer, got {ignore_index!r}")
    unique_values = sorted(set(int(v) for v in values))
    runnable = [v for v in unique_values if v == ignore_index or 0 <= v < num_classes]
    out_of_range = [v for v in unique_values if not (v == ignore_index or 0 <= v < num_classes)]
    results: dict[int, dict[str, Any]] = {}
    if runnable:
        logits = torch.zeros((1, num_classes, len(runnable)), dtype=torch.float32, requires_grad=True)
        labels = torch.tensor([[v for v in runnable]], dtype=torch.long)
        criterion = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction="none")
        losses = criterion(logits, labels)
        if tuple(losses.shape) != (1, len(runnable)):  # pragma: no cover - defensive
            raise RuntimeError(f"unexpected CE reduction='none' shape {tuple(losses.shape)}")
        losses.sum().backward()
        if logits.grad is None:  # pragma: no cover - defensive
            raise RuntimeError("CrossEntropyLoss backward produced no gradient")
        grad = logits.grad[0].detach().numpy().astype(np.float64)
        loss_values = losses[0].detach().numpy().astype(np.float64)
        for column, value in enumerate(runnable):
            column_grad = grad[:, column]
            loss_value = float(loss_values[column])
            nonzero = bool(np.any(column_grad != 0))
            if value == ignore_index:
                ignored_ok = (not nonzero) and loss_value == 0.0
                results[value] = {
                    "value": value,
                    "supervised": False,
                    "channel": None,
                    "negative_channel": None,
                    "reason": "ignore_sentinel",
                    "loss_error": False,
                    "nonzero_grad": nonzero,
                    "pattern": "ignored_all_zero" if ignored_ok else "unexpected_ignore_gradient",
                    "reduction": "none",
                }
                continue
            negative = np.flatnonzero(column_grad < 0)
            others_positive = bool(np.all(np.delete(column_grad, negative[0]) > 0)) if len(negative) == 1 else False
            observed_channel = int(negative[0]) if len(negative) == 1 else None
            supervised = nonzero and len(negative) == 1 and others_positive and observed_channel == value
            results[value] = {
                "value": value,
                "supervised": bool(supervised),
                "channel": observed_channel,
                "negative_channel": observed_channel,
                "reason": "supervised" if supervised else "unexpected_gradient_pattern",
                "loss_error": False,
                "nonzero_grad": nonzero,
                "pattern": (
                    f"negative_channel:{observed_channel};positive_other_channels:{num_classes - 1}"
                    if supervised
                    else "unexpected_gradient_pattern"
                ),
                "reduction": "none",
            }
    for value in out_of_range:
        results[value] = {
            "value": value,
            "supervised": False,
            "channel": None,
            "negative_channel": None,
            "reason": "out_of_range",
            "loss_error": True,
            "nonzero_grad": None,
            "pattern": "out_of_range_loss_error",
            "reduction": "none",
        }
    return dict(sorted(results.items()))


def full_gradient_oracle(
    processed: np.ndarray, num_classes: int, ignore_index: int
) -> dict[str, Any]:
    """Run full-mask CrossEntropyLoss(reduction='none') and return logit gradients."""
    _configure_torch()
    labels_np = np.asarray(processed, dtype=np.int64)
    if labels_np.ndim != 2:
        raise ValueError(f"processed labels must be 2-D, got shape {labels_np.shape}")
    height, width = labels_np.shape
    logits = torch.zeros((1, num_classes, height, width), dtype=torch.float32, requires_grad=True)
    labels = torch.from_numpy(np.ascontiguousarray(labels_np)).unsqueeze(0).long()
    criterion = nn.CrossEntropyLoss(ignore_index=ignore_index, reduction="none")
    per_pixel = criterion(logits, labels)
    if tuple(per_pixel.shape) != (1, height, width):
        raise RuntimeError(f"unexpected CE reduction='none' shape {tuple(per_pixel.shape)}")
    per_pixel.sum().backward()
    if logits.grad is None:  # pragma: no cover - defensive
        raise RuntimeError("full-mask CrossEntropyLoss backward produced no gradient")
    grad = logits.grad[0].detach().numpy().astype(np.float64)
    loss = per_pixel[0].detach().numpy().astype(np.float64)
    return {
        "grad": grad,
        "loss": loss,
        "reduction": "none",
        "num_classes": num_classes,
        "ignore_index": ignore_index,
    }


def observe_region(
    grad: np.ndarray,
    loss: np.ndarray,
    region_mask: np.ndarray,
    num_classes: int,
) -> dict[str, Any]:
    """Summarise the observed gradient pattern over a diagnostic region."""
    mask = np.asarray(region_mask, dtype=bool)
    pixels = int(mask.sum())
    if pixels == 0:
        raise ValueError("diagnostic region has no pixels")
    region_grad = grad[:, mask]  # (C, N)
    region_loss = loss[mask]  # (N,)
    nonzero_matrix = region_grad != 0
    nonzero_any = nonzero_matrix.any(axis=0)
    nonzero_all_channels = nonzero_matrix.all(axis=0)
    negative_counts = (region_grad < 0).sum(axis=0)
    positive_counts = (region_grad > 0).sum(axis=0)
    single_negative = negative_counts == 1
    negative_channels = np.full(pixels, -1, dtype=np.int64)
    if np.any(single_negative):
        negative_channels[single_negative] = region_grad[:, single_negative].argmin(axis=0)
    pattern_ok = (
        nonzero_all_channels
        & single_negative
        & (positive_counts == num_classes - 1)
        & (region_loss > 0)
    )
    if pattern_ok.all() and len(set(negative_channels.tolist())) == 1:
        channel = int(negative_channels[0])
        return {
            "observed_supervised": True,
            "observed_channel": channel,
            "observed_nonzero_grad": True,
            "observed_all_channels_nonzero": True,
            "observed_zero_grad": False,
            "observed_negative_channels": [channel],
            "observed_pattern": f"negative_channel:{channel};all_channels_nonzero",
            "pixels": pixels,
        }
    zero_grad = (~nonzero_any).all() and (region_loss == 0).all()
    if zero_grad:
        return {
            "observed_supervised": False,
            "observed_channel": None,
            "observed_nonzero_grad": False,
            "observed_all_channels_nonzero": False,
            "observed_zero_grad": True,
            "observed_negative_channels": [],
            "observed_pattern": "ignored_all_zero",
            "pixels": pixels,
        }
    unique_channels = sorted({int(c) for c in negative_channels.tolist() if c >= 0})
    return {
        "observed_supervised": None,
        "observed_channel": unique_channels[0] if len(unique_channels) == 1 else None,
        "observed_nonzero_grad": bool(nonzero_any.all()),
        "observed_all_channels_nonzero": bool(nonzero_all_channels.all()),
        "observed_zero_grad": False,
        "observed_negative_channels": unique_channels,
        "observed_pattern": "mixed_or_unexpected",
        "pixels": pixels,
    }
