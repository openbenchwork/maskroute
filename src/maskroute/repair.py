"""Propose canonical mapping configurations from declarations and verify repairs."""

from __future__ import annotations

from typing import Any

import numpy as np

from .declarations import Declaration, validate_declaration
from .trace import TraceResult, export_config, normalize_config, trace_pipeline


def propose_repair(declaration: Declaration, config: dict[str, Any]) -> dict[str, Any]:
    """Return a canonical pipeline config derived solely from the declaration.

    Preserves the adapter and geometric resize from the original config, and
    replaces label semantics (LUT, loss ignore index/channels, eval mapping)
    with the declared mapping.  Raises DeclarationError if the declaration is
    missing or ambiguous.
    """
    decl = validate_declaration(declaration)
    norm = normalize_config(config)
    pre = norm["preprocess"]
    canonical = {
        "preprocess": {
            "adapter": pre["adapter"],
            "lut": None,
            "use_declared_lut": True,
            "do_reduce_labels": False,
            "resize": None if pre["resize"] is None else [int(pre["resize"][0]), int(pre["resize"][1])],
        },
        "loss": {
            "num_classes": int(decl.num_classes),
            "ignore_index": int(decl.ignore_index),
            "reduction": "none",
        },
        "eval": {
            "num_classes": int(decl.num_classes),
            "ignore_index": int(decl.ignore_index),
            "label_map": None,
        },
    }
    return export_config(canonical)


def _pixel_supervision_masks(
    trace: TraceResult, declaration: Declaration, valid_mask: np.ndarray
) -> dict[str, Any]:
    processed = trace.arrays["processed"]
    raw_at_output = trace.arrays["raw_at_output"]
    if processed.shape != valid_mask.shape:
        raise RuntimeError("repair verification shape mismatch")
    class_raw_to_target = declaration.raw_to_target
    target_pixel = np.full(processed.shape, -1, dtype=np.int64)
    class_raw_mask = np.zeros(processed.shape, dtype=bool)
    for raw, target in class_raw_to_target.items():
        region = raw_at_output == raw
        target_pixel[region] = target
        class_raw_mask |= region
    valid = valid_mask & class_raw_mask
    probe = trace.loss_probe_by_value
    supervised_at_target = np.zeros(processed.shape, dtype=bool)
    ignored_mask = np.zeros(processed.shape, dtype=bool)
    loss_error_mask = np.zeros(processed.shape, dtype=bool)
    for value, result in probe.items():
        at_value = processed == value
        if result["loss_error"]:
            loss_error_mask |= at_value
        elif result["reason"] == "ignore_sentinel":
            ignored_mask |= at_value
        elif result["supervised"] and result["channel"] is not None:
            supervised_at_target |= at_value & (target_pixel == int(result["channel"]))
    correct = valid & supervised_at_target & (processed == target_pixel)
    return {
        "valid": valid,
        "correct": correct,
        "ignored": valid & ignored_mask,
        "loss_error": valid & loss_error_mask,
        "supervised_any": valid & ~ignored_mask & ~loss_error_mask,
    }


def verify_repair(
    image: Any,
    declaration: Declaration,
    original_config: dict[str, Any],
    proposed_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    decl = validate_declaration(declaration)
    if proposed_config is None:
        proposed_config = propose_repair(decl, original_config)
    original = trace_pipeline(image, decl, original_config)
    proposed = trace_pipeline(image, decl, proposed_config)

    raw_at_output = proposed.arrays["raw_at_output"]
    valid_mask = np.zeros(raw_at_output.shape, dtype=bool)
    for cls in decl.classes:
        valid_mask |= raw_at_output == cls.raw_value
    valid_pixels_total = int(valid_mask.sum())

    before = _pixel_supervision_masks(original, decl, valid_mask)
    after = _pixel_supervision_masks(proposed, decl, valid_mask)
    supervised_before = int(before["correct"].sum())
    supervised_after = int(after["correct"].sum())
    ignored_after = int(after["ignored"].sum())
    newly_ignored = int((after["ignored"] & ~before["ignored"]).sum())
    newly_unsupervised_or_ignored = int((~before["ignored"] & ~after["correct"] & valid_mask).sum())
    # independent verification of the clean rerun
    verified = bool(
        len(proposed.findings) == 0
        and supervised_after == valid_pixels_total
        and ignored_after == 0
        and newly_ignored == 0
        and newly_unsupervised_or_ignored == 0
    )
    recommended = True
    return {
        "declaration_name": decl.name,
        "unambiguous_declaration": True,
        "recommended": recommended,
        "proposed_config": export_config(proposed_config),
        "baseline_findings": original.findings,
        "baseline_loss_affected_classes": original.loss_affected_classes,
        "baseline_affected_classes": original.affected_classes,
        "rerun_findings": proposed.findings,
        "valid_pixels_total": valid_pixels_total,
        "valid_pixels_supervised_before": supervised_before,
        "valid_pixels_supervised_after": supervised_after,
        "valid_pixels_ignored_after": ignored_after,
        "newly_ignored_valid_pixels": newly_ignored,
        "newly_unsupervised_or_ignored_valid_pixels": newly_unsupervised_or_ignored,
        "verified": verified,
        "incorrect_recommended_repair": bool(recommended and not verified),
    }
