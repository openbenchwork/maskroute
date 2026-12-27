"""Concrete label-reduction failure reproductions using real HF SegFormer + PyTorch CE."""

from __future__ import annotations

from typing import Any

from .adapters import hf_processor_class_name
from .datasets import (
    diagnostic_mask,
    encode_png,
    make_ade20k_style_declaration,
    make_cityscapes_train_ids_declaration,
)
from .declarations import canonical_lut_dict
from .scenarios import _config
from .trace import observed_loss_affected_classes, trace_pipeline

REQUIRED_CASES = (
    "segformer_inappropriate_reduction",
    "double_reduction_preconverted",
    "inconsistent_loss_ignore_index",
)


def _case_summary(
    name: str,
    declaration,
    raw_mask,
    png_mode: str,
    config: dict[str, Any],
    *,
    note: str,
) -> dict[str, Any]:
    image = encode_png(raw_mask, png_mode)
    result = trace_pipeline(image, declaration, config)
    predicted = sorted(result.loss_affected_classes)
    observed, observed_detail = observed_loss_affected_classes(declaration, result)
    observations = observed_detail["observations"]
    class_zero = next(c for c in declaration.classes if c.target_id == 0)
    zero_entry = next(e for e in result.mapping if e["role"] == "class" and e["raw_value"] == class_zero.raw_value)
    zero_observed = next(o for o in observations if o["class_name"] == class_zero.name)
    class_zero_deleted = bool(
        class_zero.name in predicted
        and class_zero.name in observed
        and zero_entry["loss_supervised_channels"] == []
        and zero_observed["observed_supervised"] is False
    )
    codes: dict[str, int] = {}
    for finding in result.findings:
        codes[finding["code"]] = codes.get(finding["code"], 0) + 1
    return {
        "case": name,
        "note": note,
        "declaration_name": declaration.name,
        "png_mode": png_mode,
        "preprocess_adapter": config["preprocess"]["adapter"],
        "hf_processor_class": hf_processor_class_name()
        if config["preprocess"]["adapter"] == "hf_segformer"
        else None,
        "loss_function": "torch.nn.CrossEntropyLoss(reduction='none')",
        "config": config,
        "processed_values": result.processed_values,
        "processed_in_range": result.processed_in_range,
        "loss_error": result.loss_error,
        "findings_count": len(result.findings),
        "finding_codes": dict(sorted(codes.items())),
        "predicted_affected_classes": predicted,
        "observed_affected_classes": observed,
        "predicted_equals_observed": bool(predicted == observed),
        "class_zero_name": class_zero.name,
        "class_zero_raw_value": int(class_zero.raw_value),
        "class_zero_processed_values": zero_entry["processed_values"],
        "class_zero_loss_supervised_channels": zero_entry["loss_supervised_channels"],
        "class_zero_observed_supervised": bool(zero_observed["observed_supervised"]),
        "class_zero_observed_channel": zero_observed["observed_channel"],
        "class_zero_deleted": class_zero_deleted,
        "observations": observations,
        "sample_findings": result.findings[:12],
    }


def run_case(name: str) -> dict[str, Any]:
    if name == "segformer_inappropriate_reduction":
        declaration = make_cityscapes_train_ids_declaration()
        raw_mask = diagnostic_mask(declaration, 64)
        config = _config("hf_segformer", do_reduce_labels=True, num_classes=declaration.num_classes)
        return _case_summary(
            name,
            declaration,
            raw_mask,
            "P",
            config,
            note=(
                "Cityscapes trainIds already use 0..18 with class 0=road valid; real "
                "SegformerImageProcessor(do_reduce_labels=True) maps raw 0 to 255 (ignore) and shifts every class."
            ),
        )
    if name == "double_reduction_preconverted":
        declaration = make_ade20k_style_declaration()
        raw_mask = diagnostic_mask(declaration, 128)
        first_lut = canonical_lut_dict(declaration)
        config = _config(
            "hf_segformer",
            lut=first_lut,
            do_reduce_labels=True,
            num_classes=declaration.num_classes,
        )
        return _case_summary(
            name,
            declaration,
            raw_mask,
            "L",
            config,
            note=(
                "ADE20K-style raw labels 1..150 are pre-converted to trainIds 0..149 (raw 0 ignored->255), "
                "then real SegformerImageProcessor(do_reduce_labels=True) reduces them a second time."
            ),
        )
    if name == "inconsistent_loss_ignore_index":
        declaration = make_cityscapes_train_ids_declaration()
        raw_mask = diagnostic_mask(declaration, 64)
        # Replace the declared-ignored raw 255 region by class 0 so the wrong
        # ignore_index=0 collides with valid class 0 and CrossEntropyLoss runs
        # silently instead of erroring on an out-of-range 255 target.
        raw_mask = raw_mask.copy()
        raw_mask[raw_mask == 255] = 0
        config = _config(
            "hf_segformer",
            use_declared_lut=True,
            num_classes=declaration.num_classes,
            loss_ignore_index=0,
        )
        return _case_summary(
            name,
            declaration,
            raw_mask,
            "L",
            config,
            note=(
                "Labels are correctly processed to trainIds 0..18 but CrossEntropyLoss(ignore_index=0) "
                "collides with class 0 (road), silently deleting class 0 from supervision. "
                "The raw-255 region is replaced by class 0 so CE runs without an out-of-range target error."
            ),
        )
    raise ValueError(f"unknown label-reduction case {name!r}")


def run_all_cases() -> dict[str, Any]:
    cases = {name: run_case(name) for name in REQUIRED_CASES}
    return {
        "real_hf_processor": True,
        "real_torch_cross_entropy": True,
        "hf_processor_class": hf_processor_class_name(),
        "hf_processor_constructed_locally": True,
        "downloads_required": False,
        "cases": cases,
        "all_predicted_equal_observed": all(c["predicted_equals_observed"] for c in cases.values()),
        "all_class_zero_deleted": all(c["class_zero_deleted"] for c in cases.values()),
    }


__all__ = ["REQUIRED_CASES", "run_all_cases", "run_case"]
