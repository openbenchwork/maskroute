from __future__ import annotations

import numpy as np
import pytest

from maskroute.adapters import ConfigError
from maskroute.datasets import (
    diagnostic_mask,
    encode_png,
    make_binary_declaration,
    make_cityscapes_raw_declaration,
    make_cityscapes_train_ids_declaration,
    make_custom8_declaration,
)
from maskroute.declarations import DeclarationError, UndeclaredValueError
from maskroute.scenarios import _config, clean_case_specs
from maskroute.trace import (
    export_config,
    normalize_config,
    observed_loss_affected_classes,
    trace_pipeline,
)


@pytest.mark.live
def test_all_clean_control_specs_have_zero_findings():
    specs = clean_case_specs()
    assert len(specs) == 80
    failures = []
    for spec in specs:
        raw = diagnostic_mask(spec.declaration, spec.mask_size)
        result = trace_pipeline(encode_png(raw, spec.png_mode), spec.declaration, spec.config)
        if result.findings:
            failures.append((spec.case_id, [f["code"] for f in result.findings][:3]))
    assert failures == []


@pytest.mark.live
def test_inappropriate_segformer_reduction_predicted_matches_observed_affected_classes():
    decl = make_cityscapes_train_ids_declaration()
    raw = diagnostic_mask(decl, 64)
    result = trace_pipeline(
        encode_png(raw, "P"),
        decl,
        _config("hf_segformer", do_reduce_labels=True, num_classes=19),
    )
    predicted = result.loss_affected_classes
    observed, detail = observed_loss_affected_classes(decl, result)
    assert predicted == observed == sorted(c.name for c in decl.classes)
    road = next(e for e in result.mapping if e["role"] == "class" and e["class_name"] == "road")
    assert road["processed_values"] == [255]
    assert road["loss_supervised_channels"] == []
    assert road["loss_ignored_values"] == [255]
    codes = {f["code"] for f in result.findings}
    assert {"class_deleted_from_loss", "class_remapped", "class_wrong_supervised_channel"} <= codes
    assert detail["gradient"]["reduction"] == "none"
    assert len(detail["observations"]) == 19


@pytest.mark.live
def test_inconsistent_loss_ignore_index_silently_deletes_road():
    decl = make_cityscapes_train_ids_declaration()
    raw = diagnostic_mask(decl, 64)
    raw = raw.copy()
    raw[raw == 255] = 0  # keep all targets in range so wrong ignore_index runs silently
    config = _config("numpy", use_declared_lut=True, num_classes=19, loss_ignore_index=0)
    result = trace_pipeline(encode_png(raw, "L"), decl, config)
    assert result.loss_affected_classes == ["road"]
    observed, _ = observed_loss_affected_classes(decl, result)
    assert observed == ["road"]
    codes = {f["code"] for f in result.findings}
    assert "loss_ignore_collides_valid_class" in codes
    assert "loss_ignore_index_mismatch" in codes
    assert "class_deleted_from_loss" in codes
    road = next(e for e in result.mapping if e["role"] == "class" and e["class_name"] == "road")
    assert road["processed_values"] == [0]
    assert road["loss_supervised_channels"] == []
    assert road["loss_ignored_values"] == [0]


@pytest.mark.live
def test_ignored_raw_background_leak_detected_without_class_mapping_error():
    decl = make_custom8_declaration()
    raw = diagnostic_mask(decl, 64)
    lut = {c.raw_value: c.target_id for c in decl.classes}
    lut[255] = 0
    result = trace_pipeline(
        encode_png(raw, "P"),
        decl,
        _config("pillow", lut=lut, num_classes=8),
    )
    # Every declared class still maps to its own channel, yet the pipeline is unsafe:
    assert result.loss_affected_classes == []
    codes = {f["code"] for f in result.findings}
    assert "ignored_raw_supervised" in codes
    assert "ignored_raw_remapped" in codes
    assert "eval_ignored_raw_counted" in codes
    leak = next(f for f in result.findings if f["code"] == "ignored_raw_supervised")
    assert leak["raw_value"] == 255
    assert leak["supervised_channels"] == [0]


@pytest.mark.live
def test_in_range_mapping_shift_and_collision_is_detected_silently():
    decl = make_cityscapes_train_ids_declaration()
    raw = diagnostic_mask(decl, 64)
    lut = {0: 0}
    for value in range(1, 19):
        lut[value] = value - 1
    lut[255] = 255
    result = trace_pipeline(
        encode_png(raw, "L"),
        decl,
        _config("torchvision", lut=lut, num_classes=19),
    )
    assert result.processed_in_range is True
    assert result.loss_error is False
    assert result.findings
    codes = {f["code"] for f in result.findings}
    assert "class_collision" in codes
    assert "class_wrong_supervised_channel" in codes
    assert "channel_unsupervised" in codes
    assert result.loss_affected_classes == sorted(c.name for c in decl.classes if c.target_id != 0)


@pytest.mark.live
def test_eval_mapping_mismatch_detected_when_loss_is_clean():
    decl = make_custom8_declaration()
    raw = diagnostic_mask(decl, 64)
    config = _config("numpy", num_classes=8, eval_label_map={2: 3, 3: 2})
    result = trace_pipeline(encode_png(raw, "P"), decl, config)
    assert result.loss_affected_classes == []
    codes = {f["code"] for f in result.findings}
    assert "eval_class_remapped" in codes
    remapped = sorted(f["class_name"] for f in result.findings if f["code"] == "eval_class_remapped")
    assert remapped == ["building", "vegetation"]


@pytest.mark.live
def test_eval_drop_and_ignore_collision_are_detected():
    decl = make_binary_declaration()
    raw = diagnostic_mask(decl, 64)
    dropped = trace_pipeline(
        encode_png(raw, "L"),
        decl,
        _config("numpy", num_classes=2, eval_ignore_index=0),
    )
    assert "eval_class_dropped" in {f["code"] for f in dropped.findings}
    assert "eval_ignore_index_mismatch" in {f["code"] for f in dropped.findings}
    dropped_bg = next(
        f for f in dropped.findings if f["code"] == "eval_class_dropped" and f.get("class_name") == "background"
    )
    assert dropped_bg["raw_value"] == 0


@pytest.mark.live
def test_trace_exposes_mapping_matrix_and_raw_cityscapes_void_handling():
    decl = make_cityscapes_raw_declaration()
    raw = diagnostic_mask(decl, 64)
    result = trace_pipeline(
        encode_png(raw, "P"),
        decl,
        _config("pile" if False else "pillow", use_declared_lut=True, num_classes=19),
    )
    assert result.findings == []
    assert len(result.mapping) == 19 + len(decl.ignored_raw)
    classes = [e for e in result.mapping if e["role"] == "class"]
    assert len(classes) == 19
    for entry in classes:
        assert entry["processed_values"] == [entry["declared_target_id"]]
        assert entry["loss_supervised_channels"] == [entry["declared_target_id"]]
        assert entry["eval_classes"] == [entry["declared_eval_id"]]
        assert entry["pixels"] > 0
    ignored = [e for e in result.mapping if e["role"] == "ignored"]
    assert all(e["processed_values"] == [255] and e["loss_supervised_channels"] == [] for e in ignored)
    assert all(e["eval_classes"] == [] and e["eval_ignored_pixels"] == e["pixels"] for e in ignored)


@pytest.mark.live
def test_trace_rejects_undeclared_pixels_and_missing_declaration():
    decl = make_binary_declaration()
    config = _config("numpy", num_classes=2)
    image = np.array([[0, 1], [99, 255]], dtype=np.uint8)
    with pytest.raises(UndeclaredValueError):
        trace_pipeline(image, decl, config)
    with pytest.raises(DeclarationError):
        trace_pipeline(np.array([[0, 1]], dtype=np.uint8), None, config)
    with pytest.raises(DeclarationError):
        trace_pipeline(np.array([[0, 1]], dtype=np.uint8), "binary", config)


def test_config_validation_and_export_roundtrip():
    decl = make_custom8_declaration()
    raw = diagnostic_mask(decl, 64)
    config = _config("numpy", lut={0: 1}, num_classes=8, resize=(32, 32), eval_label_map={2: 3})
    exported = export_config(config)
    assert exported["preprocess"]["lut"] == {"0": 1}
    assert exported["preprocess"]["resize"] == [32, 32]
    assert exported["eval"]["label_map"] == {"2": 3}
    assert export_config(normalize_config(exported)) == exported
    with pytest.raises(ConfigError):
        normalize_config({"preprocess": {"adapter": "numpy"}, "loss": {"num_classes": 8, "ignore_index": 255, "reduction": "mean"}, "eval": {"num_classes": 8, "ignore_index": 255}})
    with pytest.raises(ConfigError):
        normalize_config({"preprocess": {"adapter": "numpy"}, "loss": {"num_classes": 8, "ignore_index": 255}, "eval": {"num_classes": 8, "ignore_index": 255}, "extra": 1})
    assert raw.shape == (64, 64)
