from __future__ import annotations

import numpy as np
import pytest

from maskroute.adapters import (
    ADAPTERS,
    ConfigError,
    hf_processor_class_name,
    normalize_preprocess_config,
)
from maskroute.datasets import (
    diagnostic_mask,
    encode_png,
    make_ade20k_style_declaration,
    make_cityscapes_train_ids_declaration,
    make_custom8_declaration,
    make_onebased8_declaration,
)
from maskroute.declarations import canonical_lut_dict
from maskroute.scenarios import _config
from maskroute.trace import trace_pipeline


@pytest.mark.live
@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize("png_mode", ["P", "L"])
def test_clean_adapters_map_palette_and_grayscale_identically(adapter, png_mode):
    decl = make_custom8_declaration()
    raw = diagnostic_mask(decl, 64)
    image = encode_png(raw, png_mode)
    config = _config(adapter, num_classes=8, use_declared_lut=True)
    result = trace_pipeline(image, decl, config)
    assert result.findings == []
    processed = result.arrays["processed"]
    assert processed.shape == (64, 64)
    # declared mapping raw 0..7 -> 0..7, ignore 255 -> 255
    lut = np.array(canonical_lut_dict(decl))
    expected = np.full_like(raw, 255, dtype=np.int64)
    for cls in decl.classes:
        expected[raw == cls.raw_value] = cls.target_id
    assert np.array_equal(processed, expected)
    assert np.array_equal(result.arrays["raw_at_output"], raw.astype(np.int64))
    assert not lut.size == 0


@pytest.mark.live
def test_hf_segformer_real_do_reduce_labels_behavior():
    assert hf_processor_class_name() == "SegformerImageProcessor"
    decl = make_cityscapes_train_ids_declaration()
    raw = diagnostic_mask(decl, 64)
    result = trace_pipeline(
        encode_png(raw, "P"),
        decl,
        _config("hf_segformer", do_reduce_labels=True, num_classes=19),
    )
    processed = result.arrays["processed"]
    raw_at_output = result.arrays["raw_at_output"]
    # class 0 -> 255 (ignored), class 1 -> 0, ..., class 18 -> 17, raw 255 stays 255
    assert set(np.unique(processed[raw_at_output == 0]).tolist()) == {255}
    assert set(np.unique(processed[raw_at_output == 1]).tolist()) == {0}
    assert set(np.unique(processed[raw_at_output == 18]).tolist()) == {17}
    assert set(np.unique(processed[raw_at_output == 255]).tolist()) == {255}
    assert result.processed_in_range is True
    codes = {f["code"] for f in result.findings}
    assert "class_deleted_from_loss" in codes
    assert "class_remapped" in codes
    assert result.loss_affected_classes == sorted(c.name for c in decl.classes)


@pytest.mark.live
def test_hf_double_reduction_matches_explicit_composed_lut():
    decl = make_onebased8_declaration()
    raw = diagnostic_mask(decl, 64)
    first = canonical_lut_dict(decl)
    hf_result = trace_pipeline(
        encode_png(raw, "L"),
        decl,
        _config("hf_segformer", lut=first, do_reduce_labels=True, num_classes=8),
    )
    second = {v: (255 if v in (0, 255) else v - 1) for v in range(256)}
    composed = {raw_value: second[first[raw_value]] for raw_value in sorted(decl.declared_raw_values)}
    np_result = trace_pipeline(
        encode_png(raw, "L"),
        decl,
        _config("numpy", lut=composed, num_classes=8),
    )
    assert np.array_equal(hf_result.arrays["processed"], np_result.arrays["processed"])
    assert hf_result.loss_affected_classes == np_result.loss_affected_classes == sorted(
        c.name for c in decl.classes
    )


@pytest.mark.live
@pytest.mark.parametrize("adapter", ADAPTERS)
def test_resize_geometry_and_region_alignment(adapter):
    decl = make_custom8_declaration()
    raw = diagnostic_mask(decl, 64)
    result = trace_pipeline(
        encode_png(raw, "P"),
        decl,
        _config(adapter, num_classes=8, use_declared_lut=True, resize=(32, 32)),
    )
    assert result.findings == []
    assert result.arrays["processed"].shape == (32, 32)
    assert result.arrays["raw_at_output"].shape == (32, 32)
    assert set(np.unique(result.arrays["raw_at_output"]).tolist()) == decl.declared_raw_values
    assert result.arrays["processed"].min() >= 0 and result.arrays["processed"].max() <= 255


@pytest.mark.live
def test_hf_reduce_on_ade20k_one_based_is_clean_and_keeps_deliberate_background_ignored():
    decl = make_ade20k_style_declaration()
    raw = diagnostic_mask(decl, 128)
    result = trace_pipeline(
        encode_png(raw, "L"),
        decl,
        _config("hf_segformer", do_reduce_labels=True, num_classes=150),
    )
    assert result.findings == []
    assert result.arrays["processed"].shape == (128, 128)
    assert int(result.arrays["processed"][raw == 0][0]) == 255
    assert int(result.arrays["processed"][raw == 1][0]) == 0
    assert int(result.arrays["processed"][raw == 150][0]) == 149
    ignored_entry = next(e for e in result.mapping if e["role"] == "ignored" and e["raw_value"] == 0)
    assert ignored_entry["loss_supervised_channels"] == []
    assert ignored_entry["eval_classes"] == []


def test_preprocess_config_validation():
    with pytest.raises(ConfigError):
        normalize_preprocess_config({"adapter": "bogus"})
    with pytest.raises(ConfigError):
        normalize_preprocess_config({"adapter": "numpy", "do_reduce_labels": True})
    with pytest.raises(ConfigError):
        normalize_preprocess_config({"adapter": "numpy", "use_declared_lut": True, "lut": {"0": 0}})
    with pytest.raises(ConfigError):
        normalize_preprocess_config({"adapter": "numpy", "resize": [0, 32]})
    with pytest.raises(ConfigError):
        normalize_preprocess_config({"adapter": "numpy", "unknown": 1})
    norm = normalize_preprocess_config({"adapter": "numpy", "resize": [32, 16], "lut": {"1": 2}})
    assert norm["resize"] == (32, 16) and norm["lut"] == {1: 2}
