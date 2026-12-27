from __future__ import annotations

import json

import pytest

from maskroute.datasets import (
    diagnostic_mask,
    encode_png,
    make_ade20k_style_declaration,
    make_cityscapes_train_ids_declaration,
)
from maskroute.declarations import DeclarationError
from maskroute.repair import propose_repair, verify_repair
from maskroute.scenarios import _config, repair_selection_specs, unsafe_case_specs
from maskroute.trace import export_config, normalize_config, trace_pipeline


@pytest.mark.live
def test_propose_repair_canonical_config_from_declaration():
    decl = make_cityscapes_train_ids_declaration()
    raw = diagnostic_mask(decl, 64)
    original = _config("hf_segformer", do_reduce_labels=True, num_classes=19, resize=(32, 32))
    proposal = propose_repair(decl, original)
    assert proposal["preprocess"]["adapter"] == "hf_segformer"
    assert proposal["preprocess"]["use_declared_lut"] is True
    assert proposal["preprocess"]["do_reduce_labels"] is False
    assert proposal["preprocess"]["resize"] == [32, 32]
    assert proposal["loss"] == {"num_classes": 19, "ignore_index": 255, "reduction": "none"}
    assert proposal["eval"] == {"num_classes": 19, "ignore_index": 255, "label_map": None}
    verification = verify_repair(encode_png(raw, "P"), decl, original, proposal)
    assert verification["verified"] is True
    assert verification["rerun_findings"] == []
    assert verification["newly_ignored_valid_pixels"] == 0
    assert verification["valid_pixels_ignored_after"] == 0
    assert verification["valid_pixels_supervised_after"] == verification["valid_pixels_total"]


@pytest.mark.live
@pytest.mark.parametrize("mechanism", ["double_reduction", "ignore_index_mismatch", "mapping_shift_or_passthrough", "eval_mapping_mismatch"])
def test_repair_verifies_across_mechanisms(mechanism):
    spec = next(s for s in unsafe_case_specs() if s.mechanism == mechanism and s.adapter == "numpy" and s.png_mode == "L")
    raw = diagnostic_mask(spec.declaration, spec.mask_size)
    proposal = propose_repair(spec.declaration, spec.config)
    verification = verify_repair(encode_png(raw, "L"), spec.declaration, spec.config, proposal)
    assert verification["baseline_findings"]
    assert verification["verified"] is True
    assert verification["incorrect_recommended_repair"] is False
    assert verification["newly_ignored_valid_pixels"] == 0


@pytest.mark.live
def test_repair_preserves_valid_pixels_that_baseline_deleted():
    decl = make_ade20k_style_declaration()
    raw = diagnostic_mask(decl, 128)
    spec = next(
        s
        for s in unsafe_case_specs()
        if s.mechanism == "double_reduction" and s.dataset == "ade20k_style_one_based" and s.variant == 0 and s.adapter == "numpy" and s.png_mode == "P"
    )
    verification = verify_repair(encode_png(raw, "P"), decl, spec.config)
    assert verification["valid_pixels_supervised_before"] < verification["valid_pixels_total"]
    assert verification["valid_pixels_supervised_after"] == verification["valid_pixels_total"]
    assert verification["newly_ignored_valid_pixels"] == 0
    assert verification["valid_pixels_ignored_after"] == 0


def test_repair_refuses_missing_or_ambiguous_declaration():
    config = _config("numpy", num_classes=2)
    for bad in (
        None,
        "binary_background_foreground",
        {},
        {
            "name": "dup",
            "classes": [
                {"name": "a", "raw_value": 0, "target_id": 0},
                {"name": "b", "raw_value": 0, "target_id": 1},
            ],
            "ignored_raw": [255],
            "ignore_index": 255,
        },
    ):
        with pytest.raises(DeclarationError):
            propose_repair(bad, config)


@pytest.mark.live
def test_proposed_config_roundtrips_through_json_and_reruns(tmp_path):
    spec = repair_selection_specs()[0]
    raw = diagnostic_mask(spec.declaration, spec.mask_size)
    image = encode_png(raw, spec.png_mode)
    proposal = propose_repair(spec.declaration, spec.config)
    path = tmp_path / "proposed.json"
    path.write_text(json.dumps(proposal, indent=2, sort_keys=True), encoding="utf-8")
    reloaded = export_config(normalize_config(json.loads(path.read_text(encoding="utf-8"))))
    assert reloaded == proposal
    verification = verify_repair(image, spec.declaration, spec.config, reloaded)
    assert verification["verified"] is True
    repaired_trace = trace_pipeline(image, spec.declaration, reloaded)
    assert repaired_trace.findings == []
    assert repaired_trace.loss_affected_classes == []
