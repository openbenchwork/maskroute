"""Pre-registered S2 tests: pytest -q tests/label_reduction.

Each test runs real Hugging Face SegformerImageProcessor (constructed locally,
no downloads) and real PyTorch CrossEntropyLoss(reduction="none") gradients,
then compares MaskRoute's predicted affected-class set with observed gradients.
"""

from __future__ import annotations

from maskroute.adapters import hf_processor_class_name
from maskroute.datasets import diagnostic_mask, encode_png, make_cityscapes_train_ids_declaration
from maskroute.label_reduction import run_all_cases, run_case
from maskroute.scenarios import _config
from maskroute.trace import trace_pipeline


def test_class_zero_disappears_under_inappropriate_segformer_reduction():
    case = run_case("segformer_inappropriate_reduction")
    assert case["preprocess_adapter"] == "hf_segformer"
    assert case["hf_processor_class"] == "SegformerImageProcessor"
    assert hf_processor_class_name() == "SegformerImageProcessor"
    assert case["class_zero_name"] == "road"
    assert case["class_zero_processed_values"] == [255]
    assert case["class_zero_loss_supervised_channels"] == []
    assert case["class_zero_observed_supervised"] is False
    assert case["predicted_equals_observed"] is True
    assert case["predicted_affected_classes"] == case["observed_affected_classes"]
    assert case["class_zero_deleted"] is True
    # class 0 disappears and every shifted class is predicted affected
    assert "road" in case["predicted_affected_classes"]
    assert len(case["predicted_affected_classes"]) == 19
    assert "class_deleted_from_loss" in case["finding_codes"]
    assert "class_remapped" in case["finding_codes"]


def test_double_reduction_of_preconverted_labels_deletes_first_class_and_shifts():
    case = run_case("double_reduction_preconverted")
    assert case["preprocess_adapter"] == "hf_segformer"
    assert case["hf_processor_class"] == "SegformerImageProcessor"
    assert case["class_zero_name"] == "ade_class_001"
    assert case["class_zero_processed_values"] == [255]
    assert case["class_zero_loss_supervised_channels"] == []
    assert case["class_zero_observed_supervised"] is False
    assert case["predicted_equals_observed"] is True
    assert case["predicted_affected_classes"] == case["observed_affected_classes"]
    assert case["class_zero_deleted"] is True
    assert len(case["predicted_affected_classes"]) == 150
    assert "class_deleted_from_loss" in case["finding_codes"]
    assert "channel_unsupervised" in case["finding_codes"]


def test_inconsistent_loss_ignore_index_deletes_class_zero_silently():
    case = run_case("inconsistent_loss_ignore_index")
    assert case["loss_function"] == "torch.nn.CrossEntropyLoss(reduction='none')"
    assert case["config"]["loss"]["ignore_index"] == 0
    assert case["class_zero_name"] == "road"
    assert case["class_zero_processed_values"] == [0]
    assert case["class_zero_loss_supervised_channels"] == []
    assert case["class_zero_observed_supervised"] is False
    assert case["predicted_equals_observed"] is True
    assert case["predicted_affected_classes"] == ["road"]
    assert case["observed_affected_classes"] == ["road"]
    assert case["class_zero_deleted"] is True
    assert "loss_ignore_collides_valid_class" in case["finding_codes"]
    assert "loss_ignore_index_mismatch" in case["finding_codes"]
    assert "class_deleted_from_loss" in case["finding_codes"]


def test_inconsistent_loss_ignore_index_actual_ce_gradient_drops_road_only():
    decl = make_cityscapes_train_ids_declaration()
    raw = diagnostic_mask(decl, 64)
    raw = raw.copy()
    raw[raw == 255] = 0
    trace = trace_pipeline(
        encode_png(raw, "P"),
        decl,
        _config("hf_segformer", use_declared_lut=True, num_classes=19, loss_ignore_index=0),
    )
    from maskroute.trace import observed_loss_affected_classes

    observed, detail = observed_loss_affected_classes(decl, trace)
    assert observed == ["road"]
    road_obs = next(o for o in detail["observations"] if o["class_name"] == "road")
    assert road_obs["observed_supervised"] is False
    assert road_obs["observed_pattern"] == "ignored_all_zero"
    assert detail["gradient"]["reduction"] == "none"
    bicycle_obs = next(o for o in detail["observations"] if o["class_name"] == "bicycle")
    assert bicycle_obs["observed_supervised"] is True and bicycle_obs["observed_channel"] == 18


def test_all_label_reduction_cases_report_predicted_equals_observed():
    report = run_all_cases()
    assert report["real_hf_processor"] is True
    assert report["real_torch_cross_entropy"] is True
    assert report["hf_processor_class"] == "SegformerImageProcessor"
    assert report["downloads_required"] is False
    assert report["all_predicted_equal_observed"] is True
    assert report["all_class_zero_deleted"] is True
    assert set(report["cases"]) == {
        "segformer_inappropriate_reduction",
        "double_reduction_preconverted",
        "inconsistent_loss_ignore_index",
    }
