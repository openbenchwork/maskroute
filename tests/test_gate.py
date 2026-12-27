from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_checked_in_gate_evidence_schema_and_pass():
    required_files = [
        "coverage.json",
        "label_reduction.json",
        "detection.json",
        "gradient_oracle.json",
        "repairs.json",
        "discrimination.json",
        "declaration_enforcement.json",
        "gate.json",
        "findings.md",
    ]
    for name in required_files:
        assert (REPORTS / name).exists(), name
    gate = json.loads((REPORTS / "gate.json").read_text(encoding="utf-8"))
    assert [c["id"] for c in gate["criteria"]] == ["S1", "S2", "S3", "S4", "S5"]
    assert [k["id"] for k in gate["kill_criteria"]] == ["K1", "K2", "K3"]
    for criterion in gate["criteria"]:
        assert set(["id", "description", "threshold", "observed", "passed"]) <= set(criterion)
        assert criterion["passed"] is True, criterion["id"]
    for kill in gate["kill_criteria"]:
        assert set(["id", "description", "observed", "triggered"]) <= set(kill)
        assert kill["triggered"] is False, kill["id"]
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert gate["gate_passed"] is True

    detection = json.loads((REPORTS / "detection.json").read_text(encoding="utf-8"))
    assert len(detection["records"]) == 240
    assert detection["summary"]["unsafe_total"] == 160
    assert detection["summary"]["detections"] >= 156
    assert detection["summary"]["false_positives"] <= 1

    oracle = json.loads((REPORTS / "gradient_oracle.json").read_text(encoding="utf-8"))
    assert oracle["region_count"] >= 500
    assert oracle["all_agree"] is True
    assert all(r["loss_reduction"] == "none" for r in oracle["regions"] if r["predicted_supervised"])

    repairs = json.loads((REPORTS / "repairs.json").read_text(encoding="utf-8"))
    assert len(repairs["cases"]) == 60
    assert repairs["verified_repairs"] >= 57
    assert repairs["newly_ignored_valid_pixels_total"] == 0
    assert repairs["incorrect_recommended_repairs"] == 0
    for case in repairs["cases"]:
        assert (ROOT / case["proposed_config_path"]).exists()


def test_label_reduction_evidence_matches_report():
    report = json.loads((REPORTS / "label_reduction.json").read_text(encoding="utf-8"))
    assert report["hf_processor_class"] == "SegformerImageProcessor"
    for name in (
        "segformer_inappropriate_reduction",
        "double_reduction_preconverted",
        "inconsistent_loss_ignore_index",
    ):
        case = report["cases"][name]
        assert case["predicted_equals_observed"] is True
        assert case["class_zero_deleted"] is True
        assert case["predicted_affected_classes"] == case["observed_affected_classes"]


def test_gate_recompute_is_fresh_and_label_reduction_pytest_passes():
    before = (REPORTS / "gate.json").read_text(encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "check_gate.py")],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + "\n" + proc.stderr
    after = (REPORTS / "gate.json").read_text(encoding="utf-8")
    assert json.loads(after) == json.loads(before)
    summary = json.loads(proc.stdout)
    assert summary["pytest_label_reduction"]["passed"] >= 3
    assert summary["pytest_label_reduction"]["failed"] == 0
    assert summary["gate_passed"] is True
