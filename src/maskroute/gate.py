"""Evaluate the pre-registered MaskRoute gate from checked-in real-run reports."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from .adapters import ADAPTERS
from .trace import export_config, normalize_config

ROOT = Path(__file__).resolve().parents[2]


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _torchvision_cityscapes_metadata() -> tuple[list[tuple[str, int, int]], list[int]]:
    from torchvision.datasets import Cityscapes

    training = sorted(
        (c for c in Cityscapes.classes if c.train_id != 255 and not c.ignore_in_eval),
        key=lambda c: c.train_id,
    )
    expected = [(c.name, int(c.id), int(c.train_id)) for c in training]
    void_raw = sorted(c.id for c in Cityscapes.classes if c.train_id == 255 and c.id >= 0)
    return expected, void_raw


def _eval_s1(coverage: dict[str, Any]) -> dict[str, Any]:
    conventions = {c["convention_id"]: c for c in coverage.get("conventions", [])}
    expected_training, expected_void = _torchvision_cityscapes_metadata()
    expected_train_only = [(name, train_id) for name, _raw, train_id in expected_training]
    problems: list[str] = []

    required_kinds = {
        "cityscapes_training_ids": 19,
        "cityscapes_raw_ids": 19,
        "ade20k_one_based": 150,
        "binary": 2,
        "custom_8class": 8,
    }
    found_kinds = {c.get("kind") for c in conventions.values()}
    for kind in required_kinds:
        if kind not in found_kinds:
            problems.append(f"missing convention kind {kind}")

    cs_train = conventions.get("cityscapes_train_ids")
    cs_train_ok = False
    if cs_train:
        classes = cs_train.get("classes", [])
        reported = [(c.get("name"), int(c.get("target_id", -1))) for c in classes]
        raw_ok = all(int(c.get("raw_value", -1)) == int(c.get("target_id", -2)) for c in classes)
        cs_train_ok = bool(
            cs_train.get("kind") == "cityscapes_training_ids"
            and len(classes) == 19
            and reported == expected_train_only
            and raw_ok
            and int(cs_train.get("ignore_index", -1)) == 255
            and int(cs_train.get("num_classes", -1)) == 19
        )
    if not cs_train_ok:
        problems.append("cityscapes_train_ids does not match the 19 Torchvision Cityscapes training classes")

    cs_raw = conventions.get("cityscapes_raw_ids")
    cs_raw_ok = False
    if cs_raw:
        classes = cs_raw.get("classes", [])
        reported = [
            (c.get("name"), int(c.get("raw_value", -1)), int(c.get("target_id", -1))) for c in classes
        ]
        ignored = {int(v) for v in cs_raw.get("ignored_raw", [])}
        cs_raw_ok = bool(
            cs_raw.get("kind") == "cityscapes_raw_ids"
            and len(classes) == 19
            and reported == expected_training
            and set(expected_void).issubset(ignored)
            and int(cs_raw.get("ignore_index", -1)) == 255
        )
    if not cs_raw_ok:
        problems.append("cityscapes_raw_ids does not match Torchvision raw ids/trainIds/void ids")

    ade = next((c for c in conventions.values() if c.get("kind") == "ade20k_one_based"), None)
    ade_ok = False
    if ade:
        classes = ade.get("classes", [])
        raw_values = sorted(int(c.get("raw_value", -1)) for c in classes)
        targets = {int(c.get("raw_value", -1)): int(c.get("target_id", -1)) for c in classes}
        ade_ok = bool(
            ade.get("num_classes") == 150
            and len(classes) == 150
            and raw_values == list(range(1, 151))
            and all(targets[raw] == raw - 1 for raw in range(1, 151))
            and 0 in {int(v) for v in ade.get("ignored_raw", [])}
            and int(ade.get("ignore_index", -1)) == 255
        )
    if not ade_ok:
        problems.append("ade20k_one_based convention is not a 150-class raw 1..150 -> 0..149 mapping with raw 0 ignored")

    binary = next((c for c in conventions.values() if c.get("kind") == "binary"), None)
    binary_ok = False
    if binary:
        classes = binary.get("classes", [])
        by_raw = {int(c.get("raw_value", -1)): c for c in classes}
        binary_ok = bool(
            binary.get("num_classes") == 2
            and len(classes) == 2
            and set(by_raw) == {0, 1}
            and by_raw[0].get("name") == "background"
            and by_raw[1].get("name") == "foreground"
            and int(by_raw[0].get("target_id", -1)) == 0
            and int(by_raw[1].get("target_id", -1)) == 1
        )
    if not binary_ok:
        problems.append("binary background/foreground convention missing or misdeclared")

    custom = next((c for c in conventions.values() if c.get("kind") == "custom_8class"), None)
    custom_ok = False
    if custom:
        classes = custom.get("classes", [])
        raw_values = sorted(int(c.get("raw_value", -1)) for c in classes)
        target_values = sorted(int(c.get("target_id", -1)) for c in classes)
        custom_ok = bool(
            custom.get("num_classes") == 8
            and len(classes) == 8
            and raw_values == list(range(8))
            and target_values == list(range(8))
        )
    if not custom_ok:
        problems.append("custom_8class convention missing or misdeclared")

    case_checks_ok = True
    png_modes_by_convention: dict[str, list[str]] = {}
    adapters_covered: set[str] = set()
    total_cases = 0
    for cid, convention in conventions.items():
        modes = sorted({c.get("png_mode") for c in convention.get("cases", [])})
        png_modes_by_convention[cid] = [str(m) for m in modes]
        adapters_covered.update(str(c.get("adapter")) for c in convention.get("cases", []))
        if modes != ["L", "P"]:
            problems.append(f"{cid}: PNG modes tested are {modes}, expected ['L', 'P']")
            case_checks_ok = False
        seen_pairs = set()
        for case in convention.get("cases", []):
            total_cases += 1
            seen_pairs.add((case.get("adapter"), case.get("png_mode")))
            checks = (
                case.get("png_raw_roundtrip") is True
                and case.get("clean") is True
                and case.get("findings_count") == 0
                and case.get("all_classes_present") is True
                and case.get("all_classes_mapped_correct") is True
                and case.get("all_classes_supervised_correct") is True
                and case.get("all_classes_eval_correct") is True
                and case.get("ignored_regions_suppressed") is True
                and case.get("declared_values_present") is True
                and int(case.get("class_pixels", -1)) == int(case.get("eval_valid_pixels", -2))
            )
            if not checks:
                problems.append(f"{cid}: coverage case {case.get('case_id')} failed a real-run check")
                case_checks_ok = False
        expected_pairs = {(adapter, mode) for adapter in ADAPTERS for mode in ("L", "P")}
        if seen_pairs != expected_pairs:
            problems.append(f"{cid}: coverage adapter/mode pairs incomplete ({len(seen_pairs)}/8)")
            case_checks_ok = False
        if convention.get("all_cases_clean") is not True:
            problems.append(f"{cid}: all_cases_clean is not true")
            case_checks_ok = False
    if int(coverage.get("cityscapes_training_class_count", -1)) != 19:
        problems.append("cityscapes_training_class_count != 19")
        case_checks_ok = False
    if int(coverage.get("total_cases", -1)) != total_cases:
        problems.append("coverage total_cases inconsistent with case records")
        case_checks_ok = False
    expected_adapters = set(ADAPTERS)
    if adapters_covered != expected_adapters:
        problems.append(f"adapters covered {sorted(adapters_covered)} != {sorted(expected_adapters)}")
        case_checks_ok = False

    observed = {
        "conventions": len(conventions),
        "convention_kinds": sorted(str(c.get("kind")) for c in conventions.values()),
        "cityscapes_training_classes": len(cs_train.get("classes", [])) if cs_train else 0,
        "cityscapes_metadata_matches_torchvision": cs_train_ok,
        "cityscapes_raw_metadata_matches_torchvision": cs_raw_ok,
        "ade_one_based_classes": len(ade.get("classes", [])) if ade else 0,
        "binary_classes": len(binary.get("classes", [])) if binary else 0,
        "custom_8class_classes": len(custom.get("classes", [])) if custom else 0,
        "png_modes_by_convention": png_modes_by_convention,
        "adapters_covered": sorted(adapters_covered),
        "total_cases": total_cases,
        "all_case_checks_passed": bool(case_checks_ok),
        "problems": problems,
    }
    passed = bool(
        not problems
        and cs_train_ok
        and cs_raw_ok
        and ade_ok
        and binary_ok
        and custom_ok
        and case_checks_ok
        and total_cases >= 40
    )
    return {
        "id": "S1",
        "description": "Cover all 19 Cityscapes training classes, ADE20K-style one-based mapping, binary background/foreground and 8-class custom, with both palette-indexed and grayscale PNGs through real adapters.",
        "threshold": "all 4 required conventions + Torchvision Cityscapes 19-class metadata match; PNG modes P and L; all real-run cases clean/correct",
        "observed": observed,
        "passed": passed,
    }


def _eval_s2(label_reduction: dict[str, Any], pytest_result: dict[str, Any]) -> dict[str, Any]:
    from .adapters import hf_processor_class_name

    cases = label_reduction.get("cases", {})
    required = (
        "segformer_inappropriate_reduction",
        "double_reduction_preconverted",
        "inconsistent_loss_ignore_index",
    )
    problems: list[str] = []
    case_obs: dict[str, Any] = {}
    for name in required:
        case = cases.get(name)
        if not case:
            problems.append(f"missing label_reduction case {name}")
            case_obs[name] = {"present": False}
            continue
        predicted = list(case.get("predicted_affected_classes", []))
        observed = list(case.get("observed_affected_classes", []))
        match = bool(
            case.get("predicted_equals_observed") is True
            and sorted(predicted) == sorted(observed)
            and len(predicted) > 0
        )
        zero_deleted = bool(
            case.get("class_zero_deleted") is True
            and case.get("class_zero_name") in predicted
            and case.get("class_zero_name") in observed
            and case.get("class_zero_loss_supervised_channels") == []
            and case.get("class_zero_observed_supervised") is False
        )
        extra_ok = True
        if name == "segformer_inappropriate_reduction":
            extra_ok = bool(
                case.get("preprocess_adapter") == "hf_segformer"
                and case.get("class_zero_name") == "road"
                and case.get("class_zero_processed_values") == [255]
            )
        elif name == "double_reduction_preconverted":
            extra_ok = bool(
                case.get("preprocess_adapter") == "hf_segformer"
                and case.get("class_zero_processed_values") == [255]
                and len(predicted) >= 100
            )
        elif name == "inconsistent_loss_ignore_index":
            extra_ok = bool(
                case.get("class_zero_name") == "road"
                and case.get("class_zero_processed_values") == [0]
                and predicted == ["road"]
                and observed == ["road"]
                and int(case.get("config", {}).get("loss", {}).get("ignore_index", -1)) == 0
            )
        case_obs[name] = {
            "present": True,
            "predicted_equals_observed": match,
            "class_zero_deleted": zero_deleted,
            "affected_count": len(predicted),
            "class_zero_name": case.get("class_zero_name"),
            "class_zero_processed_values": case.get("class_zero_processed_values"),
            "failure_specific_checks": extra_ok,
        }
        if not match:
            problems.append(f"{name}: predicted affected set != observed affected set")
        if not zero_deleted:
            problems.append(f"{name}: class-zero disappearance not reproduced")
        if not extra_ok:
            problems.append(f"{name}: failure-specific real-tool checks failed")

    real_hf = bool(
        label_reduction.get("real_hf_processor") is True
        and label_reduction.get("real_torch_cross_entropy") is True
        and label_reduction.get("hf_processor_class") == hf_processor_class_name()
        and hf_processor_class_name() == "SegformerImageProcessor"
    )
    if not real_hf:
        problems.append("label_reduction evidence is not from the real locally constructed SegformerImageProcessor + PyTorch CE")
    pytest_ok = bool(
        pytest_result.get("returncode") == 0
        and int(pytest_result.get("passed", 0)) >= 3
        and int(pytest_result.get("failed", 0)) == 0
        and int(pytest_result.get("errors", 0)) == 0
    )
    if not pytest_ok:
        problems.append("pytest tests/label_reduction did not pass")
    observed = {
        "cases": case_obs,
        "real_hf_processor_class": label_reduction.get("hf_processor_class"),
        "expected_hf_processor_class": hf_processor_class_name(),
        "real_hf_and_pytorch": real_hf,
        "pytest_returncode": pytest_result.get("returncode"),
        "pytest_passed": pytest_result.get("passed"),
        "pytest_failed": pytest_result.get("failed"),
        "pytest_errors": pytest_result.get("errors"),
        "problems": problems,
    }
    passed = bool(not problems and all(case_obs[n].get("present") for n in required))
    return {
        "id": "S2",
        "description": "pytest tests/label_reduction reproduces class-zero disappearance under inappropriate SegFormer reduction, double reduction of preconverted labels, and inconsistent loss ignore index, each with predicted affected-class set.",
        "threshold": "pytest tests/label_reduction passes (>=3 tests, 0 failed); all 3 required cases match predicted vs observed affected-class sets and delete class zero",
        "observed": observed,
        "passed": passed,
    }


def _eval_s3(detection: dict[str, Any]) -> dict[str, Any]:
    records = detection.get("records", [])
    unsafe = [r for r in records if r.get("oracle_unsafe") is True]
    clean = [r for r in records if r.get("oracle_clean") is True]
    mechanism_counts: dict[str, int] = {}
    detections = 0
    inconsistent_flags = 0
    in_range_detected = 0
    for rec in unsafe:
        mechanism = str(rec.get("mechanism"))
        mechanism_counts[mechanism] = mechanism_counts.get(mechanism, 0) + 1
        findings_count = int(rec.get("findings_count", -1))
        codes = rec.get("finding_codes", {})
        codes_sum = int(sum(int(v) for v in codes.values())) if isinstance(codes, dict) else -1
        detected = findings_count > 0
        if rec.get("detected") is not detected or codes_sum != findings_count:
            inconsistent_flags += 1
        if detected and codes_sum == findings_count:
            detections += 1
        if (
            detected
            and rec.get("processed_in_range") is True
            and rec.get("loss_error") is False
        ):
            in_range_detected += 1
    false_positives = 0
    for rec in clean:
        findings_count = int(rec.get("findings_count", -1))
        codes = rec.get("finding_codes", {})
        codes_sum = int(sum(int(v) for v in codes.values())) if isinstance(codes, dict) else -1
        detected = findings_count > 0
        if rec.get("detected") is not detected or codes_sum != findings_count:
            inconsistent_flags += 1
        if detected:
            false_positives += 1
    per_mechanism_detected: dict[str, int] = {}
    for mechanism in sorted(mechanism_counts):
        per_mechanism_detected[mechanism] = sum(
            1
            for r in unsafe
            if r.get("mechanism") == mechanism
            and int(r.get("findings_count", 0)) > 0
            and r.get("detected") is True
        )
    structure_ok = bool(
        len(unsafe) == 160
        and len(clean) == 80
        and len(mechanism_counts) == 5
        and all(count == 32 for count in mechanism_counts.values())
        and inconsistent_flags == 0
    )
    passed = bool(
        structure_ok
        and detections >= 156
        and false_positives <= 1
    )
    observed = {
        "unsafe_total": len(unsafe),
        "clean_total": len(clean),
        "mechanisms": len(mechanism_counts),
        "per_mechanism_total": dict(sorted(mechanism_counts.items())),
        "detections": detections,
        "false_positives": false_positives,
        "per_mechanism_detected": per_mechanism_detected,
        "in_range_silent_detected": in_range_detected,
        "inconsistent_flags": inconsistent_flags,
    }
    return {
        "id": "S3",
        "description": "160 unsafe configurations across 5 mechanisms + 80 clean controls; >=156/160 detections and <=1 false positive.",
        "threshold": "unsafe=160 (5 mechanisms x 32), clean=80, detections>=156, false_positives<=1",
        "observed": observed,
        "passed": passed,
    }


def _eval_s4(gradient_oracle: dict[str, Any]) -> dict[str, Any]:
    regions = gradient_oracle.get("regions", [])
    agreement_count = 0
    recomputed_mismatches = 0
    valid_regions = 0
    valid_reduction_failures = 0
    invalid_regions = 0
    for region in regions:
        predicted_supervised = region.get("predicted_supervised")
        predicted_channel = region.get("predicted_channel")
        observed_supervised = region.get("observed_supervised")
        observed_channel = region.get("observed_channel")
        if predicted_supervised is True:
            valid_regions += 1
            if region.get("loss_reduction") != "none":
                valid_reduction_failures += 1
            recomputed = bool(
                observed_supervised is True
                and observed_channel == predicted_channel
                and region.get("observed_nonzero_grad") is True
                and region.get("observed_all_channels_nonzero") is True
                and observed_channel is not None
            )
        else:
            invalid_regions += 1
            recomputed = bool(
                observed_supervised is False
                and observed_channel is None
                and region.get("observed_zero_grad") is True
                and region.get("observed_nonzero_grad") is False
            )
        if region.get("agreement") is not recomputed:
            recomputed_mismatches += 1
        if recomputed and region.get("agreement") is True:
            agreement_count += 1
    region_count = len(regions)
    agreement_rate = (agreement_count / region_count) if region_count else 0.0
    top_reduction_ok = gradient_oracle.get("loss_reduction") == "none"
    passed = bool(
        region_count >= 500
        and agreement_count == region_count
        and recomputed_mismatches == 0
        and valid_regions > 0
        and invalid_regions > 0
        and valid_reduction_failures == 0
        and top_reduction_ok
    )
    observed = {
        "region_count": region_count,
        "agreement_count": agreement_count,
        "agreement_rate": agreement_rate,
        "valid_nonignored_regions": valid_regions,
        "ignored_regions": invalid_regions,
        "valid_nonignored_reduction_none_failures": valid_reduction_failures,
        "recomputed_mismatches": recomputed_mismatches,
        "top_level_reduction": gradient_oracle.get("loss_reduction"),
    }
    return {
        "id": "S4",
        "description": "gradient_oracle.json shows 100% agreement between predicted supervised channels and observed nonzero loss-gradient patterns across >=500 diagnostic regions; valid nonignored regions use reduction='none'.",
        "threshold": "region_count>=500, agreement_rate==1.0, valid nonignored regions all reduction='none'",
        "observed": observed,
        "passed": passed,
    }


def _eval_s5(repairs: dict[str, Any], reports_dir: Path) -> dict[str, Any]:
    cases = repairs.get("cases", [])
    verified_recomputed = 0
    incorrect_recommended = 0
    newly_ignored_total = 0
    ignored_after_total = 0
    inconsistent_flags = 0
    config_files_missing = 0
    config_files_mismatched = 0
    unambiguous_cases = 0
    for case in cases:
        recommended = case.get("recommended") is True
        unambiguous = case.get("unambiguous_declaration") is True
        if unambiguous:
            unambiguous_cases += 1
        rerun_findings = case.get("rerun_findings", [])
        valid_total = int(case.get("valid_pixels_total", 0))
        supervised_after = int(case.get("valid_pixels_supervised_after", 0))
        ignored_after = int(case.get("valid_pixels_ignored_after", 0))
        newly_ignored = int(case.get("newly_ignored_valid_pixels", 0))
        newly_unsup = int(case.get("newly_unsupervised_or_ignored_valid_pixels", 0))
        verified = bool(
            recommended
            and unambiguous
            and len(rerun_findings) == 0
            and int(case.get("rerun_findings_count", 0)) == 0
            and int(case.get("baseline_findings_count", 0)) > 0
            and valid_total > 0
            and supervised_after == valid_total
            and ignored_after == 0
            and newly_ignored == 0
            and newly_unsup == 0
        )
        if case.get("verified") is not verified:
            inconsistent_flags += 1
        if verified:
            verified_recomputed += 1
        incorrect = bool(recommended and not verified)
        if case.get("incorrect_recommended_repair") is not incorrect:
            inconsistent_flags += 1
        if incorrect:
            incorrect_recommended += 1
        newly_ignored_total += newly_ignored
        ignored_after_total += ignored_after
        rel_path = case.get("proposed_config_path")
        if not rel_path:
            config_files_missing += 1
        else:
            candidate = ROOT / rel_path
            if not candidate.exists():
                candidate = reports_dir.parent / rel_path
            if not candidate.exists():
                config_files_missing += 1
            else:
                try:
                    disk_config = json.loads(candidate.read_text(encoding="utf-8"))
                    normalized_disk = export_config(normalize_config(disk_config))
                except Exception:  # noqa: BLE001
                    config_files_mismatched += 1
                else:
                    if normalized_disk != case.get("proposed_config"):
                        config_files_mismatched += 1
    passed = bool(
        len(cases) == 60
        and unambiguous_cases == 60
        and verified_recomputed >= 57
        and newly_ignored_total == 0
        and ignored_after_total == 0
        and incorrect_recommended == 0
        and inconsistent_flags == 0
        and config_files_missing == 0
        and config_files_mismatched == 0
    )
    observed = {
        "cases_total": len(cases),
        "unambiguous_declared_cases": unambiguous_cases,
        "verified_repairs": verified_recomputed,
        "newly_ignored_valid_pixels_total": newly_ignored_total,
        "valid_pixels_ignored_after_total": ignored_after_total,
        "incorrect_recommended_repairs": incorrect_recommended,
        "recommended_repairs": sum(1 for c in cases if c.get("recommended") is True),
        "inconsistent_flags": inconsistent_flags,
        "proposed_config_files_missing": config_files_missing,
        "proposed_config_files_mismatched": config_files_mismatched,
    }
    return {
        "id": "S5",
        "description": "On 60 cases with unambiguous declared mapping, >=57 verified repairs, zero newly ignored valid pixels and zero incorrect recommended repairs.",
        "threshold": "cases=60, verified>=57, newly_ignored==0, valid_ignored_after==0, incorrect_recommended==0",
        "observed": observed,
        "passed": passed,
    }


def _eval_kills(
    enforcement: dict[str, Any],
    detection: dict[str, Any],
    repairs: dict[str, Any],
    label_reduction: dict[str, Any],
    coverage: dict[str, Any],
    discrimination: dict[str, Any],
) -> list[dict[str, Any]]:
    # K1: declaration required; no inference
    probes = enforcement.get("probes", [])
    probes_passed_derived = sum(
        1 for p in probes if p.get("passed") is True and p.get("refused") is True
    )
    infer_symbols = enforcement.get("inferred_mapping_api_symbols", [])
    signatures = enforcement.get("signature_requires_declaration", {})
    missing_declaration_records = 0
    for rec in detection.get("records", []):
        if not rec.get("declaration_name"):
            missing_declaration_records += 1
    for case in repairs.get("cases", []):
        if not case.get("declaration_name"):
            missing_declaration_records += 1
    for case in label_reduction.get("cases", {}).values():
        if not case.get("declaration_name"):
            missing_declaration_records += 1
    for convention in coverage.get("conventions", []):
        if not convention.get("classes"):
            missing_declaration_records += 1
    derived_inferred = (len(probes) - probes_passed_derived) + len(infer_symbols) + missing_declaration_records
    reported_inferred = int(enforcement.get("inferred_mappings", 0))
    k1_observed = {
        "probes_total": len(probes),
        "probes_passed": probes_passed_derived,
        "all_probes_refused": bool(len(probes) > 0 and probes_passed_derived == len(probes)),
        "inferred_mapping_api_symbols": sorted(infer_symbols),
        "signature_requires_declaration": signatures,
        "all_signatures_require_declaration": bool(signatures and all(signatures.values())),
        "records_missing_declaration": missing_declaration_records,
        "derived_inferred_mappings": derived_inferred,
        "reported_inferred_mappings": reported_inferred,
    }
    k1_triggered = bool(
        len(probes) == 0
        or probes_passed_derived != len(probes)
        or len(infer_symbols) > 0
        or not (signatures and all(signatures.values()))
        or missing_declaration_records > 0
        or derived_inferred > 0
        or reported_inferred > 0
    )

    # K2: not just out-of-range detection
    unsafe = [r for r in detection.get("records", []) if r.get("oracle_unsafe") is True]
    in_range_detected = sum(
        1
        for r in unsafe
        if int(r.get("findings_count", 0)) > 0
        and r.get("detected") is True
        and r.get("processed_in_range") is True
        and r.get("loss_error") is False
    )
    total_detected = sum(
        1 for r in unsafe if int(r.get("findings_count", 0)) > 0 and r.get("detected") is True
    )
    k2_observed = {
        "detected_unsafe_total": total_detected,
        "in_range_silent_detected": in_range_detected,
        "threshold_in_range_silent_detected": 80,
        "only_out_of_range": bool(total_detected > 0 and in_range_detected == 0),
    }
    k2_triggered = bool(in_range_detected < 80)

    # K3: deliberate ignored background vs accidental class deletion
    pairs = discrimination.get("pairs", [])
    pairs_ok = 0
    deliberate_zero = True
    accidental_detected = True
    pipeline_identical_all = True
    for pair in pairs:
        clean = pair.get("clean", {})
        accidental = pair.get("accidental", {})
        clean_codes = clean.get("finding_codes", {})
        clean_count = int(clean.get("findings_count", -1))
        clean_zero = bool(
            clean_count == 0
            and sum(int(v) for v in clean_codes.values()) == 0
            and len(clean.get("deleted_class_names", [])) == 0
        )
        deletion_findings = accidental.get("class_zero_deletion_findings", [])
        deletion_detected = bool(
            accidental.get("class_zero_deletion_detected") is True
            and len(deletion_findings) > 0
            and all(
                f.get("code") == "class_deleted_from_loss"
                and f.get("class_name") == "class_0"
                and f.get("raw_value") == 0
                for f in deletion_findings
            )
            and int(accidental.get("finding_codes", {}).get("class_deleted_from_loss", 0)) >= 1
            and int(accidental.get("findings_count", 0)) > 0
        )
        identical = pair.get("pipeline_identical") is True
        deliberate_zero = deliberate_zero and clean_zero
        accidental_detected = accidental_detected and deletion_detected
        pipeline_identical_all = pipeline_identical_all and identical
        if clean_zero and deletion_detected and identical:
            pairs_ok += 1
    k3_observed = {
        "pairs_total": len(pairs),
        "pairs_distinguished": pairs_ok,
        "deliberate_background_zero_findings": deliberate_zero if pairs else False,
        "accidental_class_zero_deletion_detected": accidental_detected if pairs else False,
        "pipeline_identical_all": pipeline_identical_all if pairs else False,
    }
    k3_triggered = bool(
        len(pairs) == 0
        or pairs_ok != len(pairs)
        or not deliberate_zero
        or not accidental_detected
        or not pipeline_identical_all
    )
    return [
        {
            "id": "K1",
            "description": "Tool infers intended class meaning without declaration.",
            "observed": k1_observed,
            "triggered": k1_triggered,
        },
        {
            "id": "K2",
            "description": "Tool only identifies out-of-range labels.",
            "observed": k2_observed,
            "triggered": k2_triggered,
        },
        {
            "id": "K3",
            "description": "Tool fails to distinguish deliberately ignored background from accidentally deleted class.",
            "observed": k3_observed,
            "triggered": k3_triggered,
        },
    ]


def evaluate_reports(reports_dir: Path, pytest_result: dict[str, Any] | None = None) -> dict[str, Any]:
    coverage = _load_json(reports_dir / "coverage.json")
    label_reduction = _load_json(reports_dir / "label_reduction.json")
    detection = _load_json(reports_dir / "detection.json")
    gradient_oracle = _load_json(reports_dir / "gradient_oracle.json")
    repairs = _load_json(reports_dir / "repairs.json")
    discrimination = _load_json(reports_dir / "discrimination.json")
    enforcement = _load_json(reports_dir / "declaration_enforcement.json")
    pytest_info = pytest_result or {
        "returncode": -1,
        "passed": 0,
        "failed": 0,
        "errors": 0,
        "summary": "pytest tests/label_reduction was not executed",
    }
    criteria = [
        _eval_s1(coverage),
        _eval_s2(label_reduction, pytest_info),
        _eval_s3(detection),
        _eval_s4(gradient_oracle),
        _eval_s5(repairs, reports_dir),
    ]
    kills = _eval_kills(enforcement, detection, repairs, label_reduction, coverage, discrimination)
    all_success = all(c["passed"] for c in criteria)
    kill_triggered = any(k["triggered"] for k in kills)
    return {
        "project": "maskroute",
        "criteria_source": "proposals/batch-09-selected.md (maskroute), copied verbatim to GATE.md before implementation",
        "criteria": criteria,
        "kill_criteria": kills,
        "all_success_passed": bool(all_success),
        "kill_triggered": bool(kill_triggered),
        "gate_passed": bool(all_success and not kill_triggered),
    }


def write_gate_json(
    reports_dir: Path, pytest_result: dict[str, Any] | None = None, output_path: Path | None = None
) -> dict[str, Any]:
    gate = evaluate_reports(reports_dir, pytest_result)
    target = output_path or (reports_dir / "gate.json")
    target.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return gate


if __name__ == "__main__":  # pragma: no cover
    gate = evaluate_reports(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports")
    print(json.dumps({"gate_passed": gate["gate_passed"]}, indent=2))
