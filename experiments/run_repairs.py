#!/usr/bin/env python3
"""Propose mapping configs for 60 unambiguous cases, write them and verify reruns (S5)."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import REPORTS, write_report  # noqa: E402

from maskroute.datasets import diagnostic_mask, encode_png  # noqa: E402
from maskroute.declarations import DeclarationError  # noqa: E402
from maskroute.overlay import render_overlay_html  # noqa: E402
from maskroute.repair import propose_repair, verify_repair  # noqa: E402
from maskroute.scenarios import _config, repair_selection_specs  # noqa: E402
from maskroute.trace import export_config, normalize_config, trace_pipeline  # noqa: E402

OVERLAY_CASE_ID = "unsafe__inappropriate_reduction__v0__hf_segformer__P"


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _ambiguous_probes(valid_config: dict) -> list[dict]:
    binary_cfg = _config("numpy", num_classes=2)
    probes = [
        ("propose_none", lambda: propose_repair(None, binary_cfg)),
        ("propose_dataset_name", lambda: propose_repair("binary_background_foreground", binary_cfg)),
        (
            "propose_duplicate_raw",
            lambda: propose_repair(
                {
                    "name": "ambiguous",
                    "classes": [
                        {"name": "a", "raw_value": 0, "target_id": 0},
                        {"name": "b", "raw_value": 0, "target_id": 1},
                    ],
                    "ignored_raw": [255],
                    "ignore_index": 255,
                },
                binary_cfg,
            ),
        ),
        (
            "propose_missing_target",
            lambda: propose_repair(
                {"name": "ambiguous", "classes": [{"name": "a", "raw_value": 0}], "ignored_raw": [], "ignore_index": 255},
                binary_cfg,
            ),
        ),
        (
            "propose_ignore_collision",
            lambda: propose_repair(
                {
                    "name": "ambiguous",
                    "classes": [
                        {"name": "a", "raw_value": 0, "target_id": 0},
                        {"name": "b", "raw_value": 1, "target_id": 1},
                    ],
                    "ignored_raw": [255],
                    "ignore_index": 0,
                },
                binary_cfg,
            ),
        ),
        ("propose_valid_control", lambda: None),
    ]
    results = []
    for name, fn in probes:
        if name == "propose_valid_control":
            continue
        try:
            fn()
            results.append({"name": name, "refused": False, "error_type": None})
        except DeclarationError as exc:
            results.append({"name": name, "refused": True, "error_type": type(exc).__name__})
    return results


def main() -> int:
    specs = repair_selection_specs()
    proposed_dir = REPORTS / "proposed"
    if proposed_dir.exists():
        shutil.rmtree(proposed_dir)
    proposed_dir.mkdir(parents=True, exist_ok=True)
    cases = []
    overlay_written = False
    for index, spec in enumerate(specs):
        raw = diagnostic_mask(spec.declaration, spec.mask_size)
        image = encode_png(raw, spec.png_mode)
        proposal = propose_repair(spec.declaration, spec.config)
        config_path = proposed_dir / f"{spec.case_id}.json"
        _write_json(config_path, proposal)
        reloaded = export_config(normalize_config(json.loads(config_path.read_text(encoding="utf-8"))))
        verification = verify_repair(image, spec.declaration, spec.config, reloaded)
        baseline_codes: dict[str, int] = {}
        for finding in verification["baseline_findings"]:
            baseline_codes[finding["code"]] = baseline_codes.get(finding["code"], 0) + 1
        record = {
            "index": index,
            "case_id": spec.case_id,
            "mechanism": spec.mechanism,
            "variant": spec.variant,
            "dataset": spec.dataset,
            "adapter": spec.adapter,
            "png_mode": spec.png_mode,
            "declaration_name": spec.declaration.name,
            "oracle_unsafe": True,
            "unambiguous_declaration": bool(verification["unambiguous_declaration"]),
            "recommended": bool(verification["recommended"]),
            "proposed_config_path": f"reports/proposed/{spec.case_id}.json",
            "proposed_config": reloaded,
            "baseline_findings_count": len(verification["baseline_findings"]),
            "baseline_finding_codes": dict(sorted(baseline_codes.items())),
            "baseline_loss_affected_classes_count": len(verification["baseline_loss_affected_classes"]),
            "baseline_loss_affected_classes": verification["baseline_loss_affected_classes"],
            "rerun_findings": verification["rerun_findings"],
            "rerun_findings_count": len(verification["rerun_findings"]),
            "valid_pixels_total": int(verification["valid_pixels_total"]),
            "valid_pixels_supervised_before": int(verification["valid_pixels_supervised_before"]),
            "valid_pixels_supervised_after": int(verification["valid_pixels_supervised_after"]),
            "valid_pixels_ignored_after": int(verification["valid_pixels_ignored_after"]),
            "newly_ignored_valid_pixels": int(verification["newly_ignored_valid_pixels"]),
            "newly_unsupervised_or_ignored_valid_pixels": int(
                verification["newly_unsupervised_or_ignored_valid_pixels"]
            ),
            "verified": bool(verification["verified"]),
            "incorrect_recommended_repair": bool(verification["incorrect_recommended_repair"]),
        }
        cases.append(record)
        if spec.case_id == OVERLAY_CASE_ID:
            repaired_trace = trace_pipeline(image, spec.declaration, reloaded)
            html = render_overlay_html(
                spec.declaration,
                repaired_trace,
                title=f"MaskRoute repaired overlay — {spec.case_id}",
            )
            overlay_dir = REPORTS / "overlays"
            overlay_dir.mkdir(parents=True, exist_ok=True)
            (overlay_dir / "repaired_inappropriate_reduction.html").write_text(html, encoding="utf-8")
            overlay_written = True
    ambiguous = _ambiguous_probes(specs[0].config)
    per_mechanism: dict[str, dict[str, int]] = {}
    for case in cases:
        bucket = per_mechanism.setdefault(case["mechanism"], {"total": 0, "verified": 0})
        bucket["total"] += 1
        bucket["verified"] += int(case["verified"])
    report = {
        "cases_total": len(cases),
        "verified_repairs": sum(1 for c in cases if c["verified"]),
        "recommended_repairs": sum(1 for c in cases if c["recommended"]),
        "newly_ignored_valid_pixels_total": sum(c["newly_ignored_valid_pixels"] for c in cases),
        "valid_pixels_ignored_after_total": sum(c["valid_pixels_ignored_after"] for c in cases),
        "incorrect_recommended_repairs": sum(1 for c in cases if c["incorrect_recommended_repair"]),
        "per_mechanism": dict(sorted(per_mechanism.items())),
        "ambiguous_probes": ambiguous,
        "ambiguous_probes_total": len(ambiguous),
        "ambiguous_probes_refused": sum(1 for p in ambiguous if p["refused"]),
        "ambiguous_recommendations": sum(1 for p in ambiguous if not p["refused"]),
        "repair_overlay_written": overlay_written,
        "cases": cases,
    }
    write_report("repairs.json", report)
    print(
        {
            "cases_total": report["cases_total"],
            "verified_repairs": report["verified_repairs"],
            "newly_ignored_valid_pixels_total": report["newly_ignored_valid_pixels_total"],
            "incorrect_recommended_repairs": report["incorrect_recommended_repairs"],
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
