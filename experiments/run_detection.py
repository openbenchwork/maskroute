#!/usr/bin/env python3
"""Run 160 unsafe configurations (5 mechanisms) + 80 clean controls for S3."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import write_report  # noqa: E402

from maskroute.datasets import diagnostic_mask, encode_png  # noqa: E402
from maskroute.overlay import render_overlay_html  # noqa: E402
from maskroute.scenarios import clean_case_specs, unsafe_case_specs  # noqa: E402
from maskroute.trace import trace_pipeline  # noqa: E402

OVERLAY_CASE_ID = "unsafe__inappropriate_reduction__v0__hf_segformer__P"


def _record(spec, result) -> dict:
    codes: dict[str, int] = {}
    for finding in result.findings:
        codes[finding["code"]] = codes.get(finding["code"], 0) + 1
    record = spec.to_metadata()
    record.update(
        {
            "config": result.config,
            "findings_count": len(result.findings),
            "finding_codes": dict(sorted(codes.items())),
            "sample_findings": result.findings[:5],
            "detected": bool(len(result.findings) > 0),
            "processed_values": result.processed_values,
            "processed_values_count": len(result.processed_values),
            "processed_in_range": bool(result.processed_in_range),
            "loss_error": bool(result.loss_error),
            "loss_affected_classes_count": len(result.loss_affected_classes),
            "loss_affected_classes_sample": result.loss_affected_classes[:8],
        }
    )
    return record


def main() -> int:
    records = []
    overlay_payload = None
    for spec in unsafe_case_specs() + clean_case_specs():
        raw = diagnostic_mask(spec.declaration, spec.mask_size)
        image = encode_png(raw, spec.png_mode)
        result = trace_pipeline(image, spec.declaration, spec.config)
        records.append(_record(spec, result))
        if spec.case_id == OVERLAY_CASE_ID:
            overlay_payload = render_overlay_html(
                spec.declaration,
                result,
                title=f"MaskRoute unsafe overlay — {spec.case_id}",
            )
    unsafe = [r for r in records if r["oracle_unsafe"]]
    clean = [r for r in records if r["oracle_clean"]]
    per_mechanism: dict[str, dict[str, int]] = {}
    for rec in unsafe:
        bucket = per_mechanism.setdefault(rec["mechanism"], {"total": 0, "detected": 0, "in_range_silent_detected": 0})
        bucket["total"] += 1
        bucket["detected"] += int(rec["detected"])
        if rec["detected"] and rec["processed_in_range"] and not rec["loss_error"]:
            bucket["in_range_silent_detected"] += 1
    in_range_silent = sum(
        1 for r in unsafe if r["detected"] and r["processed_in_range"] and not r["loss_error"]
    )
    report = {
        "oracle": {
            "unsafe_total": len(unsafe),
            "clean_total": len(clean),
            "mechanisms": sorted(per_mechanism),
        },
        "records": records,
        "summary": {
            "unsafe_total": len(unsafe),
            "clean_total": len(clean),
            "detections": sum(1 for r in unsafe if r["detected"]),
            "false_positives": sum(1 for r in clean if r["detected"]),
            "in_range_silent_detected": in_range_silent,
            "per_mechanism": dict(sorted(per_mechanism.items())),
            "by_adapter": {
                adapter: sum(1 for r in unsafe if r["adapter"] == adapter and r["detected"])
                for adapter in sorted({r["adapter"] for r in unsafe})
            },
            "by_png_mode": {
                mode: sum(1 for r in unsafe if r["png_mode"] == mode and r["detected"])
                for mode in sorted({r["png_mode"] for r in unsafe})
            },
        },
    }
    write_report("detection.json", report)
    if overlay_payload is not None:
        overlay_dir = Path(__file__).resolve().parents[1] / "reports" / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        (overlay_dir / "unsafe_inappropriate_reduction.html").write_text(overlay_payload, encoding="utf-8")
    print(report["summary"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
