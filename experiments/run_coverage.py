#!/usr/bin/env python3
"""Verify S1 label-convention and PNG-mode coverage with real adapters."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import torchvision  # noqa: E402
from _common import RUNTIME, write_report  # noqa: E402

from maskroute.adapters import ADAPTERS  # noqa: E402
from maskroute.datasets import (  # noqa: E402
    built_in_conventions,
    cityscapes_training_classes,
    diagnostic_mask,
    read_png,
    write_png,
)
from maskroute.overlay import render_overlay_html  # noqa: E402
from maskroute.scenarios import convention_clean_config  # noqa: E402
from maskroute.trace import trace_pipeline  # noqa: E402


def main() -> int:
    conventions_out = []
    overlays_dir = Path(__file__).resolve().parents[1] / "reports" / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    for convention in built_in_conventions():
        declaration = convention.declaration
        raw = diagnostic_mask(declaration, convention.size)
        declared_values = set(declaration.declared_raw_values)
        cases = []
        overlay_written = False
        for adapter in ADAPTERS:
            for png_mode in ("L", "P"):
                rel = f"coverage/{convention.convention_id}_{adapter}_{png_mode}.png"
                png_path = RUNTIME / rel
                write_png(png_path, raw, png_mode)
                image, decoded = read_png(png_path)
                roundtrip = bool(np.array_equal(decoded, raw.astype(np.int64)) and image.mode == png_mode)
                config = convention_clean_config(convention.kind, adapter, declaration.num_classes)
                result = trace_pipeline(png_path, declaration, config)
                mapping_classes = [e for e in result.mapping if e["role"] == "class"]
                all_present = bool(
                    {e["raw_value"] for e in mapping_classes} == {c.raw_value for c in declaration.classes}
                    and all(e["present"] and e["pixels"] > 0 for e in mapping_classes)
                )
                mapped_ok = all(e["processed_values"] == [e["declared_target_id"]] for e in mapping_classes)
                supervised_ok = all(
                    e["loss_supervised_channels"] == [e["declared_target_id"]]
                    and not e["loss_ignored_values"]
                    and not e["loss_error_values"]
                    for e in mapping_classes
                )
                eval_ok = all(
                    e["eval_classes"] == [e["declared_eval_id"]]
                    and e["eval_ignored_pixels"] == 0
                    and e["eval_dropped_pixels"] == 0
                    for e in mapping_classes
                )
                class_pixels = sum(e["pixels"] for e in mapping_classes)
                eval_valid_pixels = int((result.arrays["eval_assigned"] >= 0).sum())
                ignored_pixels_ok = all(
                    e["loss_supervised_channels"] == []
                    and e["eval_classes"] == []
                    and not e["loss_error_values"]
                    for e in result.mapping
                    if e["role"] == "ignored" and e["present"]
                )
                case_clean = len(result.findings) == 0
                cases.append(
                    {
                        "case_id": f"{convention.convention_id}__{adapter}__{png_mode}",
                        "adapter": adapter,
                        "png_mode": png_mode,
                        "image_mode": image.mode,
                        "png_raw_roundtrip": roundtrip,
                        "declared_values_present": bool(declared_values.issubset(set(np.unique(decoded).tolist()))),
                        "all_classes_present": all_present,
                        "all_classes_mapped_correct": bool(mapped_ok),
                        "all_classes_supervised_correct": bool(supervised_ok),
                        "all_classes_eval_correct": bool(eval_ok),
                        "ignored_regions_suppressed": bool(ignored_pixels_ok),
                        "class_pixels": int(class_pixels),
                        "eval_valid_pixels": int(eval_valid_pixels),
                        "findings_count": len(result.findings),
                        "clean": bool(case_clean),
                        "processed_values_count": len(result.processed_values),
                        "loss_error": bool(result.loss_error),
                    }
                )
                if adapter == "hf_segformer" and png_mode == "P" and not overlay_written:
                    html = render_overlay_html(
                        declaration,
                        result,
                        title=f"MaskRoute coverage overlay — {convention.convention_id} ({adapter}, {png_mode})",
                    )
                    (overlays_dir / f"{convention.convention_id}_clean.html").write_text(html, encoding="utf-8")
                    overlay_written = True
        conventions_out.append(
            {
                "convention_id": convention.convention_id,
                "kind": convention.kind,
                "notes": convention.notes,
                "size": convention.size,
                "num_classes": declaration.num_classes,
                "classes": [c.to_dict(include_eval_default=True) for c in declaration.classes],
                "ignored_raw": [int(v) for v in declaration.ignored_raw],
                "ignore_index": int(declaration.ignore_index),
                "png_modes_tested": sorted({c["png_mode"] for c in cases}),
                "adapters_tested": sorted({c["adapter"] for c in cases}),
                "cases": cases,
                "all_cases_clean": all(c["clean"] for c in cases),
            }
        )

    cs_classes = cityscapes_training_classes()
    cs_metadata = [
        {"name": c.name, "raw_id": int(c.id), "train_id": int(c.train_id), "category": c.category}
        for c in sorted(cs_classes, key=lambda c: c.train_id)
    ]
    metadata_digest = hashlib.sha256(
        "\n".join(f"{c['name']}:{c['raw_id']}:{c['train_id']}" for c in cs_metadata).encode("utf-8")
    ).hexdigest()
    report = {
        "torchvision_version": torchvision.__version__,
        "cityscapes_metadata_source": "torchvision.datasets.Cityscapes.classes",
        "cityscapes_training_class_count": len(cs_metadata),
        "cityscapes_training_classes": cs_metadata,
        "cityscapes_metadata_sha256": metadata_digest,
        "conventions": conventions_out,
        "all_conventions_clean": all(c["all_cases_clean"] for c in conventions_out),
        "total_cases": sum(len(c["cases"]) for c in conventions_out),
    }
    write_report("coverage.json", report)
    print(f"wrote coverage.json: {len(conventions_out)} conventions, {report['total_cases']} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
