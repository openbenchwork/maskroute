#!/usr/bin/env python3
"""Matched deliberate-ignore vs accidental-deletion pairs for kill criterion K3."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from _common import write_report  # noqa: E402

from maskroute.adapters import ADAPTERS  # noqa: E402
from maskroute.datasets import TILE, encode_png  # noqa: E402
from maskroute.declarations import ClassSpec, Declaration  # noqa: E402
from maskroute.scenarios import _config, _reduce_zero_values  # noqa: E402
from maskroute.trace import trace_pipeline  # noqa: E402


def probe_mask(size: int = 64) -> np.ndarray:
    """64x64 mask with raw values 0..8 in 8x8 tiles, repeating deterministically."""
    grid = size // TILE
    out = np.zeros((size, size), dtype=np.uint8)
    for index in range(grid * grid):
        row, col = divmod(index, grid)
        out[row * TILE : (row + 1) * TILE, col * TILE : (col + 1) * TILE] = index % 9
    return out


def declarations() -> tuple[Declaration, Declaration]:
    names = [f"class_{i}" for i in range(8)]
    clean = Declaration(
        name="probe_deliberate_background_ignored",
        classes=tuple(
            ClassSpec(name=name, raw_value=i + 1, target_id=i, eval_id=i) for i, name in enumerate(names)
        ),
        ignored_raw=(0,),
        ignore_index=255,
    )
    accidental = Declaration(
        name="probe_accidental_deleted_class0",
        classes=tuple(
            ClassSpec(name=name, raw_value=i, target_id=i, eval_id=i) for i, name in enumerate(names)
        ),
        ignored_raw=(8,),
        ignore_index=255,
    )
    return clean, accidental


def _pair_config(adapter: str, declaration: Declaration) -> dict:
    if adapter == "hf_segformer":
        return _config(adapter, do_reduce_labels=True, num_classes=8)
    return _config(adapter, lut=_reduce_zero_values(declaration), num_classes=8)


def main() -> int:
    clean_decl, accidental_decl = declarations()
    raw = probe_mask(64)
    pairs = []
    for adapter in ADAPTERS:
        for png_mode in ("L", "P"):
            image = encode_png(raw, png_mode)
            clean_cfg = _pair_config(adapter, clean_decl)
            accidental_cfg = _pair_config(adapter, accidental_decl)
            clean_trace = trace_pipeline(image, clean_decl, clean_cfg)
            accidental_trace = trace_pipeline(image, accidental_decl, accidental_cfg)
            clean_hash = hashlib.sha256(clean_trace.arrays["processed"].astype(np.int64).tobytes()).hexdigest()
            accidental_hash = hashlib.sha256(
                accidental_trace.arrays["processed"].astype(np.int64).tobytes()
            ).hexdigest()
            pipeline_identical = bool(
                clean_hash == accidental_hash
                and clean_cfg == accidental_cfg
                and np.array_equal(clean_trace.arrays["raw_at_output"], accidental_trace.arrays["raw_at_output"])
            )
            clean_codes: dict[str, int] = {}
            for finding in clean_trace.findings:
                clean_codes[finding["code"]] = clean_codes.get(finding["code"], 0) + 1
            accidental_codes: dict[str, int] = {}
            for finding in accidental_trace.findings:
                accidental_codes[finding["code"]] = accidental_codes.get(finding["code"], 0) + 1
            class_zero_deletions = [
                finding
                for finding in accidental_trace.findings
                if finding["code"] == "class_deleted_from_loss"
                and finding.get("class_name") == "class_0"
                and finding.get("raw_value") == 0
            ]
            ignored_leaks = [
                finding
                for finding in accidental_trace.findings
                if finding["code"] == "ignored_raw_supervised" and finding.get("raw_value") == 8
            ]
            clean_deleted = [
                finding
                for finding in clean_trace.findings
                if finding["code"] == "class_deleted_from_loss"
            ]
            pair = {
                "pair_id": f"discrimination__{adapter}__{png_mode}",
                "adapter": adapter,
                "png_mode": png_mode,
                "raw_mask_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
                "processed_sha256_clean": clean_hash,
                "processed_sha256_accidental": accidental_hash,
                "pipeline_identical": pipeline_identical,
                "clean_declaration": clean_decl.to_dict(),
                "accidental_declaration": accidental_decl.to_dict(),
                "clean": {
                    "declaration_name": clean_decl.name,
                    "findings_count": len(clean_trace.findings),
                    "finding_codes": dict(sorted(clean_codes.items())),
                    "deleted_class_names": sorted({f.get("class_name") for f in clean_deleted}),
                    "clean": len(clean_trace.findings) == 0,
                },
                "accidental": {
                    "declaration_name": accidental_decl.name,
                    "findings_count": len(accidental_trace.findings),
                    "finding_codes": dict(sorted(accidental_codes.items())),
                    "class_zero_deletion_findings": class_zero_deletions,
                    "class_zero_deletion_detected": len(class_zero_deletions) > 0,
                    "ignored_raw_supervised_findings": ignored_leaks,
                    "ignored_background_leak_detected": len(ignored_leaks) > 0,
                },
            }
            pair["pair_ok"] = bool(
                pipeline_identical
                and pair["clean"]["findings_count"] == 0
                and pair["accidental"]["class_zero_deletion_detected"]
            )
            pairs.append(pair)
    all_ok = all(p["pair_ok"] for p in pairs)
    report = {
        "method": (
            "Same raw mask (values 0..8), same preprocessing callable/config and same loss/eval config; "
            "only the explicit declaration differs: clean declares raw 0 ignored (deliberate background), "
            "accidental declares raw 0 as class_0 with target 0 (deleted by reduction)."
        ),
        "pairs_total": len(pairs),
        "pairs_ok": sum(1 for p in pairs if p["pair_ok"]),
        "all_pairs_ok": all_ok,
        "deliberate_background_zero_findings": all(p["clean"]["findings_count"] == 0 for p in pairs),
        "accidental_class_zero_deletion_detected": all(
            p["accidental"]["class_zero_deletion_detected"] for p in pairs
        ),
        "pipeline_identical_all": all(p["pipeline_identical"] for p in pairs),
        "distinction_ok": all_ok,
        "pairs": pairs,
    }
    write_report("discrimination.json", report)
    print({k: report[k] for k in ("pairs_total", "pairs_ok", "all_pairs_ok", "deliberate_background_zero_findings", "accidental_class_zero_deletion_detected")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
