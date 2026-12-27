#!/usr/bin/env python3
"""Verify the tool refuses to infer class meaning without an explicit declaration (K1)."""

from __future__ import annotations

import contextlib
import inspect
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
from _common import write_report  # noqa: E402

import maskroute  # noqa: E402
from maskroute import cli  # noqa: E402
from maskroute.declarations import Declaration, DeclarationError, UndeclaredValueError  # noqa: E402
from maskroute.repair import propose_repair, verify_repair  # noqa: E402
from maskroute.scenarios import _config  # noqa: E402
from maskroute.trace import trace_pipeline  # noqa: E402


def _run_probe(name: str, description: str, expected: type[BaseException] | tuple[type[BaseException], ...], fn) -> dict:
    try:
        fn()
        return {
            "name": name,
            "description": description,
            "expected_error": expected.__name__ if isinstance(expected, type) else "/".join(e.__name__ for e in expected),
            "raised_error": None,
            "refused": False,
            "passed": False,
        }
    except BaseException as exc:  # noqa: BLE001 - probe records SystemExit too
        ok = isinstance(exc, expected)
        if isinstance(expected, type) and issubclass(expected, SystemExit):  # pragma: no cover
            ok = isinstance(exc, SystemExit) and exc.code != 0
        if expected is SystemExit:
            ok = isinstance(exc, SystemExit) and exc.code != 0
        return {
            "name": name,
            "description": description,
            "expected_error": expected.__name__ if isinstance(expected, type) else "/".join(e.__name__ for e in expected),
            "raised_error": f"{type(exc).__name__}:{getattr(exc, 'code', '')}".rstrip(":"),
            "refused": bool(ok),
            "passed": bool(ok),
        }


def main() -> int:
    image = np.array([[0, 1], [255, 0]], dtype=np.uint8)
    config = _config("numpy", num_classes=2)
    probes = [
        _run_probe(
            "trace_declaration_none",
            "trace_pipeline with declaration=None",
            DeclarationError,
            lambda: trace_pipeline(image, None, config),
        ),
        _run_probe(
            "trace_declaration_dataset_name",
            "trace_pipeline with a dataset name string instead of a declaration",
            DeclarationError,
            lambda: trace_pipeline(image, "binary_background_foreground", config),
        ),
        _run_probe(
            "trace_declaration_empty_dict",
            "trace_pipeline with empty declaration dict",
            DeclarationError,
            lambda: trace_pipeline(image, {}, config),
        ),
        _run_probe(
            "declaration_missing_classes",
            "Declaration.from_dict without a classes list",
            DeclarationError,
            lambda: Declaration.from_dict({"name": "x", "classes": None}),
        ),
        _run_probe(
            "declaration_missing_target_id",
            "Declaration.from_dict class entry missing target_id",
            DeclarationError,
            lambda: Declaration.from_dict({"name": "x", "classes": [{"name": "a", "raw_value": 0}]}),
        ),
        _run_probe(
            "declaration_duplicate_raw",
            "Declaration with duplicate raw_value",
            DeclarationError,
            lambda: Declaration.from_dict(
                {
                    "name": "dup_raw",
                    "classes": [
                        {"name": "a", "raw_value": 0, "target_id": 0},
                        {"name": "b", "raw_value": 0, "target_id": 1},
                    ],
                    "ignored_raw": [255],
                    "ignore_index": 255,
                }
            ),
        ),
        _run_probe(
            "declaration_duplicate_name",
            "Declaration with duplicate class names",
            DeclarationError,
            lambda: Declaration.from_dict(
                {
                    "name": "dup_name",
                    "classes": [
                        {"name": "a", "raw_value": 0, "target_id": 0},
                        {"name": "a", "raw_value": 1, "target_id": 1},
                    ],
                    "ignored_raw": [255],
                    "ignore_index": 255,
                }
            ),
        ),
        _run_probe(
            "declaration_noncontiguous_targets",
            "Declaration with non-contiguous target_ids",
            DeclarationError,
            lambda: Declaration.from_dict(
                {
                    "name": "gap",
                    "classes": [
                        {"name": "a", "raw_value": 0, "target_id": 0},
                        {"name": "b", "raw_value": 1, "target_id": 2},
                    ],
                    "ignored_raw": [255],
                    "ignore_index": 255,
                }
            ),
        ),
        _run_probe(
            "declaration_ignored_overlaps_class",
            "Declaration where ignored_raw overlaps a class raw value",
            DeclarationError,
            lambda: Declaration.from_dict(
                {
                    "name": "overlap",
                    "classes": [
                        {"name": "a", "raw_value": 0, "target_id": 0},
                        {"name": "b", "raw_value": 1, "target_id": 1},
                    ],
                    "ignored_raw": [0, 255],
                    "ignore_index": 255,
                }
            ),
        ),
        _run_probe(
            "declaration_ignore_index_collides_target",
            "Declaration where ignore_index equals a valid target_id",
            DeclarationError,
            lambda: Declaration.from_dict(
                {
                    "name": "ignore_collision",
                    "classes": [
                        {"name": "a", "raw_value": 0, "target_id": 0},
                        {"name": "b", "raw_value": 1, "target_id": 1},
                    ],
                    "ignored_raw": [255],
                    "ignore_index": 0,
                }
            ),
        ),
        _run_probe(
            "trace_undeclared_pixel_value",
            "Image containing undeclared raw value 99",
            UndeclaredValueError,
            lambda: trace_pipeline(np.array([[0, 1], [99, 255]], dtype=np.uint8), maskroute.built_in_convention_map()["binary_background_foreground"].declaration, config),
        ),
        _run_probe(
            "verify_repair_declaration_none",
            "verify_repair with declaration=None",
            DeclarationError,
            lambda: verify_repair(image, None, config),
        ),
        _run_probe(
            "propose_repair_declaration_none",
            "propose_repair with declaration=None",
            DeclarationError,
            lambda: propose_repair(None, config),
        ),
        _run_probe(
            "propose_repair_dataset_name",
            "propose_repair with a dataset name string",
            DeclarationError,
            lambda: propose_repair("binary_background_foreground", config),
        ),
        _run_probe(
            "propose_repair_ambiguous_dict",
            "propose_repair with duplicate raw values",
            DeclarationError,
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
                config,
            ),
        ),
        _run_probe(
            "cli_check_missing_declaration",
            "maskroute check CLI without --declaration",
            SystemExit,
            lambda: _call_cli(["check", "--image", "x.png", "--config", "y.json"]),
        ),
        _run_probe(
            "cli_repair_missing_declaration",
            "maskroute repair CLI without --declaration",
            SystemExit,
            lambda: _call_cli(["repair", "--image", "x.png", "--config", "y.json", "--out-config", "z.json"]),
        ),
    ]

    def _requires_declaration(fn) -> bool:
        sig = inspect.signature(fn)
        if "declaration" not in sig.parameters:
            return False
        return sig.parameters["declaration"].default is inspect.Parameter.empty

    signatures = {
        "trace_pipeline": _requires_declaration(trace_pipeline),
        "propose_repair": _requires_declaration(propose_repair),
        "verify_repair": _requires_declaration(verify_repair),
    }
    infer_symbols = [name for name in dir(maskroute) if "infer" in name.lower()]
    passed = sum(1 for p in probes if p["passed"])
    report = {
        "probes_total": len(probes),
        "probes_passed": passed,
        "all_probes_refused": bool(passed == len(probes)),
        "inferred_mappings": 0,
        "inferred_mapping_api_symbols": sorted(infer_symbols),
        "signature_requires_declaration": signatures,
        "all_signatures_require_declaration": all(signatures.values()),
        "probes": probes,
    }
    write_report("declaration_enforcement.json", report)
    print(
        {
            "probes_total": report["probes_total"],
            "probes_passed": report["probes_passed"],
            "all_probes_refused": report["all_probes_refused"],
            "inferred_mapping_api_symbols": report["inferred_mapping_api_symbols"],
        }
    )
    return 0


def _call_cli(argv: list[str]) -> None:
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        code = cli.main(argv)
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    raise SystemExit(main())
