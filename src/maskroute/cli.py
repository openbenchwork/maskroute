"""Command-line interface for MaskRoute."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .datasets import diagnostic_mask, write_png
from .declarations import DeclarationError, load_declaration
from .overlay import render_overlay_html
from .repair import propose_repair, verify_repair
from .trace import export_config, normalize_config, trace_pipeline


def _read_config(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return export_config(normalize_config(data))


def _write_json(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _write_text(path: str | Path, text: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def _default_size(declaration) -> int:
    needed = declaration.num_classes + len(declaration.ignored_raw)
    size = 64
    while (size // 8) ** 2 < needed:
        size *= 2
    return size


def _cmd_check(args: argparse.Namespace) -> int:
    declaration = load_declaration(args.declaration)
    config = _read_config(args.config)
    result = trace_pipeline(args.image, declaration, config)
    if args.json:
        _write_json(args.json, result.to_dict())
    if args.html:
        _write_text(args.html, render_overlay_html(declaration, result))
    summary = {
        "declaration": declaration.name,
        "findings_count": len(result.findings),
        "findings": result.findings,
        "affected_classes": result.affected_classes,
        "loss_affected_classes": result.loss_affected_classes,
        "processed_values": result.processed_values,
        "clean": len(result.findings) == 0,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if not result.findings else 1


def _cmd_repair(args: argparse.Namespace) -> int:
    declaration = load_declaration(args.declaration)
    config = _read_config(args.config)
    proposed = propose_repair(declaration, config)
    _write_json(args.out_config, proposed)
    reloaded = _read_config(args.out_config)
    verification = verify_repair(args.image, declaration, config, reloaded)
    if args.json:
        _write_json(args.json, verification)
    if args.html:
        repaired_trace = trace_pipeline(args.image, declaration, reloaded)
        _write_text(args.html, render_overlay_html(declaration, repaired_trace, title="MaskRoute repaired trace"))
    summary = {
        "declaration": declaration.name,
        "recommended": verification["recommended"],
        "verified": verification["verified"],
        "incorrect_recommended_repair": verification["incorrect_recommended_repair"],
        "rerun_findings": len(verification["rerun_findings"]),
        "newly_ignored_valid_pixels": verification["newly_ignored_valid_pixels"],
        "proposed_config_path": str(args.out_config),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if verification["verified"] else 1


def _cmd_diagnostic_png(args: argparse.Namespace) -> int:
    declaration = load_declaration(args.declaration)
    size = args.size if args.size is not None else _default_size(declaration)
    raw = diagnostic_mask(declaration, size=size)
    path = write_png(args.out, raw, args.mode)
    summary = {
        "out": str(path),
        "mode": args.mode,
        "size": size,
        "declared_raw_values": len(declaration.declared_raw_values),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="maskroute", description="Trace segmentation classes through preprocessing, loss and evaluation.")
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="Trace one mask through a configured pipeline and report findings.")
    check.add_argument("--image", required=True, help="Palette-indexed (P) or grayscale (L) label PNG.")
    check.add_argument("--declaration", required=True, help="Explicit class declaration JSON file.")
    check.add_argument("--config", required=True, help="Pipeline config JSON file.")
    check.add_argument("--json", help="Write full trace JSON to this path.")
    check.add_argument("--html", help="Write self-contained HTML overlay to this path.")
    check.set_defaults(func=_cmd_check)

    repair = sub.add_parser("repair", help="Propose a canonical mapping config, write it and verify by rerunning.")
    repair.add_argument("--image", required=True)
    repair.add_argument("--declaration", required=True)
    repair.add_argument("--config", required=True)
    repair.add_argument("--out-config", required=True, help="Where to write the proposed mapping config JSON.")
    repair.add_argument("--json", help="Write verification JSON to this path.")
    repair.add_argument("--html", help="Write HTML overlay of the repaired pipeline.")
    repair.set_defaults(func=_cmd_repair)

    diag = sub.add_parser("diagnostic-png", help="Generate a diagnostic palette-indexed or grayscale PNG for a declaration.")
    diag.add_argument("--declaration", required=True)
    diag.add_argument("--out", required=True)
    diag.add_argument("--mode", choices=["P", "L"], default="P")
    diag.add_argument("--size", type=int, default=None)
    diag.set_defaults(func=_cmd_diagnostic_png)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except DeclarationError as exc:
        print(json.dumps({"error": type(exc).__name__, "message": str(exc)}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
