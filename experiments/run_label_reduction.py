#!/usr/bin/env python3
"""Generate real HF SegFormer + PyTorch CE label-reduction evidence (S2)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import write_report  # noqa: E402

from maskroute.label_reduction import run_all_cases  # noqa: E402


def main() -> int:
    report = run_all_cases()
    write_report("label_reduction.json", report)
    summary = {
        name: {
            "match": case["predicted_equals_observed"],
            "class_zero_deleted": case["class_zero_deleted"],
            "affected_count": len(case["predicted_affected_classes"]),
        }
        for name, case in report["cases"].items()
    }
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
