#!/usr/bin/env python3
"""Evaluate pre-registered criteria from checked-in reports and emit reports/gate.json."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from maskroute.gate import write_gate_json  # noqa: E402


def run_label_reduction_pytest() -> dict:
    env = dict(os.environ)
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/label_reduction"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=240,
        env=env,
        check=False,
    )
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")

    def _count(pattern: str) -> int:
        match = re.search(pattern, output)
        return int(match.group(1)) if match else 0

    passed = _count(r"(\d+) passed")
    failed = _count(r"(\d+) failed")
    errors = _count(r"(\d+) errors?")
    return {
        "command": "pytest -q tests/label_reduction",
        "returncode": int(proc.returncode),
        "passed": passed,
        "failed": failed,
        "errors": errors,
    }


def main() -> int:
    reports = ROOT / "reports"
    pytest_result = run_label_reduction_pytest()
    gate = write_gate_json(reports, pytest_result)
    summary = {
        "gate_passed": gate["gate_passed"],
        "all_success_passed": gate["all_success_passed"],
        "kill_triggered": gate["kill_triggered"],
        "criteria": {c["id"]: c["passed"] for c in gate["criteria"]},
        "kills": {k["id"]: k["triggered"] for k in gate["kill_criteria"]},
        "pytest_label_reduction": {
            "returncode": pytest_result["returncode"],
            "passed": pytest_result["passed"],
            "failed": pytest_result["failed"],
            "errors": pytest_result["errors"],
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if gate["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
