#!/usr/bin/env python3
"""Regenerate all checked-in reports deterministically, then evaluate the gate."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SCRIPTS = (
    "run_coverage.py",
    "run_label_reduction.py",
    "run_detection.py",
    "run_gradient_oracle.py",
    "run_repairs.py",
    "run_discrimination.py",
    "run_declaration_enforcement.py",
    "check_gate.py",
    "write_findings.py",
)


def main() -> int:
    env = dict(os.environ)
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    for script in SCRIPTS:
        print(f"==> {script}", flush=True)
        proc = subprocess.run(
            [sys.executable, str(ROOT / "experiments" / script)],
            cwd=str(ROOT),
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            print(f"{script} exited with {proc.returncode}", file=sys.stderr)
            return proc.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
