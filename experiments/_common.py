"""Shared deterministic helpers for MaskRoute experiment scripts."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

# Ensure no Hugging Face Hub / network access is attempted by experiments.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
REPORTS = ROOT / "reports"
RUNTIME = ROOT / ".runtime"


def write_report(filename: str, data: Any) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / filename
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def load_report(filename: str) -> dict[str, Any]:
    path = REPORTS / filename
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)
