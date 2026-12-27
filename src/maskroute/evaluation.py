"""Simple confusion-matrix evaluation adapter with explicit ignore and label mapping."""

from __future__ import annotations

from typing import Any

import numpy as np

from .adapters import ConfigError


def _as_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} must be an integer, got {value!r}")
    return value


def normalize_eval_config(evaluation: Any) -> dict[str, Any]:
    if not isinstance(evaluation, dict):
        raise ConfigError("config.eval must be an object")
    allowed = {"num_classes", "ignore_index", "label_map"}
    unknown = set(evaluation) - allowed
    if unknown:
        raise ConfigError(f"unknown eval option(s): {sorted(unknown)}")
    num_classes = _as_int(evaluation.get("num_classes"), "eval.num_classes")
    if num_classes <= 0:
        raise ConfigError("eval.num_classes must be positive")
    ignore_index = _as_int(evaluation.get("ignore_index"), "eval.ignore_index")
    raw_map = evaluation.get("label_map")
    label_map: dict[int, int] | None = None
    if raw_map is not None:
        if not isinstance(raw_map, dict):
            raise ConfigError("eval.label_map must be an object mapping processed ids to eval ids")
        label_map = {}
        for key, value in raw_map.items():
            if isinstance(key, str):
                try:
                    source = int(key)
                except ValueError as exc:
                    raise ConfigError(f"invalid eval.label_map key {key!r}") from exc
            else:
                source = _as_int(key, "eval.label_map key")
            label_map[source] = _as_int(value, f"eval.label_map value for {source}")
    return {"num_classes": num_classes, "ignore_index": ignore_index, "label_map": label_map}


class ConfusionMatrixAdapter:
    """Accumulates a KxK target/prediction confusion matrix over nonignored pixels."""

    def __init__(self, num_classes: int, ignore_index: int = 255, label_map: dict[int, int] | None = None):
        self.num_classes = _as_int(num_classes, "num_classes")
        if self.num_classes <= 0:
            raise ConfigError("num_classes must be positive")
        self.ignore_index = _as_int(ignore_index, "ignore_index")
        self.label_map = dict(label_map) if label_map else {}
        self._matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def assign(self, targets: np.ndarray) -> np.ndarray:
        """Map processed target ids to eval classes.

        Returns -1 for the configured ignore sentinel and -2 for any other value
        outside [0, num_classes) (including entries mapped to a negative id).
        """
        arr = np.asarray(targets, dtype=np.int64)
        mapped = arr.copy()
        for source, dest in self.label_map.items():
            mapped[arr == source] = dest
        assigned = np.full(mapped.shape, -2, dtype=np.int64)
        ignored_mask = mapped == self.ignore_index
        in_range = (mapped >= 0) & (mapped < self.num_classes) & ~ignored_mask
        assigned[ignored_mask] = -1
        assigned[in_range] = mapped[in_range]
        return assigned

    def update(self, predictions: np.ndarray, targets: np.ndarray) -> ConfusionMatrixAdapter:
        preds = np.asarray(predictions, dtype=np.int64)
        assigned = self.assign(targets)
        if preds.shape != assigned.shape:
            raise ValueError(f"predictions shape {preds.shape} does not match targets shape {assigned.shape}")
        valid = assigned >= 0
        if np.any(valid):
            valid_preds = preds[valid]
            if np.any((valid_preds < 0) | (valid_preds >= self.num_classes)):
                raise ValueError("predictions contain classes outside 0..num_classes-1")
            indices = assigned[valid] * self.num_classes + valid_preds
            counts = np.bincount(indices, minlength=self.num_classes * self.num_classes)
            self._matrix += counts.reshape(self.num_classes, self.num_classes)
        return self

    def matrix(self) -> np.ndarray:
        return self._matrix.copy()

    def reset(self) -> None:
        self._matrix = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def total_valid(self) -> int:
        return int(self._matrix.sum())

    @classmethod
    def from_config(cls, evaluation: dict[str, Any]) -> ConfusionMatrixAdapter:
        norm = normalize_eval_config(evaluation)
        return cls(norm["num_classes"], norm["ignore_index"], norm["label_map"])


def evaluate_perfect(processed: np.ndarray, evaluation: dict[str, Any]) -> dict[str, Any]:
    """Run the confusion-matrix adapter with perfect predictions to expose counted eval classes."""
    adapter = ConfusionMatrixAdapter.from_config(evaluation)
    assigned = adapter.assign(processed)
    valid = assigned >= 0
    preds = np.where(valid, assigned, 0)
    adapter.update(preds, processed)
    matrix = adapter.matrix()
    return {
        "assigned": assigned,
        "matrix": matrix,
        "diag_counts": [int(matrix[i, i]) for i in range(matrix.shape[0])],
        "total_valid": adapter.total_valid(),
    }
