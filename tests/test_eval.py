from __future__ import annotations

import numpy as np
import pytest

from maskroute.adapters import ConfigError
from maskroute.evaluation import ConfusionMatrixAdapter, evaluate_perfect, normalize_eval_config


def test_confusion_matrix_counts_and_ignore_sentinel():
    adapter = ConfusionMatrixAdapter(num_classes=3, ignore_index=255)
    targets = np.array([[0, 0, 1, 1, 2, 255]], dtype=np.int64)
    preds = np.array([[0, 1, 1, 2, 2, 0]], dtype=np.int64)
    adapter.update(preds, targets)
    matrix = adapter.matrix()
    assert matrix.tolist() == [[1, 1, 0], [0, 1, 1], [0, 0, 1]]
    assert adapter.total_valid() == 5
    adapter.reset()
    assert adapter.total_valid() == 0


def test_assign_label_map_drop_swap_and_out_of_range():
    adapter = ConfusionMatrixAdapter(num_classes=4, ignore_index=255, label_map={1: 3, 2: -1})
    assigned = adapter.assign(np.array([[0, 1, 2, 3, 255, 9]], dtype=np.int64))
    assert assigned.tolist() == [[0, 3, -2, 3, -1, -2]]


def test_eval_perfect_counts_only_assigned_classes():
    evaluation = {"num_classes": 2, "ignore_index": 255, "label_map": None}
    result = evaluate_perfect(np.array([[0, 0, 1, 255]], dtype=np.int64), evaluation)
    assert result["diag_counts"] == [2, 1]
    assert result["total_valid"] == 3
    assert result["assigned"].tolist() == [[0, 0, 1, -1]]


def test_eval_config_validation_rejects_bad_shapes_and_options():
    with pytest.raises(ConfigError):
        normalize_eval_config({"num_classes": 0, "ignore_index": 255})
    with pytest.raises(ConfigError):
        normalize_eval_config({"num_classes": True, "ignore_index": 255})
    with pytest.raises(ConfigError):
        normalize_eval_config({"num_classes": 2, "ignore_index": 255, "bogus": 1})
    with pytest.raises(ConfigError):
        normalize_eval_config({"num_classes": 2, "ignore_index": 255, "label_map": []})
    adapter = ConfusionMatrixAdapter(num_classes=2)
    with pytest.raises(ValueError):
        adapter.update(np.array([[0, 2]], dtype=np.int64), np.array([[0, 1]], dtype=np.int64))
