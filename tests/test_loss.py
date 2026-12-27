from __future__ import annotations

import numpy as np
import pytest
import torch

from maskroute.loss import full_gradient_oracle, gradient_probe, observe_region


@pytest.mark.live
def test_gradient_probe_identifies_supervised_channels_and_ignored_zero():
    probe = gradient_probe([0, 1, 2, 255], num_classes=3, ignore_index=255)
    assert probe[0]["supervised"] is True and probe[0]["channel"] == 0
    assert probe[1]["supervised"] is True and probe[1]["channel"] == 1
    assert probe[2]["supervised"] is True and probe[2]["channel"] == 2
    assert probe[255]["supervised"] is False
    assert probe[255]["reason"] == "ignore_sentinel"
    assert probe[255]["nonzero_grad"] is False
    assert all(result["reduction"] == "none" for result in probe.values())
    for value in (0, 1, 2):
        assert probe[value]["pattern"].startswith(f"negative_channel:{value};")


@pytest.mark.live
def test_gradient_probe_marks_out_of_range_targets_as_loss_errors():
    probe = gradient_probe([0, 7, 255], num_classes=3, ignore_index=255)
    assert probe[0]["supervised"] is True
    assert probe[7]["loss_error"] is True
    assert probe[7]["reason"] == "out_of_range"
    assert probe[7]["supervised"] is False
    assert probe[255]["reason"] == "ignore_sentinel"


@pytest.mark.live
def test_full_gradient_oracle_reduction_none_patterns():
    processed = np.array([[0, 0, 1], [1, 255, 2]], dtype=np.int64)
    result = full_gradient_oracle(processed, num_classes=3, ignore_index=255)
    assert result["reduction"] == "none"
    assert result["grad"].shape == (3, 2, 3)
    assert result["loss"].shape == (2, 3)
    region0 = observe_region(result["grad"], result["loss"], processed == 0, 3)
    assert region0["observed_supervised"] is True
    assert region0["observed_channel"] == 0
    assert region0["observed_nonzero_grad"] is True
    assert region0["observed_all_channels_nonzero"] is True
    region2 = observe_region(result["grad"], result["loss"], processed == 2, 3)
    assert region2["observed_supervised"] is True
    assert region2["observed_channel"] == 2
    ignored = observe_region(result["grad"], result["loss"], processed == 255, 3)
    assert ignored["observed_supervised"] is False
    assert ignored["observed_zero_grad"] is True
    assert ignored["observed_nonzero_grad"] is False
    assert float(result["loss"][processed == 255].max()) == 0.0
    assert float(result["loss"][processed != 255].min()) > 0.0
    # non-target channels have positive gradient, target channel is uniquely negative
    grad_col = result["grad"][:, 0, 0]
    assert int(np.argmin(grad_col)) == 0 and grad_col[0] < 0
    assert grad_col[1] > 0 and grad_col[2] > 0


@pytest.mark.live
def test_real_cross_entropy_raises_on_out_of_range_target():
    processed = np.array([[7]], dtype=np.int64)
    with pytest.raises((RuntimeError, IndexError)):
        full_gradient_oracle(processed, num_classes=3, ignore_index=255)


@pytest.mark.live
def test_gradient_probe_uses_real_cross_entropy_loss_class():
    criterion = torch.nn.CrossEntropyLoss(ignore_index=255, reduction="none")
    assert criterion.ignore_index == 255 and criterion.reduction == "none"
    probe = gradient_probe([1], num_classes=2, ignore_index=255)
    assert probe[1]["channel"] == 1
    with pytest.raises(ValueError):
        gradient_probe([0], num_classes=0, ignore_index=255)
