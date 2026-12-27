from __future__ import annotations

import pytest

from maskroute.datasets import diagnostic_mask, encode_png, make_custom8_declaration
from maskroute.overlay import render_overlay_html
from maskroute.scenarios import _config
from maskroute.trace import trace_pipeline


def test_overlay_clean_html_is_self_contained_and_deterministic():
    decl = make_custom8_declaration()
    raw = diagnostic_mask(decl, 64)
    trace = trace_pipeline(
        encode_png(raw, "P"),
        decl,
        _config("pillow", use_declared_lut=True, num_classes=8),
    )
    html = render_overlay_html(decl, trace, title="clean overlay")
    again = render_overlay_html(decl, trace, title="clean overlay")
    assert html == again
    assert html.startswith("<!DOCTYPE html>")
    assert "clean overlay" in html
    assert "data:image/png;base64," in html
    assert "Mapping matrix" in html
    assert "No findings: pipeline matches the declaration." in html
    assert "background" in html and "obstacle" in html
    assert "http://" not in html and "https://" not in html
    assert "declared ignored" in html


@pytest.mark.live
def test_overlay_unsafe_html_lists_findings_and_code():
    from maskroute.datasets import make_cityscapes_train_ids_declaration
    from maskroute.scenarios import _reduce_zero_values

    decl = make_cityscapes_train_ids_declaration()
    raw = diagnostic_mask(decl, 64)
    trace = trace_pipeline(
        encode_png(raw, "L"),
        decl,
        _config("numpy", lut=_reduce_zero_values(decl), num_classes=19),
    )
    html = render_overlay_html(decl, trace, title="unsafe overlay")
    assert "class_deleted_from_loss" in html
    assert "class_remapped" in html
    assert "No findings" not in html
    assert html.count("data:image/png;base64,") == 3
