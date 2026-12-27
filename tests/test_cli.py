from __future__ import annotations

import contextlib
import io
import json

import pytest
from PIL import Image

from maskroute import cli
from maskroute.datasets import make_cityscapes_train_ids_declaration
from maskroute.declarations import save_declaration
from maskroute.scenarios import _config, _reduce_zero_values
from maskroute.trace import normalize_config


def _run_cli(argv):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(argv)
    return code, out.getvalue(), err.getvalue()


def test_cli_missing_declaration_is_rejected_by_parser():
    with pytest.raises(SystemExit) as excinfo:
        with contextlib.redirect_stderr(io.StringIO()):
            cli.main(["check", "--image", "x.png", "--config", "y.json"])
    assert excinfo.value.code != 0


@pytest.mark.live
def test_cli_diagnostic_png_check_and_html_roundtrip(tmp_path):
    decl = make_cityscapes_train_ids_declaration()
    decl_path = tmp_path / "decl.json"
    save_declaration(decl, decl_path)
    image_path = tmp_path / "diag.png"
    code, out, _ = _run_cli(["diagnostic-png", "--declaration", str(decl_path), "--out", str(image_path), "--mode", "P"])
    assert code == 0
    assert json.loads(out)["mode"] == "P"
    assert Image.open(image_path).mode == "P"

    clean_cfg = tmp_path / "clean.json"
    clean_cfg.write_text(json.dumps(_config("numpy", use_declared_lut=True, num_classes=19)), encoding="utf-8")
    json_path = tmp_path / "trace.json"
    html_path = tmp_path / "trace.html"
    code, out, _ = _run_cli(
        [
            "check",
            "--image",
            str(image_path),
            "--declaration",
            str(decl_path),
            "--config",
            str(clean_cfg),
            "--json",
            str(json_path),
            "--html",
            str(html_path),
        ]
    )
    assert code == 0
    summary = json.loads(out)
    assert summary["clean"] is True and summary["findings_count"] == 0
    assert json.loads(json_path.read_text(encoding="utf-8"))["findings"] == []
    assert "MaskRoute trace" in html_path.read_text(encoding="utf-8")

    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text(
        json.dumps(_config("numpy", lut=_reduce_zero_values(decl), num_classes=19)),
        encoding="utf-8",
    )
    code, out, _ = _run_cli(
        ["check", "--image", str(image_path), "--declaration", str(decl_path), "--config", str(bad_cfg)]
    )
    assert code == 1
    bad_summary = json.loads(out)
    assert bad_summary["clean"] is False and bad_summary["findings_count"] > 0


@pytest.mark.live
def test_cli_repair_writes_proposed_config_and_verifies(tmp_path):
    decl = make_cityscapes_train_ids_declaration()
    decl_path = tmp_path / "decl.json"
    save_declaration(decl, decl_path)
    image_path = tmp_path / "diag.png"
    _run_cli(["diagnostic-png", "--declaration", str(decl_path), "--out", str(image_path), "--mode", "L"])
    bad_cfg = tmp_path / "bad.json"
    bad_cfg.write_text(
        json.dumps(_config("pillow", lut=_reduce_zero_values(decl), num_classes=19)),
        encoding="utf-8",
    )
    out_cfg = tmp_path / "proposed.json"
    result_json = tmp_path / "repair.json"
    html_path = tmp_path / "repair.html"
    code, out, _ = _run_cli(
        [
            "repair",
            "--image",
            str(image_path),
            "--declaration",
            str(decl_path),
            "--config",
            str(bad_cfg),
            "--out-config",
            str(out_cfg),
            "--json",
            str(result_json),
            "--html",
            str(html_path),
        ]
    )
    assert code == 0
    summary = json.loads(out)
    assert summary["verified"] is True
    assert summary["rerun_findings"] == 0
    assert summary["newly_ignored_valid_pixels"] == 0
    proposed = normalize_config(json.loads(out_cfg.read_text(encoding="utf-8")))
    assert proposed["preprocess"]["use_declared_lut"] is True
    assert json.loads(result_json.read_text(encoding="utf-8"))["verified"] is True
    assert "repaired trace" in html_path.read_text(encoding="utf-8")


def test_cli_bad_declaration_returns_nonzero(tmp_path):
    bad = tmp_path / "bad_decl.json"
    bad.write_text(json.dumps({"name": "bad", "classes": []}), encoding="utf-8")
    image = tmp_path / "mask.png"
    Image.new("L", (8, 8)).save(image)
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(_config("numpy", num_classes=2)), encoding="utf-8")
    code, _, err = _run_cli(
        ["check", "--image", str(image), "--declaration", str(bad), "--config", str(cfg)]
    )
    assert code == 2
    assert "DeclarationError" in err
