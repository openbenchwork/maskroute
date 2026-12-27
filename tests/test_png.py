from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from maskroute.datasets import (
    built_in_conventions,
    diagnostic_mask,
    encode_png,
    mask_raw_from_pil,
    read_png,
    write_png,
)


@pytest.mark.parametrize("mode", ["P", "L"])
def test_png_roundtrip_preserves_raw_values(tmp_path, mode):
    raw = np.array([[0, 1, 2, 7], [18, 33, 150, 255]], dtype=np.uint8)
    path = write_png(tmp_path / f"m_{mode}.png", raw, mode)
    image, decoded = read_png(path)
    assert image.mode == mode
    assert np.array_equal(decoded, raw.astype(np.int64))


def test_palette_indices_not_converted_through_rgb_luma(tmp_path):
    raw = np.arange(16, dtype=np.uint8).reshape(4, 4)
    path = write_png(tmp_path / "palette.png", raw, "P")
    image, decoded = read_png(path)
    assert image.mode == "P"
    # A naive convert("L") would go through the palette RGB and corrupt indices.
    naive = np.asarray(image.convert("L"), dtype=np.int64)
    assert np.array_equal(decoded, raw.astype(np.int64))
    assert not np.array_equal(naive, raw.astype(np.int64))


@pytest.mark.parametrize("convention", built_in_conventions(), ids=lambda c: c.convention_id)
def test_diagnostic_masks_cover_every_declared_raw_value(convention):
    decl = convention.declaration
    raw = diagnostic_mask(decl, convention.size)
    assert raw.shape == (convention.size, convention.size)
    assert raw.dtype == np.uint8
    present = set(np.unique(raw).tolist())
    assert decl.declared_raw_values.issubset(present)
    assert raw.min() >= 0 and raw.max() <= 255


def test_diagnostic_mask_is_deterministic_and_size_limited():
    decl = built_in_conventions()[-1].declaration
    assert np.array_equal(diagnostic_mask(decl, 64), diagnostic_mask(decl, 64))
    with pytest.raises(ValueError):
        diagnostic_mask(decl, 63)
    # 8-class custom has 9 declared values; a 16px mask has only 4 tiles.
    with pytest.raises(ValueError):
        diagnostic_mask(decl, 16)


def test_png_encoding_validation_and_unsupported_modes():
    with pytest.raises(ValueError):
        encode_png(np.zeros((4, 4), dtype=np.float32), "L")
    with pytest.raises(ValueError):
        encode_png(np.zeros((4,), dtype=np.uint8), "L")
    with pytest.raises(ValueError):
        encode_png(np.array([[0, 256]], dtype=np.int64), "L")
    with pytest.raises(ValueError):
        encode_png(np.zeros((4, 4), dtype=np.uint8), "RGB")
    rgb = Image.new("RGB", (4, 4))
    with pytest.raises(ValueError):
        mask_raw_from_pil(rgb)
