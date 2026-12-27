"""Real preprocessing adapters: Pillow, NumPy, Torchvision and HF SegformerImageProcessor.

All processor configurations are constructed locally; no pretrained processor
files or model weights are downloaded.  Labels remain single-channel integer
targets throughout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from .declarations import Declaration, canonical_lut, validate_declaration

ADAPTERS = ("pillow", "numpy", "torchvision", "hf_segformer")

_HF_PROCESSOR_CACHE: dict[tuple[bool, tuple[int, int] | None], Any] = {}
_RGB_CACHE: dict[tuple[int, int], np.ndarray] = {}


class ConfigError(ValueError):
    """Raised for malformed or unsupported pipeline configuration."""


@dataclass
class PreprocessResult:
    processed: np.ndarray
    raw_at_output: np.ndarray
    adapter: str
    output_size: tuple[int, int]


def _as_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{label} must be an integer, got {value!r}")
    return value


def normalize_preprocess_config(preprocess: Any) -> dict[str, Any]:
    if not isinstance(preprocess, dict):
        raise ConfigError("config.preprocess must be an object")
    allowed = {"adapter", "lut", "use_declared_lut", "do_reduce_labels", "resize"}
    unknown = set(preprocess) - allowed
    if unknown:
        raise ConfigError(f"unknown preprocess option(s): {sorted(unknown)}")
    adapter = preprocess.get("adapter")
    if adapter not in ADAPTERS:
        raise ConfigError(f"preprocess.adapter must be one of {ADAPTERS}, got {adapter!r}")
    lut_raw = preprocess.get("lut")
    lut: dict[int, int] | None = None
    if lut_raw is not None:
        if not isinstance(lut_raw, dict):
            raise ConfigError("preprocess.lut must be an object mapping raw values to target values")
        lut = {}
        for key, value in lut_raw.items():
            if isinstance(key, str):
                try:
                    raw = int(key)
                except ValueError as exc:
                    raise ConfigError(f"invalid LUT key {key!r}") from exc
            else:
                raw = _as_int(key, "LUT key")
            if not 0 <= raw <= 255:
                raise ConfigError(f"LUT raw key out of range 0..255: {raw}")
            lut[raw] = _as_int(value, f"LUT value for {raw}")
    use_declared = preprocess.get("use_declared_lut", False)
    if not isinstance(use_declared, bool):
        raise ConfigError("preprocess.use_declared_lut must be a boolean")
    if use_declared and lut is not None:
        raise ConfigError("specify either preprocess.lut or preprocess.use_declared_lut, not both")
    do_reduce = preprocess.get("do_reduce_labels", False)
    if not isinstance(do_reduce, bool):
        raise ConfigError("preprocess.do_reduce_labels must be a boolean")
    if do_reduce and adapter != "hf_segformer":
        raise ConfigError("preprocess.do_reduce_labels is only supported by the hf_segformer adapter; use an explicit LUT")
    resize_raw = preprocess.get("resize")
    resize: tuple[int, int] | None = None
    if resize_raw is not None:
        if not isinstance(resize_raw, (list, tuple)) or len(resize_raw) != 2:
            raise ConfigError("preprocess.resize must be null or [height, width]")
        height = _as_int(resize_raw[0], "resize height")
        width = _as_int(resize_raw[1], "resize width")
        if height <= 0 or width <= 0:
            raise ConfigError("preprocess.resize dimensions must be positive")
        resize = (height, width)
    return {
        "adapter": adapter,
        "lut": lut,
        "use_declared_lut": use_declared,
        "do_reduce_labels": do_reduce,
        "resize": resize,
    }


def _table_from_lut(lut: dict[int, int]) -> list[int]:
    table = list(range(256))
    for raw, value in lut.items():
        table[raw] = value
    return table


def effective_lut(declaration: Declaration, preprocess: dict[str, Any]) -> list[int] | None:
    """Return a 256-entry LUT for the configured transformation, or None for raw passthrough."""
    norm = normalize_preprocess_config(preprocess)
    if norm["use_declared_lut"]:
        return canonical_lut(declaration)
    if norm["lut"] is not None:
        return _table_from_lut(norm["lut"])
    if norm["adapter"] == "hf_segformer" and norm["do_reduce_labels"]:
        return None
    return None


def _apply_table(raw: np.ndarray, table: list[int]) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.int64)
    if arr.size and (arr.min() < 0 or arr.max() > 255):
        raise ConfigError("raw pixel values must be in 0..255 for LUT application")
    lookup = np.asarray(table, dtype=np.int64)
    return lookup[arr]


def _numpy_nearest_resize(values: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    in_h, in_w = values.shape
    out_h, out_w = size
    ys = np.minimum((np.arange(out_h) * in_h) // out_h, in_h - 1)
    xs = np.minimum((np.arange(out_w) * in_w) // out_w, in_w - 1)
    return values[ys[:, None], xs[None, :]]


def _torchvision_resize(values: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    import torch
    from torchvision.transforms.v2 import InterpolationMode
    from torchvision.transforms.v2 import functional as TF

    tensor = torch.from_numpy(np.ascontiguousarray(values, dtype=np.int64)).unsqueeze(0)
    resized = TF.resize(tensor, list(size), interpolation=InterpolationMode.NEAREST)
    return resized.squeeze(0).numpy().astype(np.int64)


def _get_hf_processor(do_reduce_labels: bool, resize: tuple[int, int] | None):
    key = (do_reduce_labels, resize)
    if key in _HF_PROCESSOR_CACHE:
        return _HF_PROCESSOR_CACHE[key]
    from transformers import SegformerImageProcessor

    kwargs: dict[str, Any] = {
        "do_resize": resize is not None,
        "do_reduce_labels": do_reduce_labels,
        "do_rescale": False,
        "do_normalize": False,
    }
    if resize is not None:
        kwargs["size"] = {"height": resize[0], "width": resize[1]}
    processor = SegformerImageProcessor(**kwargs)
    _HF_PROCESSOR_CACHE[key] = processor
    return processor


def hf_processor_class_name() -> str:
    """Return the concrete class name of the locally constructed SegFormer processor."""
    return type(_get_hf_processor(do_reduce_labels=False, resize=None)).__name__


def _get_rgb_array(height: int, width: int) -> np.ndarray:
    key = (height, width)
    if key not in _RGB_CACHE:
        _RGB_CACHE[key] = np.zeros((height, width, 3), dtype=np.uint8)
    return _RGB_CACHE[key]


def _hf_processor_pass(raw_values: np.ndarray, *, do_reduce_labels: bool, resize: tuple[int, int] | None) -> np.ndarray:
    arr = np.asarray(raw_values, dtype=np.int64)
    if arr.size and (arr.min() < 0 or arr.max() > 255):
        raise ConfigError(
            "hf_segformer label masks must contain values in 0..255 (8-bit label image); "
            f"got [{int(arr.min())}, {int(arr.max())}]"
        )
    height, width = arr.shape
    mask_pil = Image.fromarray(arr.astype(np.uint8))
    rgb_pil = Image.fromarray(_get_rgb_array(height, width))
    processor = _get_hf_processor(do_reduce_labels=do_reduce_labels, resize=resize)
    encoded = processor(images=rgb_pil, segmentation_maps=mask_pil, return_tensors="pt")
    labels = encoded["labels"]
    if labels.ndim == 3:
        labels = labels[0]
    return labels.numpy().astype(np.int64)


def preprocess_mask(
    raw: np.ndarray,
    declaration: Declaration,
    preprocess: dict[str, Any],
) -> PreprocessResult:
    decl = validate_declaration(declaration)
    norm = normalize_preprocess_config(preprocess)
    arr = np.asarray(raw)
    if arr.ndim != 2:
        raise ConfigError(f"mask must be 2-D, got shape {arr.shape}")
    arr_i64 = arr.astype(np.int64)
    adapter = norm["adapter"]
    resize = norm["resize"]
    height, width = arr_i64.shape
    out_shape = resize if resize is not None else (height, width)

    if adapter == "hf_segformer":
        if norm["use_declared_lut"]:
            pre = _apply_table(arr_i64, canonical_lut(decl))
        elif norm["lut"] is not None:
            pre = _apply_table(arr_i64, _table_from_lut(norm["lut"]))
        else:
            pre = arr_i64
        processed = _hf_processor_pass(
            pre, do_reduce_labels=norm["do_reduce_labels"], resize=resize
        )
        spatial = _hf_processor_pass(arr_i64, do_reduce_labels=False, resize=resize)
        return PreprocessResult(processed=processed, raw_at_output=spatial, adapter=adapter, output_size=out_shape)

    table = effective_lut(decl, norm)
    if adapter == "pillow":
        raw_img = Image.fromarray(arr_i64.astype(np.uint8))
        if table is not None:
            if any(not 0 <= v <= 255 for v in table):
                raise ConfigError("Pillow mode L LUT outputs must be in 0..255")
            work_img = raw_img.point(table)
        else:
            work_img = raw_img.copy()
        spatial_img = raw_img.copy()
        if resize is not None:
            work_img = work_img.resize((resize[1], resize[0]), Image.Resampling.NEAREST)
            spatial_img = spatial_img.resize((resize[1], resize[0]), Image.Resampling.NEAREST)
        processed = np.asarray(work_img).astype(np.int64)
        spatial = np.asarray(spatial_img).astype(np.int64)
        return PreprocessResult(processed=processed, raw_at_output=spatial, adapter=adapter, output_size=out_shape)

    if adapter == "numpy":
        processed_values = _apply_table(arr_i64, table) if table is not None else arr_i64.copy()
        if resize is not None:
            processed = _numpy_nearest_resize(processed_values, resize)
            spatial = _numpy_nearest_resize(arr_i64, resize)
        else:
            processed = processed_values
            spatial = arr_i64.copy()
        return PreprocessResult(processed=processed, raw_at_output=spatial, adapter=adapter, output_size=out_shape)

    # torchvision
    if table is not None:
        processed_values = _apply_table(arr_i64, table)
    else:
        processed_values = arr_i64.copy()
    processed = _torchvision_resize(processed_values, out_shape)
    spatial = _torchvision_resize(arr_i64, out_shape)
    return PreprocessResult(processed=processed, raw_at_output=spatial, adapter=adapter, output_size=out_shape)
