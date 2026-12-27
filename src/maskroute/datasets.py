"""Built-in label conventions and synthetic diagnostic mask generation.

The Cityscapes mappings are derived from the pinned Torchvision metadata
(``torchvision.datasets.Cityscapes.classes``), not hand-typed.  All classes and
ignored values are declared explicitly; nothing is inferred from an image.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .declarations import ClassSpec, Declaration, validate_declaration

TILE = 8


@dataclass(frozen=True)
class Convention:
    convention_id: str
    kind: str
    declaration: Declaration
    size: int
    notes: str = ""


def _cityscapes_metadata():
    try:
        from torchvision.datasets import Cityscapes

        return Cityscapes
    except Exception as exc:  # pragma: no cover - dependency failure path
        raise RuntimeError("torchvision Cityscapes metadata is required for Cityscapes conventions") from exc


def cityscapes_training_classes() -> list:
    """Return the 19 Cityscapes training classes from pinned Torchvision metadata."""
    Cityscapes = _cityscapes_metadata()
    classes = [c for c in Cityscapes.classes if c.train_id != 255 and not c.ignore_in_eval]
    classes = sorted(classes, key=lambda c: c.train_id)
    if len(classes) != 19:
        raise RuntimeError(f"expected 19 Cityscapes training classes, got {len(classes)}")
    return classes


def cityscapes_void_raw_ids() -> list[int]:
    Cityscapes = _cityscapes_metadata()
    return sorted(c.id for c in Cityscapes.classes if c.train_id == 255 and c.id >= 0)


def make_cityscapes_train_ids_declaration() -> Declaration:
    """PNG pixel values already equal Cityscapes trainIds 0..18; 255 is ignored."""
    classes = tuple(
        ClassSpec(name=c.name, raw_value=int(c.train_id), target_id=int(c.train_id), eval_id=int(c.train_id))
        for c in cityscapes_training_classes()
    )
    return Declaration(name="cityscapes_train_ids", classes=classes, ignored_raw=(255,), ignore_index=255)


def make_cityscapes_raw_declaration() -> Declaration:
    """PNG pixel values are Torchvision Cityscapes raw ids mapped to trainIds."""
    classes = tuple(
        ClassSpec(name=c.name, raw_value=int(c.id), target_id=int(c.train_id), eval_id=int(c.train_id))
        for c in cityscapes_training_classes()
    )
    return Declaration(
        name="cityscapes_raw_ids",
        classes=classes,
        ignored_raw=tuple(cityscapes_void_raw_ids()),
        ignore_index=255,
    )


def make_ade20k_style_declaration() -> Declaration:
    """ADE20K-style one-based mapping: raw 1..150 -> train 0..149, raw 0 ignored."""
    classes = tuple(
        ClassSpec(name=f"ade_class_{raw:03d}", raw_value=raw, target_id=raw - 1, eval_id=raw - 1)
        for raw in range(1, 151)
    )
    return Declaration(name="ade20k_style_one_based", classes=classes, ignored_raw=(0,), ignore_index=255)


def make_binary_declaration() -> Declaration:
    classes = (
        ClassSpec(name="background", raw_value=0, target_id=0, eval_id=0),
        ClassSpec(name="foreground", raw_value=1, target_id=1, eval_id=1),
    )
    return Declaration(name="binary_background_foreground", classes=classes, ignored_raw=(255,), ignore_index=255)


def make_custom8_declaration() -> Declaration:
    names = ["background", "road", "vegetation", "building", "person", "vehicle", "sky", "obstacle"]
    classes = tuple(ClassSpec(name=name, raw_value=i, target_id=i, eval_id=i) for i, name in enumerate(names))
    return Declaration(name="custom_8class", classes=classes, ignored_raw=(255,), ignore_index=255)


def make_onebased8_declaration() -> Declaration:
    """One-based 8-class variant used in double-reduction scenarios."""
    names = ["background", "road", "vegetation", "building", "person", "vehicle", "sky", "obstacle"]
    classes = tuple(
        ClassSpec(name=name, raw_value=i + 1, target_id=i, eval_id=i) for i, name in enumerate(names)
    )
    return Declaration(name="onebased_8class", classes=classes, ignored_raw=(0,), ignore_index=255)


def built_in_conventions() -> list[Convention]:
    return [
        Convention(
            convention_id="cityscapes_train_ids",
            kind="cityscapes_training_ids",
            declaration=make_cityscapes_train_ids_declaration(),
            size=64,
            notes="Torchvision Cityscapes 19 training class names/trainIds; PNG values are trainIds 0..18, 255 ignored.",
        ),
        Convention(
            convention_id="cityscapes_raw_ids",
            kind="cityscapes_raw_ids",
            declaration=make_cityscapes_raw_declaration(),
            size=64,
            notes="Torchvision Cityscapes raw label ids 7..33 mapped to trainIds 0..18; void raw ids ignored.",
        ),
        Convention(
            convention_id="ade20k_style_one_based",
            kind="ade20k_one_based",
            declaration=make_ade20k_style_declaration(),
            size=128,
            notes="ADE20K-style one-based raw ids 1..150 mapped to 0..149; raw 0 is deliberately ignored.",
        ),
        Convention(
            convention_id="binary_background_foreground",
            kind="binary",
            declaration=make_binary_declaration(),
            size=64,
            notes="Binary background=0, foreground=1; raw 255 is ignored.",
        ),
        Convention(
            convention_id="custom_8class",
            kind="custom_8class",
            declaration=make_custom8_declaration(),
            size=64,
            notes="Eight-class custom synthetic mapping raw 0..7 -> target 0..7; raw 255 ignored.",
        ),
    ]


def built_in_convention_map() -> dict[str, Convention]:
    return {c.convention_id: c for c in built_in_conventions()}


def diagnostic_mask(declaration: Declaration, size: int = 64) -> np.ndarray:
    """Build a deterministic synthetic mask with a labelled region for every declared raw value."""
    decl = validate_declaration(declaration)
    if size % TILE != 0:
        raise ValueError(f"size must be a multiple of {TILE}, got {size}")
    grid = size // TILE
    capacity = grid * grid
    values = [c.raw_value for c in decl.classes] + list(decl.ignored_raw)
    if len(values) > capacity:
        raise ValueError(
            f"diagnostic mask size {size} has {capacity} tiles but declaration needs {len(values)} regions; use a larger size"
        )
    out = np.zeros((size, size), dtype=np.uint8)
    index = 0
    for raw in values:
        row, col = divmod(index, grid)
        out[row * TILE : (row + 1) * TILE, col * TILE : (col + 1) * TILE] = raw
        index += 1
    class_raw_values = [c.raw_value for c in decl.classes]
    while index < capacity:
        row, col = divmod(index, grid)
        raw = class_raw_values[index % len(class_raw_values)]
        out[row * TILE : (row + 1) * TILE, col * TILE : (col + 1) * TILE] = raw
        index += 1
    return out


def _palette_colors() -> list[int]:
    palette: list[int] = []
    for i in range(256):
        palette.extend([(i * 37) % 256, (i * 91 + 17) % 256, (i * 53 + 101) % 256])
    return palette


def encode_png(raw: np.ndarray, mode: str) -> Image.Image:
    """Encode a 2-D uint8 label array as a palette-indexed (P) or grayscale (L) PNG image."""
    arr = np.asarray(raw)
    if arr.ndim != 2:
        raise ValueError(f"label array must be 2-D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"label array must be integer, got {arr.dtype}")
    if arr.min() < 0 or arr.max() > 255:
        raise ValueError("label array values must be in 0..255")
    arr_u8 = arr.astype(np.uint8)
    if mode == "P":
        image = Image.new("P", (arr_u8.shape[1], arr_u8.shape[0]))
        image.putpalette(_palette_colors())
        image.putdata(arr_u8.flatten().tolist())
        return image
    if mode == "L":
        return Image.fromarray(arr_u8)
    raise ValueError(f"unsupported PNG mode {mode!r}; expected 'P' (palette-indexed) or 'L' (grayscale)")


def write_png(path: str | Path, raw: np.ndarray, mode: str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    encode_png(raw, mode).save(target, format="PNG")
    return target


def mask_raw_from_pil(image: Image.Image) -> np.ndarray:
    """Decode label indices from a palette-indexed or grayscale Pillow image."""
    if image.mode == "P":
        # For mode P, np.asarray returns palette indices; convert("L") would
        # convert through palette RGB and silently corrupt the label values.
        return np.asarray(image).astype(np.int64)
    if image.mode == "L":
        return np.asarray(image).astype(np.int64)
    raise ValueError(f"unsupported mask image mode {image.mode!r}; expected 'P' or 'L'")


def read_png(path: str | Path) -> tuple[Image.Image, np.ndarray]:
    image = Image.open(path)
    image.load()
    return image, mask_raw_from_pil(image)


def array_sha256(raw: np.ndarray) -> str:
    arr = np.ascontiguousarray(np.asarray(raw, dtype=np.int64))
    return hashlib.sha256(arr.tobytes()).hexdigest()
