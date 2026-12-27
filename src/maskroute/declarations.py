"""Explicit class declarations and canonical label mappings.

MaskRoute never infers what a raw pixel value means.  Every trace or repair
requires a :class:`Declaration` that names each class, its source raw pixel
value, its intended training target id and its evaluation id, plus the raw
values that are intentionally ignored.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class DeclarationError(ValueError):
    """Raised when a class declaration is missing, invalid or ambiguous."""


class UndeclaredValueError(DeclarationError):
    """Raised when an image contains a raw value absent from the declaration."""


@dataclass(frozen=True)
class ClassSpec:
    name: str
    raw_value: int
    target_id: int
    eval_id: int | None = None

    def resolved_eval_id(self) -> int:
        return self.target_id if self.eval_id is None else self.eval_id

    def to_dict(self, *, include_eval_default: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "name": self.name,
            "raw_value": int(self.raw_value),
            "target_id": int(self.target_id),
        }
        if self.eval_id is not None or include_eval_default:
            out["eval_id"] = int(self.resolved_eval_id())
        return out


@dataclass(frozen=True)
class Declaration:
    name: str
    classes: tuple[ClassSpec, ...]
    ignored_raw: tuple[int, ...] = ()
    ignore_index: int = 255

    def __post_init__(self) -> None:
        _validate_declaration(self)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def target_ids(self) -> tuple[int, ...]:
        return tuple(range(len(self.classes)))

    @property
    def raw_to_class(self) -> dict[int, ClassSpec]:
        return {c.raw_value: c for c in self.classes}

    @property
    def raw_to_target(self) -> dict[int, int]:
        return {c.raw_value: c.target_id for c in self.classes}

    @property
    def ignored_raw_set(self) -> set[int]:
        return set(self.ignored_raw)

    @property
    def declared_raw_values(self) -> set[int]:
        return set(self.raw_to_class) | self.ignored_raw_set

    def class_by_name(self, name: str) -> ClassSpec:
        for c in self.classes:
            if c.name == name:
                return c
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "classes": [c.to_dict(include_eval_default=True) for c in self.classes],
            "ignored_raw": [int(v) for v in self.ignored_raw],
            "ignore_index": int(self.ignore_index),
        }

    @classmethod
    def from_dict(cls, data: Any) -> Declaration:
        if not isinstance(data, dict):
            raise DeclarationError("declaration must be a JSON object")
        if "name" not in data or "classes" not in data:
            raise DeclarationError("declaration requires 'name' and 'classes'")
        raw_classes = data.get("classes")
        if not isinstance(raw_classes, list):
            raise DeclarationError("declaration 'classes' must be a list")
        classes: list[ClassSpec] = []
        for item in raw_classes:
            if not isinstance(item, dict):
                raise DeclarationError("each class entry must be an object")
            missing = {"name", "raw_value", "target_id"} - set(item)
            if missing:
                raise DeclarationError(f"class entry missing fields: {sorted(missing)}")
            eval_id = item.get("eval_id")
            classes.append(
                ClassSpec(
                    name=item["name"],
                    raw_value=item["raw_value"],
                    target_id=item["target_id"],
                    eval_id=eval_id,
                )
            )
        ignored = data.get("ignored_raw", [])
        if not isinstance(ignored, list):
            raise DeclarationError("declaration 'ignored_raw' must be a list")
        ignore_index = data.get("ignore_index", 255)
        return cls(
            name=data["name"],
            classes=tuple(classes),
            ignored_raw=tuple(ignored),
            ignore_index=ignore_index,
        )


def _as_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise DeclarationError(f"{label} must be an integer, got {value!r}")
    return value


def _validate_declaration(decl: Declaration) -> None:
    if not isinstance(decl, Declaration):
        raise DeclarationError("a Declaration instance is required; class meaning is never inferred")
    if not isinstance(decl.name, str) or not decl.name.strip():
        raise DeclarationError("declaration name must be a non-empty string")
    if not decl.classes:
        raise DeclarationError("declaration must contain at least one class")
    names: set[str] = set()
    raw_values: set[int] = set()
    target_ids: list[int] = []
    eval_ids: list[int] = []
    for cls in decl.classes:
        if not isinstance(cls, ClassSpec):
            raise DeclarationError("classes must contain ClassSpec entries")
        if not isinstance(cls.name, str) or not cls.name.strip():
            raise DeclarationError("class name must be a non-empty string")
        if cls.name in names:
            raise DeclarationError(f"duplicate class name: {cls.name}")
        names.add(cls.name)
        raw = _as_int(cls.raw_value, f"raw_value for {cls.name}")
        if not 0 <= raw <= 255:
            raise DeclarationError(f"raw_value for {cls.name} must be in 0..255, got {raw}")
        if raw in raw_values:
            raise DeclarationError(f"duplicate raw_value {raw}")
        raw_values.add(raw)
        target = _as_int(cls.target_id, f"target_id for {cls.name}")
        target_ids.append(target)
        eval_id = _as_int(cls.resolved_eval_id(), f"eval_id for {cls.name}")
        eval_ids.append(eval_id)
    expected = list(range(len(decl.classes)))
    if sorted(target_ids) != expected:
        raise DeclarationError(f"target_id values must be contiguous 0..{len(decl.classes) - 1}, got {target_ids}")
    if sorted(eval_ids) != expected:
        raise DeclarationError(f"eval_id values must be contiguous 0..{len(decl.classes) - 1}, got {eval_ids}")
    if len(set(eval_ids)) != len(eval_ids):
        raise DeclarationError("eval_id values must be unique")
    ignored: list[int] = []
    for raw in decl.ignored_raw:
        value = _as_int(raw, "ignored_raw value")
        if not 0 <= value <= 255:
            raise DeclarationError(f"ignored_raw value must be in 0..255, got {value}")
        if value in raw_values:
            raise DeclarationError(f"raw value {value} is declared both as a class and as ignored")
        if value in ignored:
            raise DeclarationError(f"duplicate ignored_raw value {value}")
        ignored.append(value)
    ignore_index = _as_int(decl.ignore_index, "ignore_index")
    if ignore_index in target_ids:
        raise DeclarationError(
            f"ignore_index {ignore_index} collides with a declared target_id; declaration is ambiguous"
        )


def validate_declaration(decl: Any) -> Declaration:
    if decl is None:
        raise DeclarationError("a class declaration is required; MaskRoute does not infer class meaning")
    if isinstance(decl, dict):
        decl = Declaration.from_dict(decl)
    if not isinstance(decl, Declaration):
        raise DeclarationError(
            f"expected Declaration, got {type(decl).__name__}; dataset names or pixels are never used to infer mappings"
        )
    _validate_declaration(decl)
    return decl


def canonical_lut(declaration: Declaration) -> list[int]:
    """Return a 256-entry lookup table implementing the declaration exactly.

    Declared class raw values map to their declared target_id.  Declared ignored
    raw values map to the declared ignore_index.  Any undeclared raw value also
    maps to ignore_index (the caller should reject undeclared values first).
    """
    decl = validate_declaration(declaration)
    table = [int(decl.ignore_index)] * 256
    for cls in decl.classes:
        table[cls.raw_value] = int(cls.target_id)
    for raw in decl.ignored_raw:
        table[raw] = int(decl.ignore_index)
    return table


def canonical_lut_dict(declaration: Declaration) -> dict[int, int]:
    decl = validate_declaration(declaration)
    out: dict[int, int] = {}
    for cls in decl.classes:
        out[cls.raw_value] = cls.target_id
    for raw in decl.ignored_raw:
        out[raw] = decl.ignore_index
    return out


def save_declaration(declaration: Declaration, path: str | Path) -> None:
    decl = validate_declaration(declaration)
    Path(path).write_text(json.dumps(decl.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_declaration(path: str | Path) -> Declaration:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_declaration(Declaration.from_dict(data))
