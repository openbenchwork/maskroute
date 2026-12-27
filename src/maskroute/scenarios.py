"""Deterministic scenario generators for MaskRoute detection, repairs and controls."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .adapters import ADAPTERS
from .datasets import (
    make_ade20k_style_declaration,
    make_binary_declaration,
    make_cityscapes_raw_declaration,
    make_cityscapes_train_ids_declaration,
    make_custom8_declaration,
    make_onebased8_declaration,
)
from .declarations import (
    Declaration,
    canonical_lut_dict,
)
from .trace import export_config

MECHANISMS = (
    "inappropriate_reduction",
    "double_reduction",
    "ignore_index_mismatch",
    "mapping_shift_or_passthrough",
    "eval_mapping_mismatch",
)

PNG_MODES = ("P", "L")


@dataclass(frozen=True)
class CaseSpec:
    case_id: str
    oracle_unsafe: bool
    mechanism: str
    variant: int
    variant_description: str
    dataset: str
    adapter: str
    png_mode: str
    declaration: Declaration
    config: dict[str, Any]
    mask_size: int

    def to_metadata(self) -> dict[str, Any]:
        return {
            "id": self.case_id,
            "oracle_unsafe": self.oracle_unsafe,
            "oracle_clean": not self.oracle_unsafe,
            "mechanism": self.mechanism,
            "variant": self.variant,
            "variant_description": self.variant_description,
            "dataset": self.dataset,
            "adapter": self.adapter,
            "png_mode": self.png_mode,
            "declaration_name": self.declaration.name,
            "mask_size": self.mask_size,
        }


def mask_size_for(declaration: Declaration) -> int:
    needed = declaration.num_classes + len(declaration.ignored_raw)
    size = 64
    while (size // 8) ** 2 < needed:
        size *= 2
    return size


def _lut_dict(mapping: dict[int, int]) -> dict[str, int]:
    return {str(int(k)): int(v) for k, v in sorted(mapping.items())}


def _reduce_zero_values(declaration: Declaration) -> dict[int, int]:
    out: dict[int, int] = {}
    for raw in sorted(declaration.declared_raw_values):
        if raw == 0 or raw == 255:
            out[raw] = 255
        else:
            out[raw] = raw - 1
    return out


def _compose(declaration: Declaration, first: dict[int, int], second: dict[int, int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for raw in sorted(declaration.declared_raw_values):
        v1 = first[raw]
        out[raw] = second.get(v1, v1)
    return out


def _config(
    adapter: str,
    *,
    lut: dict[int, int] | None = None,
    use_declared_lut: bool = False,
    do_reduce_labels: bool = False,
    resize: tuple[int, int] | None = None,
    num_classes: int,
    loss_ignore_index: int = 255,
    eval_num_classes: int | None = None,
    eval_ignore_index: int = 255,
    eval_label_map: dict[int, int] | None = None,
) -> dict[str, Any]:
    return export_config(
        {
            "preprocess": {
                "adapter": adapter,
                "lut": None if lut is None else _lut_dict(lut),
                "use_declared_lut": use_declared_lut,
                "do_reduce_labels": do_reduce_labels,
                "resize": None if resize is None else [int(resize[0]), int(resize[1])],
            },
            "loss": {
                "num_classes": int(num_classes),
                "ignore_index": int(loss_ignore_index),
                "reduction": "none",
            },
            "eval": {
                "num_classes": int(num_classes if eval_num_classes is None else eval_num_classes),
                "ignore_index": int(eval_ignore_index),
                "label_map": None
                if eval_label_map is None
                else {str(int(k)): int(v) for k, v in sorted(eval_label_map.items())},
            },
        }
    )


def _dataset_declaration(dataset: str) -> Declaration:
    builders = {
        "cityscapes_train_ids": make_cityscapes_train_ids_declaration,
        "cityscapes_raw_ids": make_cityscapes_raw_declaration,
        "ade20k_style_one_based": make_ade20k_style_declaration,
        "binary_background_foreground": make_binary_declaration,
        "custom_8class": make_custom8_declaration,
        "onebased_8class": make_onebased8_declaration,
    }
    return builders[dataset]()


def _clean_config(adapter: str, family: str, declaration: Declaration, resize: tuple[int, int] | None) -> dict[str, Any]:
    n = declaration.num_classes
    if family == "cityscapes_train_ids":
        return _config(adapter, num_classes=n, resize=resize)
    if family == "cityscapes_raw_ids":
        return _config(adapter, use_declared_lut=True, num_classes=n, resize=resize)
    if family == "ade20k_style_one_based":
        if adapter == "hf_segformer":
            return _config(adapter, do_reduce_labels=True, num_classes=n, resize=resize)
        return _config(adapter, use_declared_lut=True, num_classes=n, resize=resize)
    if family == "binary_background_foreground":
        identity_map = {c.raw_value: c.resolved_eval_id() for c in declaration.classes}
        return _config(adapter, num_classes=n, resize=resize, eval_label_map=identity_map)
    if family == "custom_8class":
        return _config(adapter, num_classes=n, resize=resize)
    raise ValueError(family)


def convention_clean_config(
    kind: str, adapter: str, num_classes: int, resize: tuple[int, int] | None = None
) -> dict[str, Any]:
    """Clean pipeline config for a built-in convention kind (used by coverage/oracle experiments)."""
    if kind == "cityscapes_training_ids":
        return _config(adapter, num_classes=num_classes, resize=resize)
    if kind == "cityscapes_raw_ids":
        return _config(adapter, use_declared_lut=True, num_classes=num_classes, resize=resize)
    if kind == "ade20k_one_based":
        if adapter == "hf_segformer":
            return _config(adapter, do_reduce_labels=True, num_classes=num_classes, resize=resize)
        return _config(adapter, use_declared_lut=True, num_classes=num_classes, resize=resize)
    if kind in ("binary", "custom_8class"):
        return _config(adapter, num_classes=num_classes, resize=resize)
    raise ValueError(f"unknown convention kind {kind!r}")


def clean_case_specs() -> list[CaseSpec]:
    families = (
        ("cityscapes_train_ids", "cityscapes_train_ids"),
        ("cityscapes_raw_ids", "cityscapes_raw_ids"),
        ("ade20k_style_one_based", "ade20k_style_one_based"),
        ("binary_background_foreground", "binary_background_foreground"),
        ("custom_8class", "custom_8class"),
    )
    specs: list[CaseSpec] = []
    for family, dataset in families:
        declaration = _dataset_declaration(dataset)
        base_size = mask_size_for(declaration)
        for adapter in ADAPTERS:
            for png_mode in PNG_MODES:
                for resize_variant in (0, 1):
                    resize = None if resize_variant == 0 else (base_size // 2, base_size // 2)
                    case_id = f"clean__{family}__{adapter}__{png_mode}__r{resize_variant}"
                    config = _clean_config(adapter, family, declaration, resize)
                    specs.append(
                        CaseSpec(
                            case_id=case_id,
                            oracle_unsafe=False,
                            mechanism="clean_control",
                            variant=resize_variant,
                            variant_description=f"{family} clean mapping; resize={resize}",
                            dataset=dataset,
                            adapter=adapter,
                            png_mode=png_mode,
                            declaration=declaration,
                            config=config,
                            mask_size=base_size,
                        )
                    )
    return specs


def unsafe_case_specs() -> list[CaseSpec]:
    specs: list[CaseSpec] = []
    for mechanism in MECHANISMS:
        for variant in range(4):
            description, dataset, builder = _unsafe_variant(mechanism, variant)
            declaration = _dataset_declaration(dataset)
            base_size = mask_size_for(declaration)
            for adapter in ADAPTERS:
                for png_mode in PNG_MODES:
                    config, resize = builder(adapter, declaration)
                    case_id = f"unsafe__{mechanism}__v{variant}__{adapter}__{png_mode}"
                    specs.append(
                        CaseSpec(
                            case_id=case_id,
                            oracle_unsafe=True,
                            mechanism=mechanism,
                            variant=variant,
                            variant_description=f"{description}; resize={resize}",
                            dataset=dataset,
                            adapter=adapter,
                            png_mode=png_mode,
                            declaration=declaration,
                            config=config,
                            mask_size=base_size,
                        )
                    )
    return specs


def _unsafe_variant(mechanism: str, variant: int):
    """Return (description, dataset, builder(adapter, declaration) -> (config, resize))."""
    if mechanism == "inappropriate_reduction":
        if variant == 0:
            dataset, resize = "cityscapes_train_ids", None
            desc = "SegFormer-style reduce_zero applied to declared class-zero trainIds (class 0 deleted, classes shifted)"
        elif variant == 1:
            dataset, resize = "binary_background_foreground", None
            desc = "reduce_zero applied to binary background=0/foreground=1 (background deleted)"
        elif variant == 2:
            dataset, resize = "custom_8class", None
            desc = "reduce_zero applied to 8-class 0-based labels (class 0 deleted, channels shifted)"
        else:
            dataset, resize = "cityscapes_train_ids", (32, 32)
            desc = "reduce_zero applied to Cityscapes trainIds with nearest resize 64->32"

        def build(adapter: str, declaration: Declaration, resize=resize):
            n = declaration.num_classes
            if adapter == "hf_segformer":
                return _config(adapter, do_reduce_labels=True, num_classes=n, resize=resize), resize
            return _config(adapter, lut=_reduce_zero_values(declaration), num_classes=n, resize=resize), resize

        return desc, dataset, build

    if mechanism == "double_reduction":
        if variant == 0:
            dataset, resize = "ade20k_style_one_based", None
            desc = "ADE20K one-based raw labels reduced once then reduced again (class 1 deleted, shift by 2)"
        elif variant == 1:
            dataset, resize = "onebased_8class", None
            desc = "one-based 8-class raw labels pre-converted then reduced again"
        elif variant == 2:
            dataset, resize = "ade20k_style_one_based", (64, 64)
            desc = "ADE20K one-based labels double-reduced with nearest resize 128->64"
        else:
            dataset, resize = "cityscapes_train_ids", None
            desc = "trainIds 0..18 reduced twice (classes 0 and 1 deleted, shift by 2)"

        def build(adapter: str, declaration: Declaration, resize=resize, variant=variant):
            n = declaration.num_classes
            if variant in (0, 1, 2):
                first = canonical_lut_dict(declaration)
            else:
                first = _reduce_zero_values(declaration)
            if adapter == "hf_segformer":
                return (
                    _config(
                        adapter,
                        lut=first,
                        do_reduce_labels=True,
                        num_classes=n,
                        resize=resize,
                    ),
                    resize,
                )
            second = {v: (255 if v in (0, 255) else v - 1) for v in range(256)}
            composed = _compose(declaration, first, second)
            return _config(adapter, lut=composed, num_classes=n, resize=resize), resize

        return desc, dataset, build

    if mechanism == "ignore_index_mismatch":
        if variant == 0:
            dataset, resize = "cityscapes_train_ids", None
            desc = "loss ignore_index=0 collides with class-zero road while labels use 255 sentinel"

            def build(adapter: str, declaration: Declaration, resize=resize):
                n = declaration.num_classes
                return _config(adapter, use_declared_lut=True, num_classes=n, loss_ignore_index=0, resize=resize), resize

        elif variant == 1:
            dataset, resize = "binary_background_foreground", None
            desc = "ignored raw 255 mapped to 0 and loss ignore_index=0 collides with background class 0"

            def build(adapter: str, declaration: Declaration, resize=resize):
                n = declaration.num_classes
                lut = {0: 0, 1: 1, 255: 0}
                return _config(adapter, lut=lut, num_classes=n, loss_ignore_index=0, resize=resize), resize

        elif variant == 2:
            dataset, resize = "custom_8class", None
            desc = "preprocessing maps declared-ignored raw 255 to class-0 while loss ignore_index stays 255 (background leak)"

            def build(adapter: str, declaration: Declaration, resize=resize):
                n = declaration.num_classes
                lut = {c.raw_value: c.target_id for c in declaration.classes}
                lut[255] = 0
                return _config(adapter, lut=lut, num_classes=n, resize=resize), resize

        else:
            dataset, resize = "binary_background_foreground", (32, 32)
            desc = "preprocessing maps declared-ignored raw 255 to foreground 1 while loss ignore_index stays 255 (resized)"

            def build(adapter: str, declaration: Declaration, resize=resize):
                n = declaration.num_classes
                lut = {0: 0, 1: 1, 255: 1}
                return _config(adapter, lut=lut, num_classes=n, resize=resize), resize

        return desc, dataset, build

    if mechanism == "mapping_shift_or_passthrough":
        if variant == 0:
            dataset, resize = "ade20k_style_one_based", None
            desc = "ADE20K one-based raw IDs passed through without reduction (background 0 supervised, raw 150 out of range)"

            def build(adapter: str, declaration: Declaration, resize=resize):
                n = declaration.num_classes
                return _config(adapter, num_classes=n, resize=resize), resize

        elif variant == 1:
            dataset, resize = "cityscapes_train_ids", None
            desc = "trainIds shifted down with clamp at 0 (class 0/1 collision, channel 18 unsupervised)"

            def build(adapter: str, declaration: Declaration, resize=resize):
                n = declaration.num_classes
                lut = {}
                for c in declaration.classes:
                    lut[c.raw_value] = max(0, c.raw_value - 1)
                for raw in declaration.ignored_raw:
                    lut[raw] = declaration.ignore_index
                return _config(adapter, lut=lut, num_classes=n, resize=resize), resize

        elif variant == 2:
            dataset, resize = "binary_background_foreground", None
            desc = "binary foreground accidentally merged into background channel 0 (foreground class disappears)"

            def build(adapter: str, declaration: Declaration, resize=resize):
                n = declaration.num_classes
                lut = {0: 0, 1: 0, 255: 255}
                return _config(adapter, lut=lut, num_classes=n, resize=resize), resize

        else:
            dataset, resize = "cityscapes_raw_ids", None
            desc = "Cityscapes raw label IDs passed through without raw-to-train mapping"

            def build(adapter: str, declaration: Declaration, resize=resize):
                n = declaration.num_classes
                return _config(adapter, num_classes=n, resize=resize), resize

        return desc, dataset, build

    if mechanism == "eval_mapping_mismatch":
        if variant == 0:
            dataset, resize = "custom_8class", None
            desc = "eval label_map drops custom class 5 (vehicle) from evaluation while loss is correct"

            def build(adapter: str, declaration: Declaration, resize=resize):
                n = declaration.num_classes
                return _config(adapter, num_classes=n, eval_label_map={5: -1}, resize=resize), resize

        elif variant == 1:
            dataset, resize = "cityscapes_train_ids", (32, 32)
            desc = "eval num_classes=18 drops Cityscapes train class 18 (bicycle) from evaluation"

            def build(adapter: str, declaration: Declaration, resize=resize):
                n = declaration.num_classes
                return _config(adapter, num_classes=n, eval_num_classes=n - 1, resize=resize), resize

        elif variant == 2:
            dataset, resize = "binary_background_foreground", None
            desc = "eval ignore_index=0 deletes binary background class 0 from evaluation"

            def build(adapter: str, declaration: Declaration, resize=resize):
                n = declaration.num_classes
                return _config(adapter, num_classes=n, eval_ignore_index=0, resize=resize), resize

        else:
            dataset, resize = "custom_8class", None
            desc = "eval label_map swaps custom classes 2 (vegetation) and 3 (building)"

            def build(adapter: str, declaration: Declaration, resize=resize):
                n = declaration.num_classes
                return _config(adapter, num_classes=n, eval_label_map={2: 3, 3: 2}, resize=resize), resize

        return desc, dataset, build

    raise ValueError(f"unknown mechanism {mechanism}")


def repair_selection_specs() -> list[CaseSpec]:
    """Deterministically select 60 unambiguous cases across mechanisms, adapters and PNG modes."""
    all_unsafe = unsafe_case_specs()
    selected: list[CaseSpec] = []
    for mechanism in MECHANISMS:
        pool = [spec for spec in all_unsafe if spec.mechanism == mechanism]
        # 12 per mechanism = 60 total. Take variants 0,1,2,3 with adapter/mode balance.
        for variant in range(4):
            vpool = [spec for spec in pool if spec.variant == variant]
            vpool_sorted = sorted(vpool, key=lambda s: (s.adapter, s.png_mode))
            for idx in (0, 1, 5):
                selected.append(vpool_sorted[idx])
    if len(selected) != 60 or len({s.case_id for s in selected}) != 60:
        raise RuntimeError(f"repair selection expected 60 unique cases, got {len(selected)}")
    return selected


__all__ = [
    "ADAPTERS",
    "CaseSpec",
    "MECHANISMS",
    "PNG_MODES",
    "clean_case_specs",
    "mask_size_for",
    "repair_selection_specs",
    "unsafe_case_specs",
]
