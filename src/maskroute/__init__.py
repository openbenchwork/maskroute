"""MaskRoute: trace segmentation classes from PNG pixels through preprocessing, loss and evaluation."""

from .adapters import ADAPTERS, ConfigError, preprocess_mask
from .datasets import (
    built_in_convention_map,
    built_in_conventions,
    diagnostic_mask,
    encode_png,
    mask_raw_from_pil,
    read_png,
    write_png,
)
from .declarations import (
    ClassSpec,
    Declaration,
    DeclarationError,
    UndeclaredValueError,
    canonical_lut,
    load_declaration,
    save_declaration,
    validate_declaration,
)
from .evaluation import ConfusionMatrixAdapter
from .overlay import render_overlay_html
from .repair import propose_repair, verify_repair
from .trace import (
    TraceResult,
    export_config,
    normalize_config,
    observed_loss_affected_classes,
    trace_pipeline,
)

__version__ = "0.1.0"

__all__ = [
    "ADAPTERS",
    "ClassSpec",
    "ConfusionMatrixAdapter",
    "ConfigError",
    "Declaration",
    "DeclarationError",
    "TraceResult",
    "UndeclaredValueError",
    "built_in_convention_map",
    "built_in_conventions",
    "canonical_lut",
    "diagnostic_mask",
    "encode_png",
    "export_config",
    "load_declaration",
    "mask_raw_from_pil",
    "normalize_config",
    "observed_loss_affected_classes",
    "preprocess_mask",
    "propose_repair",
    "read_png",
    "render_overlay_html",
    "save_declaration",
    "trace_pipeline",
    "validate_declaration",
    "verify_repair",
    "write_png",
]
