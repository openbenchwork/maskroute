"""End-to-end label trace from raw pixels through preprocessing, loss and evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .adapters import ConfigError, normalize_preprocess_config, preprocess_mask
from .datasets import mask_raw_from_pil, read_png
from .declarations import Declaration, UndeclaredValueError, validate_declaration
from .evaluation import evaluate_perfect, normalize_eval_config
from .loss import full_gradient_oracle, gradient_probe, observe_region


def normalize_loss_config(loss: Any) -> dict[str, Any]:
    if not isinstance(loss, dict):
        raise ConfigError("config.loss must be an object")
    allowed = {"num_classes", "ignore_index", "reduction"}
    unknown = set(loss) - allowed
    if unknown:
        raise ConfigError(f"unknown loss option(s): {sorted(unknown)}")
    num_classes = loss.get("num_classes")
    ignore_index = loss.get("ignore_index")
    if isinstance(num_classes, bool) or not isinstance(num_classes, int) or num_classes <= 0:
        raise ConfigError("loss.num_classes must be a positive integer")
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise ConfigError("loss.ignore_index must be an integer")
    reduction = loss.get("reduction", "none")
    if reduction != "none":
        raise ConfigError("maskroute requires loss.reduction == 'none' for per-pixel supervision tracing")
    return {"num_classes": num_classes, "ignore_index": ignore_index, "reduction": "none"}


def normalize_config(config: Any) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ConfigError("pipeline config must be an object")
    required = {"preprocess", "loss", "eval"}
    missing = required - set(config)
    if missing:
        raise ConfigError(f"pipeline config missing section(s): {sorted(missing)}")
    unknown = set(config) - required
    if unknown:
        raise ConfigError(f"unknown pipeline config section(s): {sorted(unknown)}")
    return {
        "preprocess": normalize_preprocess_config(config["preprocess"]),
        "loss": normalize_loss_config(config["loss"]),
        "eval": normalize_eval_config(config["eval"]),
    }


def export_config(config: dict[str, Any]) -> dict[str, Any]:
    """Normalize a config and convert it to a deterministic JSON-serializable form."""
    norm = normalize_config(config)
    pre = norm["preprocess"]
    ev = norm["eval"]
    return {
        "preprocess": {
            "adapter": pre["adapter"],
            "lut": None if pre["lut"] is None else {str(k): int(v) for k, v in sorted(pre["lut"].items())},
            "use_declared_lut": bool(pre["use_declared_lut"]),
            "do_reduce_labels": bool(pre["do_reduce_labels"]),
            "resize": None if pre["resize"] is None else [int(pre["resize"][0]), int(pre["resize"][1])],
        },
        "loss": {
            "num_classes": int(norm["loss"]["num_classes"]),
            "ignore_index": int(norm["loss"]["ignore_index"]),
            "reduction": "none",
        },
        "eval": {
            "num_classes": int(ev["num_classes"]),
            "ignore_index": int(ev["ignore_index"]),
            "label_map": None if ev["label_map"] is None else {str(k): int(v) for k, v in sorted(ev["label_map"].items())},
        },
    }


@dataclass
class TraceResult:
    declaration_name: str
    num_classes: int
    declared_ignore_index: int
    config: dict[str, Any]
    mapping: list[dict[str, Any]]
    findings: list[dict[str, Any]]
    processed_values: list[int]
    processed_in_range: bool
    loss_error: bool
    loss_probe: list[dict[str, Any]]
    loss_affected_classes: list[str]
    affected_classes: list[str]
    arrays: dict[str, np.ndarray] = field(default_factory=dict, repr=False)
    loss_probe_by_value: dict[int, dict[str, Any]] = field(default_factory=dict, repr=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "declaration_name": self.declaration_name,
            "num_classes": self.num_classes,
            "declared_ignore_index": self.declared_ignore_index,
            "config": self.config,
            "mapping": self.mapping,
            "findings": self.findings,
            "processed_values": self.processed_values,
            "processed_in_range": self.processed_in_range,
            "loss_error": self.loss_error,
            "loss_probe": self.loss_probe,
            "loss_affected_classes": self.loss_affected_classes,
            "affected_classes": self.affected_classes,
        }


def _finding(
    code: str,
    detail: str,
    *,
    raw_value: int | None = None,
    class_name: str | None = None,
    channel: int | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"code": code, "detail": detail}
    if raw_value is not None:
        out["raw_value"] = int(raw_value)
    if class_name is not None:
        out["class_name"] = class_name
    if channel is not None:
        out["channel"] = int(channel)
    if extra:
        out.update(extra)
    return out


def _coerce_image(image: Any) -> np.ndarray:
    if isinstance(image, (str, Path)):
        _, raw = read_png(image)
    elif isinstance(image, Image.Image):
        raw = mask_raw_from_pil(image)
    elif isinstance(image, np.ndarray):
        raw = image
    else:
        raise TypeError(f"image must be a PNG path, Pillow image or numpy array, got {type(image).__name__}")
    arr = np.asarray(raw)
    if arr.ndim != 2:
        raise ValueError(f"label mask must be 2-D, got shape {arr.shape}")
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"label mask must have integer dtype, got {arr.dtype}")
    arr = arr.astype(np.int64)
    if arr.size and (arr.min() < 0 or arr.max() > 255):
        raise UndeclaredValueError("raw label values must be in 0..255")
    return arr


def _class_is_loss_affected(entry: dict[str, Any]) -> bool:
    if not entry["present"]:
        return False
    target = entry["declared_target_id"]
    return bool(
        entry["processed_values"] != [target]
        or entry["loss_supervised_channels"] != [target]
        or entry["loss_ignored_values"]
        or entry["loss_error_values"]
    )


def trace_pipeline(image: Any, declaration: Declaration, config: dict[str, Any]) -> TraceResult:
    decl = validate_declaration(declaration)
    norm = normalize_config(config)
    raw = _coerce_image(image)

    declared_raw = decl.declared_raw_values
    present_raw_values = sorted(int(v) for v in np.unique(raw).tolist())
    undeclared = [v for v in present_raw_values if v not in declared_raw]
    if undeclared:
        raise UndeclaredValueError(
            f"image contains undeclared raw value(s) {undeclared}; extend the declaration explicitly "
            "(MaskRoute does not infer class meaning from pixels)"
        )

    prep = preprocess_mask(raw, decl, norm["preprocess"])
    processed = prep.processed
    raw_at_output = prep.raw_at_output
    if processed.shape != raw_at_output.shape:
        raise RuntimeError("preprocess spatial alignment shape mismatch")

    loss_cfg = norm["loss"]
    num_classes_loss = loss_cfg["num_classes"]
    ignore_loss = loss_cfg["ignore_index"]
    processed_values = sorted(int(v) for v in np.unique(processed).tolist())
    probe = gradient_probe(processed_values, num_classes_loss, ignore_loss)
    processed_in_range = all(v == ignore_loss or 0 <= v < num_classes_loss for v in processed_values)
    loss_error = any(result["loss_error"] for result in probe.values())

    eval_cfg = norm["eval"]
    eval_run = evaluate_perfect(processed, eval_cfg)
    assigned = eval_run["assigned"]

    findings: list[dict[str, Any]] = []
    mapping: list[dict[str, Any]] = []

    num_classes_decl = decl.num_classes
    if num_classes_loss != num_classes_decl:
        findings.append(
            _finding(
                "loss_num_classes_mismatch",
                f"loss has {num_classes_loss} channels but declaration has {num_classes_decl} classes",
                extra={"expected": num_classes_decl, "observed": num_classes_loss},
            )
        )
    if ignore_loss != decl.ignore_index:
        findings.append(
            _finding(
                "loss_ignore_index_mismatch",
                f"loss ignore_index={ignore_loss} but declared ignore_index={decl.ignore_index}",
                extra={"expected": decl.ignore_index, "observed": ignore_loss},
            )
        )
    if ignore_loss in set(decl.target_ids):
        colliding = next(c for c in decl.classes if c.target_id == ignore_loss)
        findings.append(
            _finding(
                "loss_ignore_collides_valid_class",
                f"loss ignore_index={ignore_loss} collides with declared class {colliding.name!r} target_id {ignore_loss}",
                raw_value=colliding.raw_value,
                class_name=colliding.name,
                channel=ignore_loss,
            )
        )
    if eval_cfg["num_classes"] != num_classes_decl:
        findings.append(
            _finding(
                "eval_num_classes_mismatch",
                f"eval has {eval_cfg['num_classes']} classes but declaration has {num_classes_decl} classes",
                extra={"expected": num_classes_decl, "observed": eval_cfg["num_classes"]},
            )
        )
    if eval_cfg["ignore_index"] != decl.ignore_index:
        findings.append(
            _finding(
                "eval_ignore_index_mismatch",
                f"eval ignore_index={eval_cfg['ignore_index']} but declared ignore_index={decl.ignore_index}",
                extra={"expected": decl.ignore_index, "observed": eval_cfg["ignore_index"]},
            )
        )

    for cls in decl.classes:
        mask = raw_at_output == cls.raw_value
        present = bool(mask.any())
        pixels = int(mask.sum())
        region_processed = sorted(int(v) for v in np.unique(processed[mask]).tolist()) if present else []
        region_probe = {v: probe[v] for v in region_processed}
        loss_channels = sorted(
            {
                int(result["channel"])
                for result in region_probe.values()
                if result["supervised"] and result["channel"] is not None
            }
        )
        loss_ignored_values = sorted(
            v for v, result in region_probe.items() if result["reason"] == "ignore_sentinel" and not result["supervised"]
        )
        loss_error_values = sorted(v for v, result in region_probe.items() if result["loss_error"])
        region_assigned = assigned[mask] if present else np.array([], dtype=np.int64)
        eval_classes = sorted(int(v) for v in np.unique(region_assigned).tolist() if v >= 0) if present else []
        eval_ignored_pixels = int((region_assigned == -1).sum()) if present else 0
        eval_dropped_pixels = int((region_assigned == -2).sum()) if present else 0
        eval_pixels_by_class: dict[str, int] = {}
        if present:
            vals, counts = np.unique(region_assigned[region_assigned >= 0], return_counts=True)
            eval_pixels_by_class = {str(int(v)): int(c) for v, c in zip(vals.tolist(), counts.tolist(), strict=True)}
        entry = {
            "raw_value": int(cls.raw_value),
            "role": "class",
            "class_name": cls.name,
            "declared_target_id": int(cls.target_id),
            "declared_eval_id": int(cls.resolved_eval_id()),
            "present": present,
            "pixels": pixels,
            "processed_values": region_processed,
            "loss_supervised_channels": loss_channels,
            "loss_ignored_values": loss_ignored_values,
            "loss_error_values": loss_error_values,
            "eval_classes": eval_classes,
            "eval_ignored_pixels": eval_ignored_pixels,
            "eval_dropped_pixels": eval_dropped_pixels,
            "eval_pixels_by_class": eval_pixels_by_class,
        }
        mapping.append(entry)
        if not present:
            continue
        if region_processed != [int(cls.target_id)]:
            findings.append(
                _finding(
                    "class_remapped",
                    f"class {cls.name!r} raw {cls.raw_value} declared target {cls.target_id} "
                    f"but observed processed values {region_processed}",
                    raw_value=cls.raw_value,
                    class_name=cls.name,
                    extra={"expected_processed": [int(cls.target_id)], "observed_processed": region_processed},
                )
            )
        if loss_error_values:
            findings.append(
                _finding(
                    "class_loss_out_of_range",
                    f"class {cls.name!r} produced label value(s) {loss_error_values} outside loss.num_classes={num_classes_loss} "
                    f"and != ignore_index={ignore_loss} (PyTorch CrossEntropyLoss would error)",
                    raw_value=cls.raw_value,
                    class_name=cls.name,
                    extra={"loss_error_values": loss_error_values},
                )
            )
        if not loss_error_values:
            expected_channel = int(cls.target_id)
            if loss_channels == [] and loss_ignored_values:
                findings.append(
                    _finding(
                        "class_deleted_from_loss",
                        f"class {cls.name!r} raw {cls.raw_value} is ignored by loss ignore_index={ignore_loss} "
                        f"(processed values {region_processed}); it supervises no loss channel",
                        raw_value=cls.raw_value,
                        class_name=cls.name,
                        extra={"loss_ignored_values": loss_ignored_values, "loss_ignore_index": ignore_loss},
                    )
                )
            elif loss_channels != [expected_channel]:
                code = "class_wrong_supervised_channel" if expected_channel not in loss_channels else "class_partial_supervision"
                findings.append(
                    _finding(
                        code,
                        f"class {cls.name!r} raw {cls.raw_value} should supervise channel {expected_channel} "
                        f"but observed supervised channel(s) {loss_channels} (processed {region_processed}, "
                        f"ignored values {loss_ignored_values})",
                        raw_value=cls.raw_value,
                        class_name=cls.name,
                        extra={"expected_channel": expected_channel, "observed_channels": loss_channels},
                    )
                )
        expected_eval = int(cls.resolved_eval_id())
        if not (eval_ignored_pixels == 0 and eval_dropped_pixels == 0 and eval_classes == [expected_eval]):
            if expected_eval not in eval_classes:
                if eval_classes:
                    code = "eval_class_remapped"
                    detail = (
                        f"class {cls.name!r} expected eval class {expected_eval} but observed eval class(es) "
                        f"{eval_classes} (ignored pixels {eval_ignored_pixels}, dropped pixels {eval_dropped_pixels})"
                    )
                else:
                    code = "eval_class_dropped"
                    detail = (
                        f"class {cls.name!r} expected eval class {expected_eval} but is absent from evaluation "
                        f"(ignored pixels {eval_ignored_pixels}, dropped pixels {eval_dropped_pixels})"
                    )
            else:
                code = "eval_class_extra_or_partial"
                detail = (
                    f"class {cls.name!r} expected eval class {expected_eval} alone but observed eval classes "
                    f"{eval_classes} with ignored pixels {eval_ignored_pixels}, dropped pixels {eval_dropped_pixels}"
                )
            findings.append(
                _finding(
                    code,
                    detail,
                    raw_value=cls.raw_value,
                    class_name=cls.name,
                    extra={
                        "expected_eval": expected_eval,
                        "observed_eval_classes": eval_classes,
                        "eval_ignored_pixels": eval_ignored_pixels,
                        "eval_dropped_pixels": eval_dropped_pixels,
                    },
                )
            )

    for raw_ignored in decl.ignored_raw:
        mask = raw_at_output == raw_ignored
        present = bool(mask.any())
        pixels = int(mask.sum())
        region_processed = sorted(int(v) for v in np.unique(processed[mask]).tolist()) if present else []
        region_probe = {v: probe[v] for v in region_processed}
        loss_channels = sorted(
            {
                int(result["channel"])
                for result in region_probe.values()
                if result["supervised"] and result["channel"] is not None
            }
        )
        loss_error_values = sorted(v for v, result in region_probe.items() if result["loss_error"])
        region_assigned = assigned[mask] if present else np.array([], dtype=np.int64)
        eval_classes = sorted(int(v) for v in np.unique(region_assigned).tolist() if v >= 0) if present else []
        eval_ignored_pixels = int((region_assigned == -1).sum()) if present else 0
        eval_dropped_pixels = int((region_assigned == -2).sum()) if present else 0
        eval_pixels_by_class: dict[str, int] = {}
        if present:
            vals, counts = np.unique(region_assigned[region_assigned >= 0], return_counts=True)
            eval_pixels_by_class = {str(int(v)): int(c) for v, c in zip(vals.tolist(), counts.tolist(), strict=True)}
        entry = {
            "raw_value": int(raw_ignored),
            "role": "ignored",
            "class_name": None,
            "declared_target_id": int(decl.ignore_index),
            "declared_eval_id": None,
            "present": present,
            "pixels": pixels,
            "processed_values": region_processed,
            "loss_supervised_channels": loss_channels,
            "loss_ignored_values": sorted(
                v
                for v, result in region_probe.items()
                if result["reason"] == "ignore_sentinel" and not result["supervised"]
            ),
            "loss_error_values": loss_error_values,
            "eval_classes": eval_classes,
            "eval_ignored_pixels": eval_ignored_pixels,
            "eval_dropped_pixels": eval_dropped_pixels,
            "eval_pixels_by_class": eval_pixels_by_class,
        }
        mapping.append(entry)
        if not present:
            continue
        if region_processed != [int(decl.ignore_index)]:
            findings.append(
                _finding(
                    "ignored_raw_remapped",
                    f"declared-ignored raw value {raw_ignored} should map to ignore_index={decl.ignore_index} "
                    f"but observed processed values {region_processed}",
                    raw_value=raw_ignored,
                    extra={"expected_processed": [int(decl.ignore_index)], "observed_processed": region_processed},
                )
            )
        if loss_channels:
            findings.append(
                _finding(
                    "ignored_raw_supervised",
                    f"declared-ignored raw value {raw_ignored} is supervised into loss channel(s) {loss_channels} "
                    f"via processed values {region_processed}",
                    raw_value=raw_ignored,
                    extra={"supervised_channels": loss_channels, "observed_processed": region_processed},
                )
            )
        if loss_error_values:
            findings.append(
                _finding(
                    "ignored_raw_loss_out_of_range",
                    f"declared-ignored raw value {raw_ignored} produced label value(s) {loss_error_values} that are "
                    f"not loss ignore_index={ignore_loss} and outside 0..{num_classes_loss - 1}",
                    raw_value=raw_ignored,
                    extra={"loss_error_values": loss_error_values, "loss_ignore_index": ignore_loss},
                )
            )
        if eval_classes:
            findings.append(
                _finding(
                    "eval_ignored_raw_counted",
                    f"declared-ignored raw value {raw_ignored} is counted in eval class(es) {eval_classes}",
                    raw_value=raw_ignored,
                    extra={"observed_eval_classes": eval_classes},
                )
            )

    # Channel coverage by declared present classes.
    declared_supervised_channels: set[int] = set()
    processed_source_classes: dict[int, list[tuple[int, str]]] = {}
    for entry in mapping:
        if entry["role"] != "class" or not entry["present"]:
            continue
        declared_supervised_channels.update(entry["loss_supervised_channels"])
        for pv in entry["processed_values"]:
            processed_source_classes.setdefault(int(pv), []).append((int(entry["raw_value"]), str(entry["class_name"])))
    for channel in range(num_classes_decl):
        if channel not in declared_supervised_channels:
            owner = next(c for c in decl.classes if c.target_id == channel)
            findings.append(
                _finding(
                    "channel_unsupervised",
                    f"declared output channel {channel} ({owner.name!r}) receives no supervision from any declared class",
                    raw_value=owner.raw_value,
                    class_name=owner.name,
                    channel=channel,
                )
            )
    for pv, sources in sorted(processed_source_classes.items()):
        if len(sources) >= 2 and probe.get(pv, {}).get("supervised"):
            names = [name for _, name in sources]
            findings.append(
                _finding(
                    "class_collision",
                    f"multiple declared classes {names} map to the same supervised processed value {pv}",
                    channel=int(pv),
                    extra={"colliding_classes": names, "raw_values": [raw for raw, _ in sources]},
                )
            )
    # Eval class collisions across declared classes mapping to distinct expected eval ids.
    eval_sources: dict[int, list[str]] = {}
    for entry in mapping:
        if entry["role"] == "class" and entry["present"]:
            for ec in entry["eval_classes"]:
                eval_sources.setdefault(int(ec), []).append(str(entry["class_name"]))
    for ec, names in sorted(eval_sources.items()):
        if len(names) >= 2:
            expected_ids = {decl.class_by_name(n).resolved_eval_id() for n in names}
            if len(expected_ids) >= 2:
                findings.append(
                    _finding(
                        "eval_class_collision",
                        f"distinct declared classes {names} are counted as the same eval class {ec}",
                        extra={"eval_class": ec, "colliding_classes": names},
                    )
                )
    expected_eval_classes = [c.resolved_eval_id() for c in decl.classes]
    observed_eval_union = sorted({int(ec) for entry in mapping if entry["role"] == "class" and entry["present"] for ec in entry["eval_classes"]})
    for expected_ec in sorted(set(expected_eval_classes)):
        if expected_ec not in observed_eval_union and any(
            c.resolved_eval_id() == expected_ec and (raw_at_output == c.raw_value).any() for c in decl.classes
        ):
            names = [c.name for c in decl.classes if c.resolved_eval_id() == expected_ec and (raw_at_output == c.raw_value).any()]
            findings.append(
                _finding(
                    "eval_class_absent",
                    f"declared eval class {expected_ec} ({names}) receives no pixels in evaluation",
                    extra={"eval_class": expected_ec, "classes": names},
                )
            )

    def _finding_sort_key(item: dict[str, Any]):
        return (
            str(item.get("code", "")),
            int(item.get("raw_value", -1)),
            str(item.get("class_name", "")),
            int(item.get("channel", -1)),
            str(item.get("detail", "")),
        )

    findings = sorted(findings, key=_finding_sort_key)

    loss_affected = sorted(entry["class_name"] for entry in mapping if entry["role"] == "class" and _class_is_loss_affected(entry))
    affected_names: set[str] = set()
    for item in findings:
        if item.get("class_name"):
            affected_names.add(str(item["class_name"]))
        for name in item.get("colliding_classes", []) or []:
            affected_names.add(str(name))
        for name in item.get("classes", []) or []:
            affected_names.add(str(name))
    affected = sorted(affected_names)

    return TraceResult(
        declaration_name=decl.name,
        num_classes=decl.num_classes,
        declared_ignore_index=int(decl.ignore_index),
        config=export_config(norm),
        mapping=mapping,
        findings=findings,
        processed_values=processed_values,
        processed_in_range=processed_in_range,
        loss_error=loss_error,
        loss_probe=[probe[v] for v in processed_values],
        loss_affected_classes=loss_affected,
        affected_classes=affected,
        arrays={
            "raw": raw,
            "processed": processed,
            "raw_at_output": raw_at_output,
            "eval_assigned": assigned,
        },
        loss_probe_by_value=probe,
    )


def observed_loss_affected_classes(
    declaration: Declaration, trace_result: TraceResult, *, loss_override: dict[str, Any] | None = None
) -> tuple[list[str], dict[str, Any]]:
    """Observe affected declared classes using full-mask CrossEntropyLoss gradients.

    The loss settings come from the pipeline config unless ``loss_override`` is
    supplied (used by tests to inspect a loss-ignore-index mutation with a
    particular declaration mask).
    """
    decl = validate_declaration(declaration)
    loss = normalize_loss_config(loss_override if loss_override is not None else trace_result.config["loss"])
    processed = trace_result.arrays["processed"]
    raw_at_output = trace_result.arrays["raw_at_output"]
    gradient_result = full_gradient_oracle(processed, loss["num_classes"], loss["ignore_index"])
    affected: list[str] = []
    observations: list[dict[str, Any]] = []
    for cls in decl.classes:
        mask = raw_at_output == cls.raw_value
        if not mask.any():
            continue
        obs = observe_region(gradient_result["grad"], gradient_result["loss"], mask, loss["num_classes"])
        # observed loss participation: supervised iff gradient pattern shows a unique
        # negative channel (ignored regions have all-zero gradients).
        observed_supervised = bool(obs["observed_supervised"] is True)
        affected_flag = not (observed_supervised and obs["observed_channel"] == int(cls.target_id))
        if affected_flag:
            affected.append(cls.name)
        observations.append(
            {
                "class_name": cls.name,
                "raw_value": int(cls.raw_value),
                "target_id": int(cls.target_id),
                "observed_supervised": observed_supervised,
                "observed_channel": obs["observed_channel"],
                "observed_pattern": obs["observed_pattern"],
                "affected": bool(affected_flag),
            }
        )
    return sorted(affected), {"gradient": gradient_result, "observations": observations}
