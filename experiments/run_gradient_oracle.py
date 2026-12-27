#!/usr/bin/env python3
"""Run full-mask CE gradient oracle over >=500 diagnostic regions (S4)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import write_report  # noqa: E402

from maskroute.adapters import ADAPTERS  # noqa: E402
from maskroute.datasets import built_in_conventions, diagnostic_mask, encode_png  # noqa: E402
from maskroute.loss import full_gradient_oracle, observe_region  # noqa: E402
from maskroute.scenarios import convention_clean_config  # noqa: E402
from maskroute.trace import trace_pipeline  # noqa: E402


def _predicted_supervision(entry: dict) -> tuple[bool, int | None]:
    channels = entry["loss_supervised_channels"]
    if channels:
        return True, int(channels[0])
    return False, None


def main() -> int:
    regions: list[dict] = []
    cases: list[dict] = []
    for convention in built_in_conventions():
        declaration = convention.declaration
        raw_mask = diagnostic_mask(declaration, convention.size)
        for adapter in ADAPTERS:
            for png_mode in ("L", "P"):
                case_id = f"{convention.convention_id}__{adapter}__{png_mode}"
                image = encode_png(raw_mask, png_mode)
                config = convention_clean_config(convention.kind, adapter, declaration.num_classes)
                trace = trace_pipeline(image, declaration, config)
                if trace.findings:
                    raise RuntimeError(f"oracle case {case_id} unexpectedly has preprocessing findings: {trace.findings[:2]}")
                loss_cfg = config["loss"]
                gradient = full_gradient_oracle(
                    trace.arrays["processed"], loss_cfg["num_classes"], loss_cfg["ignore_index"]
                )
                if gradient["reduction"] != "none":
                    raise RuntimeError("gradient oracle must use reduction='none'")
                raw_at_output = trace.arrays["raw_at_output"]
                case_region_count = 0
                for entry in trace.mapping:
                    raw_value = int(entry["raw_value"])
                    mask = raw_at_output == raw_value
                    obs = observe_region(
                        gradient["grad"], gradient["loss"], mask, loss_cfg["num_classes"]
                    )
                    predicted_supervised, predicted_channel = _predicted_supervision(entry)
                    observed_supervised = bool(obs["observed_supervised"] is True)
                    observed_channel = int(obs["observed_channel"]) if observed_supervised else None
                    if predicted_supervised:
                        agreement = bool(
                            observed_supervised
                            and observed_channel == predicted_channel
                            and obs["observed_nonzero_grad"]
                            and obs["observed_all_channels_nonzero"]
                        )
                    else:
                        agreement = bool(
                            (not observed_supervised)
                            and obs["observed_zero_grad"]
                            and not obs["observed_nonzero_grad"]
                        )
                    region = {
                        "id": f"{case_id}__raw{raw_value}",
                        "case_id": case_id,
                        "dataset": convention.convention_id,
                        "adapter": adapter,
                        "png_mode": png_mode,
                        "role": entry["role"],
                        "class_name": entry["class_name"],
                        "raw_value": raw_value,
                        "declared_target_id": entry["declared_target_id"],
                        "predicted_supervised": predicted_supervised,
                        "predicted_channel": predicted_channel,
                        "observed_supervised": observed_supervised,
                        "observed_channel": observed_channel,
                        "observed_pattern": obs["observed_pattern"],
                        "observed_nonzero_grad": bool(obs["observed_nonzero_grad"]),
                        "observed_zero_grad": bool(obs["observed_zero_grad"]),
                        "observed_all_channels_nonzero": bool(obs["observed_all_channels_nonzero"]),
                        "observed_negative_channels": obs["observed_negative_channels"],
                        "loss_reduction": gradient["reduction"],
                        "pixels": int(obs["pixels"]),
                        "agreement": agreement,
                    }
                    regions.append(region)
                    case_region_count += 1
                cases.append(
                    {
                        "case_id": case_id,
                        "dataset": convention.convention_id,
                        "adapter": adapter,
                        "png_mode": png_mode,
                        "num_classes": declaration.num_classes,
                        "ignore_index": declaration.ignore_index,
                        "processed_values": trace.processed_values,
                        "preprocess_findings_count": len(trace.findings),
                        "loss_reduction": gradient["reduction"],
                        "regions": case_region_count,
                    }
                )
    agreement_count = sum(1 for r in regions if r["agreement"])
    valid_regions = [r for r in regions if r["predicted_supervised"]]
    ignored_regions = [r for r in regions if not r["predicted_supervised"]]
    report = {
        "loss_function": "torch.nn.CrossEntropyLoss",
        "loss_reduction": "none",
        "logits": "synthetic zeros (1, C, H, W) with requires_grad=True",
        "cases": cases,
        "region_count": len(regions),
        "agreement_count": agreement_count,
        "all_agree": bool(agreement_count == len(regions)),
        "valid_nonignored_regions": len(valid_regions),
        "ignored_regions": len(ignored_regions),
        "valid_nonignored_all_reduction_none": all(r["loss_reduction"] == "none" for r in valid_regions),
        "all_regions_reduction_none": all(r["loss_reduction"] == "none" for r in regions),
        "regions": regions,
    }
    write_report("gradient_oracle.json", report)
    print(
        f"wrote gradient_oracle.json: {len(regions)} regions, {agreement_count} agree, "
        f"{len(valid_regions)} valid, {len(ignored_regions)} ignored"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
