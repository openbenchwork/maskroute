#!/usr/bin/env python3
"""Render reports/findings.md deterministically from checked-in evidence reports."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from _common import REPORTS, load_report  # noqa: E402


def _fmt_observed(criterion: dict) -> str:
    obs = criterion["observed"]
    cid = criterion["id"]
    if cid == "S1":
        return (
            f"{obs['conventions']} conventions; Cityscapes training classes={obs['cityscapes_training_classes']} "
            f"(metadata match={obs['cityscapes_metadata_matches_torchvision']}); "
            f"ADE one-based classes={obs['ade_one_based_classes']}; binary classes={obs['binary_classes']}; "
            f"custom8 classes={obs['custom_8class_classes']}; cases={obs['total_cases']}; "
            f"PNG modes={obs['png_modes_by_convention']}; all case checks={obs['all_case_checks_passed']}"
        )
    if cid == "S2":
        parts = []
        for name, info in obs["cases"].items():
            parts.append(
                f"{name}: match={info.get('predicted_equals_observed')}, "
                f"class_zero_deleted={info.get('class_zero_deleted')}, affected={info.get('affected_count')}"
            )
        return (
            f"hf_processor_class={obs['real_hf_processor_class']}; "
            f"pytest passed={obs['pytest_passed']}, failed={obs['pytest_failed']}, errors={obs['pytest_errors']}; "
            + "; ".join(parts)
        )
    if cid == "S3":
        return (
            f"unsafe={obs['unsafe_total']} across {obs['mechanisms']} mechanisms, clean={obs['clean_total']}; "
            f"detections={obs['detections']}; false_positives={obs['false_positives']}; "
            f"in-range silent detected={obs['in_range_silent_detected']}; "
            f"per_mechanism={obs['per_mechanism_detected']}"
        )
    if cid == "S4":
        return (
            f"regions={obs['region_count']}; agreement={obs['agreement_count']} "
            f"({obs['agreement_rate']:.1%}); valid_nonignored={obs['valid_nonignored_regions']}; "
            f"ignored={obs['ignored_regions']}; valid reduction='none' failures="
            f"{obs['valid_nonignored_reduction_none_failures']}"
        )
    if cid == "S5":
        return (
            f"cases={obs['cases_total']} unambiguous={obs['unambiguous_declared_cases']}; "
            f"verified repairs={obs['verified_repairs']}; newly ignored valid pixels="
            f"{obs['newly_ignored_valid_pixels_total']}; valid ignored after="
            f"{obs['valid_pixels_ignored_after_total']}; incorrect recommended repairs="
            f"{obs['incorrect_recommended_repairs']}; proposed config files missing="
            f"{obs['proposed_config_files_missing']}, mismatched={obs['proposed_config_files_mismatched']}"
        )
    return str(obs)


def _fmt_kill(kill: dict) -> str:
    obs = kill["observed"]
    kid = kill["id"]
    if kid == "K1":
        return (
            f"probes_passed={obs['probes_passed']}/{obs['probes_total']}; "
            f"inferred API symbols={obs['inferred_mapping_api_symbols']}; "
            f"all signatures require declaration={obs['all_signatures_require_declaration']}; "
            f"records missing declaration={obs['records_missing_declaration']}; "
            f"derived inferred mappings={obs['derived_inferred_mappings']}"
        )
    if kid == "K2":
        return (
            f"in-range silent unsafe detections={obs['in_range_silent_detected']} "
            f"(threshold {obs['threshold_in_range_silent_detected']}); "
            f"detected unsafe total={obs['detected_unsafe_total']}; only_out_of_range={obs['only_out_of_range']}"
        )
    if kid == "K3":
        return (
            f"matched pairs distinguished={obs['pairs_distinguished']}/{obs['pairs_total']}; "
            f"deliberate ignored background zero findings={obs['deliberate_background_zero_findings']}; "
            f"accidental class-zero deletion detected={obs['accidental_class_zero_deletion_detected']}; "
            f"identical pipeline for pair={obs['pipeline_identical_all']}"
        )
    return str(obs)


def main() -> int:
    coverage = load_report("coverage.json")
    label_reduction = load_report("label_reduction.json")
    detection = load_report("detection.json")
    gradient_oracle = load_report("gradient_oracle.json")
    repairs = load_report("repairs.json")
    discrimination = load_report("discrimination.json")
    enforcement = load_report("declaration_enforcement.json")
    gate = load_report("gate.json")

    lines = [
        "# MaskRoute findings",
        "",
        "Generated deterministically by `experiments/write_findings.py` from the checked-in",
        "`reports/*.json` evidence produced by real CPU runs of Pillow, NumPy, Torchvision,",
        "Hugging Face `SegformerImageProcessor`, and PyTorch `CrossEntropyLoss(reduction=\"none\")`.",
        "All masks are synthetic 64×64 or 128×128 PNGs / small tensors; no model weights,",
        "pretrained image processors, datasets, or network resources were downloaded.",
        "",
        "## Gate result",
        "",
        f"- `gate_passed`: **{gate['gate_passed']}**",
        f"- `all_success_passed`: **{gate['all_success_passed']}**",
        f"- `kill_triggered`: **{gate['kill_triggered']}**",
        "",
        "| Criterion | Threshold | Observed | Passed |",
        "|---|---|---|---|",
    ]
    for criterion in gate["criteria"]:
        lines.append(
            f"| {criterion['id']} | {criterion['threshold']} | {_fmt_observed(criterion)} | {criterion['passed']} |"
        )
    lines.extend(
        [
            "",
            "| Kill criterion | Triggered | Observed |",
            "|---|---|---|",
        ]
    )
    for kill in gate["kill_criteria"]:
        lines.append(f"| {kill['id']}: {kill['description']} | {kill['triggered']} | {_fmt_kill(kill)} |")

    lines.extend(
        [
            "",
            "## What was run and observed",
            "",
            "### S1 — label conventions and PNG encodings",
            "",
            f"- Conventions processed: {coverage['total_cases']} real pipeline cases across "
            f"{len(coverage['conventions'])} declared conventions, 4 adapters × 2 PNG modes.",
            f"- Cityscapes metadata comes from pinned Torchvision {coverage['torchvision_version']} "
            f"(`torchvision.datasets.Cityscapes.classes`): {coverage['cityscapes_training_class_count']} "
            f"training classes, raw ids and void ids as declared.",
            "- Both palette-indexed (`P`) and grayscale (`L`) PNGs were written, reopened with Pillow, checked for "
            "index round-trip (palette indices are not converted through RGB), and traced cleanly through Pillow, "
            "NumPy, Torchvision and HF `SegformerImageProcessor` adapters.",
            "",
            "### S2 — concrete semantic failures",
            "",
        ]
    )
    for name, case in label_reduction["cases"].items():
        lines.append(
            f"- `{name}`: predicted affected set ({len(case['predicted_affected_classes'])}) equals observed "
            f"affected set ({len(case['observed_affected_classes'])}) = {case['predicted_equals_observed']}; "
            f"class zero `{case['class_zero_name']}` processed={case['class_zero_processed_values']}, "
            f"loss channels={case['class_zero_loss_supervised_channels']}, "
            f"deleted={case['class_zero_deleted']}."
        )
    lines.extend(
        [
            "- Real tools: `transformers.SegformerImageProcessor` constructed locally with "
            f"`do_reduce_labels` ({label_reduction['hf_processor_class']}) and "
            "`torch.nn.CrossEntropyLoss(reduction=\"none\")` gradients for observed supervision.",
            "",
            "### S3 — detection accuracy",
            "",
            f"- Unsafe configurations: {detection['summary']['unsafe_total']} (5 mechanisms × 32); "
            f"clean controls: {detection['summary']['clean_total']}.",
            f"- Detections: {detection['summary']['detections']}/{detection['summary']['unsafe_total']}; "
            f"false positives: {detection['summary']['false_positives']}/{detection['summary']['clean_total']}.",
            f"- In-range silent unsafe configurations detected (all processed labels within loss range or ignore "
            f"index and no CE error): {detection['summary']['in_range_silent_detected']}.",
            f"- Per mechanism detected/total: {json_inline(detection['summary']['per_mechanism'])}.",
            "",
            "### S4 — gradient oracle",
            "",
            f"- Diagnostic regions: {gradient_oracle['region_count']} across {len(gradient_oracle['cases'])} "
            f"clean pipeline cases; agreement: {gradient_oracle['agreement_count']}/"
            f"{gradient_oracle['region_count']}.",
            f"- Valid nonignored regions: {gradient_oracle['valid_nonignored_regions']}; ignored regions: "
            f"{gradient_oracle['ignored_regions']}.",
            f"- Every valid nonignored region used `CrossEntropyLoss(reduction=\"none\")`: "
            f"{gradient_oracle['valid_nonignored_all_reduction_none']}; all regions: "
            f"{gradient_oracle['all_regions_reduction_none']}.",
            "- Observed patterns: nonignored pixels show nonzero gradient in all C logit channels with a unique "
            "negative channel equal to the predicted target; ignored pixels have all-zero gradients and zero loss.",
            "",
            "### S5 — verified repairs",
            "",
            f"- {repairs['cases_total']} unambiguous declared-mapping cases; verified repairs: "
            f"{repairs['verified_repairs']}; newly ignored valid pixels: "
            f"{repairs['newly_ignored_valid_pixels_total']}; valid declared-class pixels ignored after repair: "
            f"{repairs['valid_pixels_ignored_after_total']}; incorrect recommended repairs: "
            f"{repairs['incorrect_recommended_repairs']}.",
            f"- Proposed configs written to `reports/proposed/` and reloaded from disk for automatic real-pipeline "
            f"reruns. Ambiguous declaration probes refused: {repairs['ambiguous_probes_refused']}/"
            f"{repairs['ambiguous_probes_total']} (recommendations: {repairs['ambiguous_recommendations']}).",
            "",
            "### Kill criteria",
            "",
            f"- K1 declaration enforcement: {enforcement['probes_passed']}/{enforcement['probes_total']} probes "
            f"refused inference; API inference symbols={enforcement['inferred_mapping_api_symbols']}; "
            f"signatures requiring declaration={enforcement['signature_requires_declaration']}.",
            f"- K2 in-range detection evidence: {detection['summary']['in_range_silent_detected']} unsafe cases "
            f"with no out-of-range labels/CE error were still detected.",
            f"- K3 matched pairs: {discrimination['pairs_ok']}/{discrimination['pairs_total']} distinguished "
            f"deliberate ignored background from accidentally deleted class zero with identical processed labels.",
            "",
            "## Prior art and honesty notes",
            "",
            "- Hugging Face SegFormer documentation describes `do_reduce_labels` mapping class 0 to 255 and "
            "decrementing other labels; the S2 reproduction exercises this real pinned processor behavior.",
            "- MMSegmentation documentation/FAQ documents `reduce_zero_label` and binary conventions; "
            "MMSegmentation issue #3617 is treated as motivating context, not as a confirmed single root cause.",
            "- Torchvision Cityscapes metadata is the source of the 19-class raw-id/train-id/void mapping used in "
            "S1 and K3. `mask-dataset-audit` and similar validators already inspect PNG label values; MaskRoute's "
            "bounded contribution is end-to-end tracing through actual preprocessing, loss gradients, evaluation "
            "and verified mapping-config reruns, with declarations mandatory.",
            "- Failure reproductions here reproduce documented/inherent library semantics and constructed pipeline "
            "misconfigurations; they are not claims of undiscovered library bugs.",
            "",
            "## Bounded scope and limitations",
            "",
            "- Only synthetic 64×64/128×128 label masks and small CPU tensors were run; no real image datasets, "
            "pretrained models, model weights, or processor downloads were used.",
            "- Spatially destructive augmentations (crops/rotations that drop whole regions), arbitrary semantic "
            "redefinitions, annotation quality, and real training convergence are outside this gate.",
            "- Configurations use integer 8-bit label PNGs; HF label masks are limited to 0..255 values by Pillow "
            "`L` encoding in this implementation.",
            "- The tool requires an explicit class declaration and deliberately refuses undeclared pixel values "
            "instead of guessing class meaning.",
            "",
        ]
    )
    (REPORTS / "findings.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote reports/findings.md")
    return 0


def json_inline(obj) -> str:
    import json

    return json.dumps(obj, sort_keys=True)


if __name__ == "__main__":
    raise SystemExit(main())
