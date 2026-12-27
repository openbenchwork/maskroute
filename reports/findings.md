# MaskRoute findings

Generated deterministically by `experiments/write_findings.py` from the checked-in
`reports/*.json` evidence produced by real CPU runs of Pillow, NumPy, Torchvision,
Hugging Face `SegformerImageProcessor`, and PyTorch `CrossEntropyLoss(reduction="none")`.
All masks are synthetic 64×64 or 128×128 PNGs / small tensors; no model weights,
pretrained image processors, datasets, or network resources were downloaded.

## Gate result

- `gate_passed`: **True**
- `all_success_passed`: **True**
- `kill_triggered`: **False**

| Criterion | Threshold | Observed | Passed |
|---|---|---|---|
| S1 | all 4 required conventions + Torchvision Cityscapes 19-class metadata match; PNG modes P and L; all real-run cases clean/correct | 5 conventions; Cityscapes training classes=19 (metadata match=True); ADE one-based classes=150; binary classes=2; custom8 classes=8; cases=40; PNG modes={'ade20k_style_one_based': ['L', 'P'], 'binary_background_foreground': ['L', 'P'], 'cityscapes_raw_ids': ['L', 'P'], 'cityscapes_train_ids': ['L', 'P'], 'custom_8class': ['L', 'P']}; all case checks=True | True |
| S2 | pytest tests/label_reduction passes (>=3 tests, 0 failed); all 3 required cases match predicted vs observed affected-class sets and delete class zero | hf_processor_class=SegformerImageProcessor; pytest passed=5, failed=0, errors=0; double_reduction_preconverted: match=True, class_zero_deleted=True, affected=150; inconsistent_loss_ignore_index: match=True, class_zero_deleted=True, affected=1; segformer_inappropriate_reduction: match=True, class_zero_deleted=True, affected=19 | True |
| S3 | unsafe=160 (5 mechanisms x 32), clean=80, detections>=156, false_positives<=1 | unsafe=160 across 5 mechanisms, clean=80; detections=160; false_positives=0; in-range silent detected=136; per_mechanism={'double_reduction': 32, 'eval_mapping_mismatch': 32, 'ignore_index_mismatch': 32, 'inappropriate_reduction': 32, 'mapping_shift_or_passthrough': 32} | True |
| S4 | region_count>=500, agreement_rate==1.0, valid nonignored regions all reduction='none' | regions=1736; agreement=1736 (100.0%); valid_nonignored=1584; ignored=152; valid reduction='none' failures=0 | True |
| S5 | cases=60, verified>=57, newly_ignored==0, valid_ignored_after==0, incorrect_recommended==0 | cases=60 unambiguous=60; verified repairs=60; newly ignored valid pixels=0; valid ignored after=0; incorrect recommended repairs=0; proposed config files missing=0, mismatched=0 | True |

| Kill criterion | Triggered | Observed |
|---|---|---|
| K1: Tool infers intended class meaning without declaration. | False | probes_passed=17/17; inferred API symbols=[]; all signatures require declaration=True; records missing declaration=0; derived inferred mappings=0 |
| K2: Tool only identifies out-of-range labels. | False | in-range silent unsafe detections=136 (threshold 80); detected unsafe total=160; only_out_of_range=False |
| K3: Tool fails to distinguish deliberately ignored background from accidentally deleted class. | False | matched pairs distinguished=8/8; deliberate ignored background zero findings=True; accidental class-zero deletion detected=True; identical pipeline for pair=True |

## What was run and observed

### S1 — label conventions and PNG encodings

- Conventions processed: 40 real pipeline cases across 5 declared conventions, 4 adapters × 2 PNG modes.
- Cityscapes metadata comes from pinned Torchvision 0.23.0+cpu (`torchvision.datasets.Cityscapes.classes`): 19 training classes, raw ids and void ids as declared.
- Both palette-indexed (`P`) and grayscale (`L`) PNGs were written, reopened with Pillow, checked for index round-trip (palette indices are not converted through RGB), and traced cleanly through Pillow, NumPy, Torchvision and HF `SegformerImageProcessor` adapters.

### S2 — concrete semantic failures

- `double_reduction_preconverted`: predicted affected set (150) equals observed affected set (150) = True; class zero `ade_class_001` processed=[255], loss channels=[], deleted=True.
- `inconsistent_loss_ignore_index`: predicted affected set (1) equals observed affected set (1) = True; class zero `road` processed=[0], loss channels=[], deleted=True.
- `segformer_inappropriate_reduction`: predicted affected set (19) equals observed affected set (19) = True; class zero `road` processed=[255], loss channels=[], deleted=True.
- Real tools: `transformers.SegformerImageProcessor` constructed locally with `do_reduce_labels` (SegformerImageProcessor) and `torch.nn.CrossEntropyLoss(reduction="none")` gradients for observed supervision.

### S3 — detection accuracy

- Unsafe configurations: 160 (5 mechanisms × 32); clean controls: 80.
- Detections: 160/160; false positives: 0/80.
- In-range silent unsafe configurations detected (all processed labels within loss range or ignore index and no CE error): 136.
- Per mechanism detected/total: {"double_reduction": {"detected": 32, "in_range_silent_detected": 32, "total": 32}, "eval_mapping_mismatch": {"detected": 32, "in_range_silent_detected": 32, "total": 32}, "ignore_index_mismatch": {"detected": 32, "in_range_silent_detected": 24, "total": 32}, "inappropriate_reduction": {"detected": 32, "in_range_silent_detected": 32, "total": 32}, "mapping_shift_or_passthrough": {"detected": 32, "in_range_silent_detected": 16, "total": 32}}.

### S4 — gradient oracle

- Diagnostic regions: 1736 across 40 clean pipeline cases; agreement: 1736/1736.
- Valid nonignored regions: 1584; ignored regions: 152.
- Every valid nonignored region used `CrossEntropyLoss(reduction="none")`: True; all regions: True.
- Observed patterns: nonignored pixels show nonzero gradient in all C logit channels with a unique negative channel equal to the predicted target; ignored pixels have all-zero gradients and zero loss.

### S5 — verified repairs

- 60 unambiguous declared-mapping cases; verified repairs: 60; newly ignored valid pixels: 0; valid declared-class pixels ignored after repair: 0; incorrect recommended repairs: 0.
- Proposed configs written to `reports/proposed/` and reloaded from disk for automatic real-pipeline reruns. Ambiguous declaration probes refused: 5/5 (recommendations: 0).

### Kill criteria

- K1 declaration enforcement: 17/17 probes refused inference; API inference symbols=[]; signatures requiring declaration={'propose_repair': True, 'trace_pipeline': True, 'verify_repair': True}.
- K2 in-range detection evidence: 136 unsafe cases with no out-of-range labels/CE error were still detected.
- K3 matched pairs: 8/8 distinguished deliberate ignored background from accidentally deleted class zero with identical processed labels.

## Prior art and honesty notes

- Hugging Face SegFormer documentation describes `do_reduce_labels` mapping class 0 to 255 and decrementing other labels; the S2 reproduction exercises this real pinned processor behavior.
- MMSegmentation documentation/FAQ documents `reduce_zero_label` and binary conventions; MMSegmentation issue #3617 is treated as motivating context, not as a confirmed single root cause.
- Torchvision Cityscapes metadata is the source of the 19-class raw-id/train-id/void mapping used in S1 and K3. `mask-dataset-audit` and similar validators already inspect PNG label values; MaskRoute's bounded contribution is end-to-end tracing through actual preprocessing, loss gradients, evaluation and verified mapping-config reruns, with declarations mandatory.
- Failure reproductions here reproduce documented/inherent library semantics and constructed pipeline misconfigurations; they are not claims of undiscovered library bugs.

## Bounded scope and limitations

- Only synthetic 64×64/128×128 label masks and small CPU tensors were run; no real image datasets, pretrained models, model weights, or processor downloads were used.
- Spatially destructive augmentations (crops/rotations that drop whole regions), arbitrary semantic redefinitions, annotation quality, and real training convergence are outside this gate.
- Configurations use integer 8-bit label PNGs; HF label masks are limited to 0..255 values by Pillow `L` encoding in this implementation.
- The tool requires an explicit class declaration and deliberately refuses undeclared pixel values instead of guessing class meaning.

