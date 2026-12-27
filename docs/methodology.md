# MaskRoute methodology

## Purpose and scope

MaskRoute answers a downstream question that dataset value validation cannot:
after a segmentation label PNG is decoded, transformed by preprocessing, passed
to a loss, and consumed by evaluation, do the original declared classes still
supervise the intended output channels and evaluation classes?

The scope is deliberately bounded and local: synthetic 64×64/128×128 label PNGs
and small CPU tensors, CPU-only Pillow, NumPy, Torchvision, Hugging Face
`SegformerImageProcessor` and PyTorch `CrossEntropyLoss`. No images, datasets,
model weights, pretrained processor files, or network resources are used.

## Mandatory declaration

Class meaning is never inferred. A `Declaration` explicitly lists, for every
class:

- `name`
- `raw_value` (source PNG pixel value, palette index or grayscale value)
- `target_id` (intended loss/softmax channel, contiguous `0..C-1`)
- `eval_id` (intended evaluation class, default `target_id`)

plus `ignored_raw` (source raw values intentionally treated as ignore/void/
background) and a single `ignore_index` sentinel. Validation rejects missing
declarations, dataset-name shorthands, duplicate raw values/names, noncontiguous
target/eval ids, overlap between class raw values and `ignored_raw`, out-of-range
raw values, and an `ignore_index` that collides with a valid `target_id`.
Images containing raw pixel values not present in the declaration raise
`UndeclaredValueError` instead of being mapped heuristically.

This design makes deliberately ignored background distinguishable from an
accidentally deleted class: the declaration says which raw value is intended to
be ignored. Two pipelines with identical processed labels can be judged clean or
unsafe depending on that declaration.

## Diagnostic masks and PNG encoding

`diagnostic_mask(declaration, size)` creates a deterministic grid of 8×8 tiles:
every declared class raw value and every declared ignored raw value occupies at
least one tile (64 pixels at 64×64, 128×128 for the 150-class ADE20K-style
convention). PNGs can be written in two modes:

- **Palette-indexed (`P`)**: `Image.new("P")` + `putpalette` + `putdata`; when
  reopened, `np.asarray(image)` returns palette indices, preserving raw values.
  Converting `P` through RGB/`L` would corrupt label values; MaskRoute reads
  indices directly and tests that distinction.
- **Grayscale (`L`)**: 8-bit grayscale pixel values.

Both modes are tested across all built-in conventions and adapters.

## Real preprocessing adapters

A normalized pipeline config contains `preprocess.adapter` in
`pillow | numpy | torchvision | hf_segformer`:

- **Pillow**: decodes the label image, applies an explicit LUT with
  `Image.point` (mode `L`) and optional nearest-neighbor `Image.resize`.
- **NumPy**: applies LUT indexing and nearest-neighbor index resize.
- **Torchvision**: label tensor LUT indexing and nearest resize via
  `torchvision.transforms.v2.functional.resize(..., InterpolationMode.NEAREST)`.
- **HF SegformerImageProcessor**: constructed locally with
  `do_resize`, `size`, `do_reduce_labels`, `do_rescale=False`,
  `do_normalize=False`; called with a synthetic RGB image and the label mask
  (mode `L`) to obtain `labels`. No `from_pretrained` or hub access is used.
  An explicit pre-LUT can be applied to the mask before the processor call so a
  real `do_reduce_labels=True` pass can represent double reduction of
  preconverted labels.

Each pass also computes spatial alignment by applying the same geometry (resize)
to the raw mask without a semantic LUT. That maps every output pixel back to its
source raw value so regions can be attributed even when resized.

## Loss supervision via real gradients

Supervision is not inferred from config metadata alone. For every distinct
processed label value appearing in the mask, MaskRoute builds a tiny synthetic
logits tensor `(1, C, N)` with `requires_grad=True`, calls real
`torch.nn.CrossEntropyLoss(ignore_index=..., reduction="none")`, and
backdifferentiates:

- ignored labels (`label == ignore_index`) have zero gradient in every channel
  and zero loss; they do not participate;
- valid labels have nonzero gradient in all channels, with exactly one negative
  channel equal to the label (softmax probability minus one for the target, plus
  positive probabilities on all other channels);
- out-of-range labels not equal to `ignore_index` are recorded as
  `loss_error` (PyTorch CE raises on them, verified in tests).

The full gradient oracle (`experiments/run_gradient_oracle.py`) applies this to
whole masks with `reduction="none"`, observes each diagnostic region's gradient
pattern, and compares it with the mapping matrix prediction. A region agrees
when predicted supervised channel equals observed unique negative channel with
nonzero gradients in all channels, or predicted ignored equals all-zero
gradients and zero loss. All 1736 checked-in regions agree (1584 valid
nonignored, 152 ignored), and every valid nonignored region used
`reduction="none"`.

## Evaluation adapter

`ConfusionMatrixAdapter(num_classes, ignore_index, label_map)` maps processed
targets to eval classes: explicit `label_map` first, then `ignore_index -> -1`,
in-range values to themselves, and other values/negative mapped entries to `-2`
(dropped/out-of-range). `update(preds, targets)` accumulates a K×K matrix over
assigned pixels. Tracing runs a perfect-prediction pass to verify which eval
class receives each raw region and whether ignored raw pixels leak into metrics.

## Mapping matrix and findings

For every declared raw value the mapping matrix records observed processed
value(s), loss supervised channel(s), ignored/out-of-range values, eval
class(es), pixel counts, and per-class eval pixel counts. Findings are emitted
by comparing observations to the declaration and config:

- `class_remapped`, `class_deleted_from_loss`, `class_wrong_supervised_channel`,
  `class_partial_supervision`, `class_loss_out_of_range`
- `channel_unsupervised`, `class_collision`
- `ignored_raw_remapped`, `ignored_raw_supervised`, `ignored_raw_loss_out_of_range`
- `loss_num_classes_mismatch`, `loss_ignore_index_mismatch`,
  `loss_ignore_collides_valid_class`
- `eval_num_classes_mismatch`, `eval_ignore_index_mismatch`,
  `eval_class_remapped`, `eval_class_dropped`, `eval_class_extra_or_partial`,
  `eval_ignored_raw_counted`, `eval_class_collision`, `eval_class_absent`

This includes silent in-range failures (remaps, shifts, collisions, ignore
leaks, eval-only errors), not only out-of-range labels.

## Detection matrix (S3)

- **160 unsafe configurations** = 5 mechanisms × 4 variants × 4 adapters ×
  2 PNG modes, with deterministic parameters (including nearest resize variants).
  Mechanisms: inappropriate reduction, double reduction, ignore-index mismatch,
  mapping shift/collision/raw passthrough, evaluation mapping mismatch.
- **80 clean controls** = 5 conventions × 4 adapters × 2 PNG modes × 2 resize
  variants (no resize and half-size nearest resize).
- Detection is derived strictly from non-empty findings; the oracle is generation
  metadata. Observed: 160/160 detections, 0/80 false positives, and 136 detected
  unsafe cases where every processed label is within loss range or the ignore
  sentinel and PyTorch CE produces no out-of-range error.

## Repairs (S5)

`propose_repair(declaration, config)` derives a canonical config solely from the
declaration: it preserves the adapter and geometric resize, uses
`use_declared_lut=True` with `do_reduce_labels=False` (HF pre-LUT canonical map
then processor passthrough), loss `num_classes=C`, `ignore_index=declaration.
ignore_index`, `reduction="none"`, and eval identity mapping with the declared
ignore index. `verify_repair` reruns both original and proposed configs on the
same real mask and computes:

- `valid_pixels_total`: pixels whose source raw value is a declared class;
- `valid_pixels_supervised_after`: valid pixels whose processed value is the
  declared target and real CE gradient supervision is at that target channel;
- `valid_pixels_ignored_after`: valid pixels whose processed value is ignored by
  the loss;
- `newly_ignored_valid_pixels`: valid pixels ignored after repair that were not
  ignored before;
- `newly_unsupervised_or_ignored_valid_pixels`: valid pixels not ignored before
  that lose correct target supervision after repair.

A repair is verified only when the rerun has zero findings, all valid pixels are
supervised at their declared targets, and both newly-ignored/newly-unsupervised
counts are zero. The 60 selected cases span all five mechanisms, adapters and
PNG modes; each proposed config is written under `reports/proposed/`, reloaded
from disk and rerun. Observed: 60/60 verified, 0 newly ignored valid pixels, 0
incorrect recommended repairs. Five ambiguous/invalid declaration probes are
refused (no recommendation).

## Kill criteria enforcement

- **K1**: API signatures require `declaration`; 17 probes (None, dataset name,
  empty/invalid declarations, undeclared pixel value, repair calls, CLI missing
  `--declaration`) all raise/refuse; no public API symbol with "infer".
- **K2**: 136 detected unsafe configurations are in-range silent failures
  (threshold ≥80), so the tool is not merely an out-of-range label checker.
- **K3**: 8 matched pairs (4 adapters × 2 PNG modes) share an identical mask,
  identical preprocessing config and identical processed label hash; declaring
  raw 0 deliberately ignored yields zero findings, while declaring raw 0 as
  `class_0` with target 0 under reduction yields an explicit
  `class_deleted_from_loss` finding for class zero (and ignored-raw leak
  findings for the shifted raw 8).

## Reproducibility

All report generators are deterministic (fixed seeds/order, no timestamps or
timings), write JSON with sorted keys, and are run by
`experiments/run_all.py`. `experiments/check_gate.py` runs
`pytest -q tests/label_reduction`, recomputes every criterion and kill check
from the report records (including config-file reload equality for S5), and
writes `reports/gate.json`. CI's live job regenerates all reports and diffs
them; the offline job runs lint, offline tests, gate freshness and build.
