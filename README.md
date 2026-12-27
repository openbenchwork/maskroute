# MaskRoute

Trace every semantic-segmentation class from original PNG pixel values through
the actual preprocessing callable, PyTorch loss and evaluation adapter; detect
silent class deletion, remapping, double reduction and ignore-index mismatch;
then emit a declaration-derived mapping config and verify the repair by rerunning
the real pipeline.

MaskRoute is a small, CPU-only Python library and CLI. It never guesses what a
raw pixel value means: every trace and repair requires an **explicit class
declaration**. Synthetic 64×64 / 128×128 masks and tiny tensors are enough to
verify a real pipeline; no model weights or pretrained processor downloads are
used.

## Pre-registered gate snapshot

The gate criteria in [`GATE.md`](GATE.md) were copied from the batch proposal
before implementation. The checked-in result in [`reports/gate.json`](reports/gate.json)
is **`gate_passed: true`**, with no kill criterion triggered:

| Criterion | Result | Observed |
|---|---|---|
| S1 coverage | PASS | 5 declared conventions (19 Torchvision Cityscapes training classes + raw IDs, 150-class ADE20K-style one-based, binary background/foreground, 8-class custom), 40 clean real-adapter cases, both palette-indexed (`P`) and grayscale (`L`) PNGs |
| S2 concrete failures | PASS | `pytest -q tests/label_reduction`: 5 passed, 0 failed; real `SegformerImageProcessor` + PyTorch CE; predicted affected sets equal observed gradient-affected sets (19 shift-affected classes, 150 double-reduced classes, `road` only for ignore-index collision); class zero disappears in all three |
| S3 detection | PASS | 160/160 unsafe configurations detected across 5 mechanisms (32 each) and 0/80 false positives; 136 detected unsafe cases are in-range silent failures with no out-of-range labels or CE error |
| S4 gradient oracle | PASS | 1736/1736 diagnostic regions agree (100%); 1584 valid nonignored regions all use `CrossEntropyLoss(reduction="none")`; 152 ignored regions have all-zero gradients |
| S5 verified repairs | PASS | 60/60 verified repairs on unambiguous declarations; 0 newly ignored valid pixels; 0 valid declared-class pixels ignored after repair; 0 incorrect recommended repairs; proposed configs reloaded from `reports/proposed/` and rerun, 0 missing/mismatched |
| K1 no inference | not triggered | 17/17 declaration-enforcement probes refused; no inference API symbols; required `declaration` parameters on `trace_pipeline`, `propose_repair`, `verify_repair`; 0 records missing declarations |
| K2 not only out-of-range | not triggered | 136 in-range silent unsafe detections (threshold 80) |
| K3 deliberate ignore vs accidental deletion | not triggered | 8/8 matched pairs distinguished with identical processing: deliberate ignored background raw 0 gives zero findings, declaring raw 0 as a class and reducing deletes class zero and is flagged |

The exact evidence lives in `reports/coverage.json`, `reports/label_reduction.json`,
`reports/detection.json`, `reports/gradient_oracle.json`, `reports/repairs.json`,
`reports/declaration_enforcement.json`, `reports/discrimination.json`,
`reports/findings.md`, the HTML overlays in `reports/overlays/`, and the 60
proposed configs in `reports/proposed/`. All checked-in reports are regenerated
deterministically by `uv run python experiments/run_all.py`.

## Quick start

Pinned environment (Python 3.12.13):

```bash
uv sync --locked --extra dev
uv run pytest -q                      # 79 tests (full; real CPU libs)
uv run pytest -q -m "not live"        # fast offline/unit subset
uv run ruff check .
uv run python experiments/run_all.py  # regenerate all reports + gate.json
uv run python experiments/check_gate.py
```

CLI trace / repair example:

```bash
# Generate a diagnostic indexed PNG containing a labelled region for every declared value
uv run maskroute diagnostic-png \
  --declaration examples/cityscapes_train_ids_declaration.json \
  --out /tmp/diag.png --mode P

# Clean HF Segformer pipeline: no findings, exit 0
uv run maskroute check \
  --image /tmp/diag.png \
  --declaration examples/cityscapes_train_ids_declaration.json \
  --config examples/hf_clean_config.json \
  --html /tmp/overlay.html

# Inappropriate do_reduce_labels=True: findings and exit 1
uv run maskroute check \
  --image /tmp/diag.png \
  --declaration examples/cityscapes_train_ids_declaration.json \
  --config examples/hf_unsafe_reduction_config.json

# Propose a canonical config from the declaration, write it, reload it and verify

uv run maskroute repair \
  --image /tmp/diag.png \
  --declaration examples/cityscapes_train_ids_declaration.json \
  --config examples/hf_unsafe_reduction_config.json \
  --out-config /tmp/proposed.json --html /tmp/repaired.html
```

Python API:

```python
from maskroute import (
    ConfusionMatrixAdapter,
    built_in_convention_map,
    diagnostic_mask,
    encode_png,
    propose_repair,
    trace_pipeline,
    verify_repair,
)

decl = built_in_convention_map()["cityscapes_train_ids"].declaration
image = encode_png(diagnostic_mask(decl, 64), "P")
config = {
    "preprocess": {
        "adapter": "hf_segformer",
        "lut": None,
        "use_declared_lut": False,
        "do_reduce_labels": True,
        "resize": None,
    },
    "loss": {"num_classes": 19, "ignore_index": 255, "reduction": "none"},
    "eval": {"num_classes": 19, "ignore_index": 255, "label_map": None},
}
trace = trace_pipeline(image, decl, config)
assert trace.findings and "road" in trace.loss_affected_classes
proposal = propose_repair(decl, config)
assert verify_repair(image, decl, config, proposal)["verified"]
```

The declaration JSON format is:

```json
{
  "name": "cityscapes_train_ids",
  "classes": [
    {"name": "road", "raw_value": 0, "target_id": 0, "eval_id": 0}
  ],
  "ignored_raw": [255],
  "ignore_index": 255
}
```

A pipeline config has three sections: `preprocess` (`adapter` in `pillow`,
`numpy`, `torchvision`, `hf_segformer`; optional explicit `lut`,
`use_declared_lut`, `do_reduce_labels` for HF, `resize: [h, w]`), `loss`
(`num_classes`, `ignore_index`, `reduction: "none"`), and `eval` (`num_classes`,
`ignore_index`, optional `label_map`).

## What MaskRoute traces

For every declared class raw value and declared ignored raw value, the mapping
matrix records:

- observed processed target values after the real preprocessing callable;
- loss participation and supervised output channel(s), determined by
  differentiating real `torch.nn.CrossEntropyLoss(reduction="none")` with
  respect to synthetic logits;
- evaluation class assignment and ignored/dropped pixel counts through the
  confusion-matrix adapter.

Findings are derived by comparing the observed pipeline against the explicit
declaration: remapped classes, deleted classes, wrong supervised channels,
unsupervised channels, class collisions, ignored raw values that leak into
supervision or evaluation, ignore-index mismatches/collisions, evaluation drops
and remaps, and out-of-range loss targets. The analyzer does not depend on
whether a label is out of range (136/160 unsafe configurations are in-range
silent remaps/deletions/ignore leaks).

Supported real adapters: Pillow (`Image.point`, nearest resize), NumPy, Torchvision
`transforms.v2.functional.resize` nearest, and Hugging Face
`SegformerImageProcessor` constructed locally with `do_reduce_labels` and
`.preprocess`/`__call__`; loss is PyTorch `CrossEntropyLoss`; evaluation is a
small `ConfusionMatrixAdapter`.

## Detection mechanisms exercised

The 160 unsafe configurations cover five mechanisms × 4 variants × 4 adapters ×
2 PNG modes:

1. **Inappropriate reduction** (`do_reduce_labels=True` / reduce-zero on 0-based
   labels): class 0 becomes ignore 255 and classes shift down.
2. **Double reduction** of preconverted labels (one-based raw masks pre-converted
   then reduced again, including real HF `do_reduce_labels` on preconverted PIL
   labels; trainIds reduced twice).
3. **Ignore-index mismatch / collision**: loss `ignore_index=0` deleting class 0,
   preprocessing writing class 0 for ignored background, or wrong ignore sentinel
   leaking ignored pixels into a supervised channel.
4. **Mapping shift / collision / raw passthrough**: downward shift with class
   0/1 collision, merged foreground, ADE one-based passthrough without reduction,
   Cityscapes raw IDs passed without raw-to-train mapping.
5. **Evaluation mapping mismatch**: dropped classes via `label_map` / smaller
   `num_classes`, eval ignore collision with class 0, swapped eval classes.

## Prior art and limitations

Closest prior art and conventions:

- [Hugging Face SegFormer documentation](https://huggingface.co/docs/transformers/model_doc/segformer)
  for `do_reduce_labels`.
- [MMSegmentation FAQ](https://mmsegmentation.readthedocs.io/en/latest/notes/faq.html)
  for `reduce_zero_label` and binary conventions, and
  [MMSegmentation #3617](https://github.com/open-mmlab/mmsegmentation/issues/3617)
  as motivating context (the issue does not establish a confirmed root cause).
- [Torchvision Cityscapes metadata](https://github.com/pytorch/vision/blob/main/torchvision/datasets/cityscapes.py)
  for the real 19-class raw-ID/train-ID/void mapping used in this project.
- [mask-dataset-audit](https://github.com/B-jack7/mask-dataset-audit) already
  checks PNG datasets for invalid labels, missing pairs and related problems.
  MaskRoute's bounded contribution is tracing actual preprocessing/loss/eval
  pipelines end to end, using a real gradient oracle and declaration-derived
  repairs that are rerun and verified. It is distinct from the occupied
  `cropdebt` project (geometric cropping visibility/partial labels).

Honest scope/limitations:

- Only synthetic 64×64/128×128 label masks, small tensors and CPU execution
  were run. No real image datasets, model weights or pretrained processor
  downloads were used.
- The S2 reproductions demonstrate documented library semantics applied through
  misconfigured pipelines (class-zero deletion, double reduction, ignore-index
  collision); they are not claims of previously unknown library defects.
- Spatially destructive augmentations that drop whole regions, arbitrary
  semantic class redefinitions, annotation quality, and training convergence are
  outside this MVP.
- HF label masks are 8-bit (0..255) Pillow `L` inputs; declarations are mandatory
  and undeclared pixel values are rejected rather than inferred.
- All success/kill criteria are locally measurable; distribution/adoption is
  post-release only and not part of the gate.

## Repository layout

- `GATE.md` — pre-registered criteria copied from the batch proposal before implementation.
- `src/maskroute/` — library (`declarations`, `datasets`, `adapters`, `loss`,
  `evaluation`, `trace`, `repair`, `overlay`, `scenarios`, `label_reduction`, `gate`, `cli`).
- `experiments/` — deterministic report generators and `check_gate.py`.
- `tests/` — 79 tests including `tests/label_reduction/` (S2).
- `reports/` — checked-in evidence (`gate.json`, JSON reports, `findings.md`,
  HTML overlays, proposed configs).
- `docs/methodology.md` — detailed methodology and verification definitions.

## License

Apache-2.0.
