# MaskRoute — pre-registered release gate

Copied verbatim from `proposals/batch-09-selected.md` (maskroute) before any
implementation. No success or kill criterion depends on external humans,
maintainers, upstream issues/PRs, stars, downloads or adoption.

## Success criteria

- **S1:** coverage all 19 Cityscapes training classes, ADE20K-style one-based
  mapping, binary background/foreground and 8-class custom; both
  palette-indexed and grayscale PNGs.
- **S2:** pytest tests/label_reduction reproduces class-zero disappearance under
  inappropriate SegFormer reduction, double reduction of preconverted labels,
  and inconsistent loss ignore index; each produces predicted affected-class
  set.
- **S3:** 160 unsafe configurations across 5 mechanisms + 80 clean controls;
  >=156/160 detections and <=1 false positive.
- **S4:** gradient_oracle.json 100% agreement between predicted supervised
  channels and observed nonzero loss-gradient patterns across >=500 diagnostic
  regions; valid nonignored regions use reduction="none".
- **S5:** on 60 cases with unambiguous declared mapping, >=57 verified repairs,
  zero newly ignored valid pixels and zero incorrect recommended repairs.

## Kill criteria

- **K1:** tool infers intended class meaning without declaration.
- **K2:** only identifies out-of-range labels.
- **K3:** fails to distinguish deliberately ignored background from
  accidentally deleted class.

## Exact automated checks

- **S1:** `uv run python experiments/run_coverage.py` writes
  `reports/coverage.json`; `uv run python experiments/check_gate.py` verifies
  all four declared conventions, all 19 Cityscapes training classes, and both
  palette-indexed and grayscale PNG modes processed through real adapters.
- **S2:** `uv run pytest -q tests/label_reduction` passes and reproduces
  class-zero disappearance under inappropriate SegFormer reduction, double
  reduction of preconverted labels, and inconsistent loss ignore index, each
  with predicted affected-class set equal to observed affected-class set;
  `uv run python experiments/run_label_reduction.py` writes
  `reports/label_reduction.json`; `uv run python experiments/check_gate.py`
  runs the pytest command and checks the report.
- **S3:** `uv run python experiments/run_detection.py` writes
  `reports/detection.json` with 160 unsafe configurations across 5 mechanisms
  and 80 clean controls; `uv run python experiments/check_gate.py` recomputes
  detections >=156/160 and false positives <=1 from case records.
- **S4:** `uv run python experiments/run_gradient_oracle.py` writes
  `reports/gradient_oracle.json` from real `CrossEntropyLoss(reduction="none")`
  gradients with >=500 diagnostic regions; `uv run python
  experiments/check_gate.py` recomputes 100% agreement and verifies
  `reduction == "none"` for valid nonignored regions.
- **S5:** `uv run python experiments/run_repairs.py` writes
  `reports/repairs.json` on 60 unambiguous declared-mapping cases with proposed
  mapping configs rerun through real pipelines; `uv run python
  experiments/check_gate.py` recomputes verified repairs >=57, newly ignored
  valid pixels == 0, and incorrect recommended repairs == 0.
- **K1:** `reports/declaration_enforcement.json` from
  `uv run python experiments/run_declaration_enforcement.py` plus
  `tests/test_declarations.py` show every trace/repair call without a
  declaration raises `DeclarationError` and zero mappings are inferred.
- **K2:** `reports/detection.json` records in-range silent unsafe cases
  detected; `experiments/check_gate.py` requires at least 80 detected unsafe
  cases whose processed labels contain no out-of-range values, so the tool
  does not only identify out-of-range labels.
- **K3:** `reports/discrimination.json` from
  `uv run python experiments/run_discrimination.py` contains matched pairs
  where raw background 0 is declared ignored (clean, no findings) vs declared
  as a valid class and deleted by reduction (deletion finding); gate check
  requires both directions correct.
- **Gate decision:** `uv run python experiments/check_gate.py` emits
  `reports/gate.json`; create/push public repo and tag/release `v0.1.0` only if
  `gate_passed == true` and no kill criterion triggers.

## Scope constraints

- CPU-only PyTorch, Pillow, NumPy, Torchvision, Hugging Face
  `SegformerImageProcessor`, PyTorch `CrossEntropyLoss`, and a confusion-matrix
  evaluation adapter; no pretrained image processor/model downloads or weights
  (configs constructed locally); synthetic 64/128 px masks and small tensors;
  bounded memory/time; versions pinned in `pyproject.toml`/`uv.lock`.
- Declared class mappings are mandatory inputs; intended class meaning is never
  inferred from pixels. Synthetic masks/data only; no image datasets or model
  weights downloaded.

## Post-release (not part of gate)

Distribution via PyPI, `maskroute check` CLI usage in dataset preparation,
pytest integration examples and example configs for SegFormer/Cityscapes-style
data only after the gate passes.
