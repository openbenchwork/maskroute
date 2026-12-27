# Changelog

## v0.1.0 (2026-12-27)

First public release after passing the pre-registered gate (`reports/gate.json`:
`gate_passed: true`, `all_success_passed: true`, `kill_triggered: false`).

### Added

- Explicit `Declaration` / `ClassSpec` model with strict validation; no class
  meaning is inferred from pixels or dataset names (`DeclarationError`,
  `UndeclaredValueError`).
- Built-in declared conventions: Torchvision-derived Cityscapes 19 training
  trainIds and raw-ID/void mappings, ADE20K-style 150-class one-based mapping,
  binary background/foreground, 8-class custom, and a one-based 8-class helper.
- Diagnostic palette-indexed (`P`) and grayscale (`L`) PNG generation/decoding
  that preserves palette indices.
- Real preprocessing adapters: Pillow, NumPy, Torchvision v2 nearest resize,
  and locally constructed Hugging Face `SegformerImageProcessor`
  (`do_reduce_labels`, local configs, no downloads).
- Loss supervision tracing via real `torch.nn.CrossEntropyLoss(reduction="none")`
  gradient probes and full-mask gradient oracle; confusion-matrix evaluation
  adapter (`ConfusionMatrixAdapter`) with ignore index and `label_map`.
- End-to-end `trace_pipeline` mapping matrix (raw → processed → loss channel →
  eval class) and findings for deletion, remapping, collision, ignored-background
  leaks, ignore-index mismatch/collision, eval mismatches and out-of-range loss
  targets.
- Declaration-derived canonical `propose_repair` and `verify_repair` with
  proposed config JSON round-trip and real-pipeline reruns; zero newly ignored
  valid pixels.
- Self-contained deterministic HTML overlays, CLI (`maskroute
  diagnostic-png|check|repair`), and deterministic experiment scripts.
- Checked-in evidence reports (`coverage.json`, `label_reduction.json`,
  `detection.json`, `gradient_oracle.json`, `repairs.json`, `discrimination.json`,
  `declaration_enforcement.json`, `findings.md`, `gate.json`, overlays and 60
  proposed configs).
- 79 tests including `tests/label_reduction/` reproducing class-zero
  disappearance under inappropriate SegFormer reduction, double reduction of
  preconverted labels, and inconsistent loss ignore index.

### Gate evidence snapshot

- S1: 5 conventions, 40 real-adapter cases, both PNG modes, 19 Cityscapes
  training classes matched to pinned Torchvision metadata.
- S2: 5 pytest tests pass; 3 failure reproductions with predicted == observed
  affected-class sets (19, 150, 1 affected classes; class zero deleted).
- S3: 160/160 detections across 5 mechanisms, 0/80 false positives, 136 in-range
  silent detections.
- S4: 1736/1736 gradient-oracle regions agree; 1584 valid nonignored regions all
  use `reduction="none"`.
- S5: 60/60 verified repairs; 0 newly ignored valid pixels; 0 incorrect
  recommended repairs.
- K1/K2/K3: not triggered (17/17 declaration probes refused; 136 in-range silent
  detections; 8/8 deliberate-ignore vs accidental-deletion pairs distinguished).

### Limitations

- Synthetic 64/128px masks and small CPU tensors only; spatially destructive
  augmentations, arbitrary semantic redefinitions and real dataset training are
  outside v0.1.0 scope. Reproductions demonstrate documented library semantics
  and constructed misconfigurations, not newly discovered library bugs.
