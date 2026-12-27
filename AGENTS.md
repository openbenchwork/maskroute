# AGENTS.md — maskroute

## Role

Public openbenchwork project tracing semantic-segmentation classes from raw PNG
pixels through preprocessing, loss and evaluation. Detects silent deletion,
remapping, double reduction and ignore-index mismatch, and verifies mapping
config repairs. Synthetic masks/small tensors only; CPU-only; no pretrained
processor/model downloads, weights, datasets, or paid APIs.

## Commands

- Sync: `uv sync --locked --extra dev` (Python 3.12.13; `uv.lock` checked in).
- Regenerate all reports + gate: `uv run python experiments/run_all.py` or `make reports`.
- Gate check only: `uv run python experiments/check_gate.py` (runs `pytest -q
  tests/label_reduction`, writes `reports/gate.json`).
- Tests: `uv run pytest -q` (79 tests: 40 offline/unit, 39 live real-tool);
  offline subset `uv run pytest -q -m "not live"`.
- Lint/build: `uv run ruff check .`, `uv build`.
- CLI: `uv run maskroute {diagnostic-png,check,repair} ...`.

## Stack

- Pinned: torch==2.8.0 (CPU index), torchvision==0.23.0 (CPU index),
  transformers==5.3.0, pillow==11.3.0, numpy (lock: 2.5.5), pytest==9.2.0,
  ruff==0.17.8.
- `experiments/` set `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1`; the HF
  `SegformerImageProcessor` is constructed locally, never from a hub repo.

## Gate-first rules

- `GATE.md` is copied from the pre-registered batch criteria and must not be
  weakened. `reports/gate.json` is computed by `experiments/check_gate.py` from
  real checked-in evidence; never hand-edit report numbers.
- Do not create/push a public repo, tag or release if `gate_passed` is false or
  any kill criterion triggers.
- Declarations are mandatory inputs. Never add inference of class meaning from
  pixels, dataset names or heuristics; undeclared raw values raise
  `UndeclaredValueError`. Keep the three signature `declaration` parameters
  required.
- Keep synthetic-only/CPU-only/offline guarantees: no model construction,
  training, pretrained weights/processor downloads, or image datasets.

## Layout / gotchas

- `src/maskroute/{declarations,datasets,adapters,loss,evaluation,trace,repair,overlay,scenarios,label_reduction,gate,cli}.py`.
- `reports/` is deterministic (no timestamps/timings). CI live job reruns
  `experiments/run_all.py` and diffs `reports/`; offline job runs `ruff`,
  offline tests, `check_gate.py` freshness for `reports/gate.json`, and `uv build`.
- `reports/proposed/` contains the 60 proposed mapping configs reloaded and
  rerun by `run_repairs.py`; `reports/overlays/` contains self-contained HTML
  overlays.
- Palette PNGs must be decoded as palette indices (`np.asarray(P_image)`), not
  converted through RGB/luma; `datasets.mask_raw_from_pil` handles this.
- HF `do_reduce_labels` operates on the mask inside the real processor; for
  explicit LUTs the HF adapter applies the LUT first and can then exercise real
  double reduction. Non-HF adapters reject `do_reduce_labels=True`; use a LUT.
- `.runtime/` is ignored scratch space for regenerated diagnostic PNGs.
