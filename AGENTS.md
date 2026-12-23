# Repository Guidelines

This project studies when OCR models favor language priors over visible text. The repository currently contains the [research and implementation plan](OCR_Mechanistic_Interpretability_Codex_Plan_20261223.md). Sections 9–10 specify the planned Python package, CLI, and acceptance checks. Keep the target model’s weights frozen.

## Project Structure & Module Organization

- Place Python code in `src/ocr_mech/`. Keep model-specific logic in `adapters/`, rendering and alignment in `data/`, hooks in `tracing/`, and activation edits in `interventions/`.
- Coordinate experiments in `experiments/`. Put scoring in `metrics/` and plots in `report/`.
- Store model and dataset YAML files in `configs/models/` and `configs/datasets/`. Keep run profiles in `configs/`.
- Commit only tiny synthetic examples under the top-level `data/`. Exclude `runs/`, weights, activation caches, logs, and secrets. Use locally installed CJK fonts.

## Build, Test, and Development Commands

The package and CLI are still planned. Before using this workflow, create a Python 3.11 or 3.12 virtual environment and install a PyTorch build compatible with your CUDA driver.

```bash
python -m pip install -e '.[dev]'  # Install the editable package and dev tools
pytest -q  # Run the test suite
ocr-mech prepare --config configs/smoke.yaml  # Generate a small dataset
ocr-mech run --config configs/smoke.yaml --stage behavior  # Measure baseline OCR
```

Check baseline transcriptions from `behavior` before running `exp1` through `exp4` in order. Reserve `configs/full.yaml` for server runs.

## Coding Style & Naming Conventions

Use four-space indentation, `snake_case` for modules and functions, and `PascalCase` for classes such as `ToyAdapter`. Resolve hook paths and head dimensions at runtime. Remove hooks in a `finally` block. No formatter or linter is configured yet.

## Testing Guidelines

Use pytest with `test_*.py` files in `tests/unit/` and `tests/integration/`. Cover token-to-box alignment, split isolation, and hook cleanup. Verify that patching an activation with itself preserves logits. No coverage percentage is specified.

Run all four experiments with `ToyAdapter` first. Report PaddleOCR-VL-1.6 smoke results separately and identify any unverified stages.

## Commits & Pull Requests

No Git history is available here. Use short, imperative subjects such as `Validate visual token alignment`. In pull requests, describe the change, link relevant issues, and list commands run and results. For experiment changes, include the model revision, profile, seed, and limitations.
