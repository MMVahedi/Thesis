# Tasks

## 1. MSE-led metrics

- [x] 1.1 In `compgen/runners/fuzzy_logic_contrastive/run.py`, switch `fit` to `metric_for_best="test_mse"`, `higher_is_better=False`, and verify a multi-epoch smoke run selects the lowest-test-MSE epoch (check `best_epoch` matches the history minimum).
- [x] 1.2 In `compgen/runners/fuzzy_logic_contrastive/plots.py`, make the right panel plot per-epoch train/test MSE (replacing the accuracy panel) and verify the regenerated PNG shows MSE on both panels with the run title.
- [x] 1.3 Verify per-epoch history JSONL and final JSON still contain `within_005_accuracy` values alongside MSE (accuracy recorded, not primary).

## 2. Per-experiment UUID result directory

- [x] 2.1 In `run_experiment` (`run.py`), generate `uuid.uuid4().hex`, create `<output_dir>/<uuid>/`, and pass it to every `run_variant`; verify all four variants' JSON/JSONL/PNG files land in that single directory on a smoke run.
- [x] 2.2 In `__main__.py`, include the UUID/result directory in the final "Wrote N result records" line and verify the printed path matches the created folder.

## 3. Integration check

- [x] 3.1 Run the full default experiment (`python -m compgen.runners.fuzzy_logic_contrastive --epochs 3`) and confirm: one UUID directory containing 4 JSON + 4 JSONL + 4 PNG files, MSE-led summary lines, and MLflow runs still recorded.
