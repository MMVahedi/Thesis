# Tasks

## 1. Persist configuration

- [x] 1.1 In `run_experiment` (`run.py`), write the fully resolved config (`dataclasses.asdict` after `__post_init__`, including `task_spec`) to `<run_dir>/config.json` immediately after creating the directory; verify a smoke run produces `config.json` with `epochs`, `batch_size`, `lambda_contrastive`, `seed`, and the derived `qk_head_dim`/`v_head_dim`/`ffn_dim` values filled in.

## 2. Persist summary

- [x] 2.1 In `run_experiment`, after all variants finish, write the per-variant metric records (run name + final metrics, in variant order) to `<run_dir>/summary.json`; verify a smoke run produces `summary.json` with one entry per variant.

## 3. Integration check

- [x] 3.1 Run the experiment once with small overrides (`--epochs 2 --num-train 256 --batch-size 32`) and confirm the UUID directory contains `config.json`, `summary.json`, and the per-variant JSON/JSONL/PNG files.
