# Tasks

## 1. Loss-layer option

- [x] 1.1 In `compgen/losses/contrastive.py`, add a `match_position: bool = False`
      keyword to `positive_partner_counts` and `shared_term_contrastive` (and to
      `SharedTermContrastiveLoss.__init__`, applied in its `forward`), computing
      the same-position mask as `(term_ids[:, None, :] == term_ids[None, :, :]).any(dim=2)`
      with the diagonal cleared; verify with a small tensor that any-position and
      same-position masks differ exactly on pairs sharing a term only at
      different columns (quick REPL check).
- [x] 1.2 Thread the option through `compgen/losses/combined.py`'s
      `combined_loss` (new keyword, forwarded in both the contrastive and the
      zero-weight paths so `average_positives` stays mode-consistent); verify a
      zero-weight call still reports counts matching the selected mode.
- [x] 1.3 Update the module docstrings in both files to document the two modes;
      verify the docstrings describe the actual default behavior.

## 2. Experiment plumbing

- [x] 2.1 Add the mode to `compgen/runners/fuzzy_logic_contrastive/config.py`
      (new field, default = current behavior, validated like other fields) and
      a CLI flag in `__main__.py`; verify the flag parses and the resolved
      value lands in `config.json` written by `run_experiment`.
- [x] 2.2 Forward the mode through `forward_batch`, `make_step_fn`, and
      `run.py`'s `evaluate_split` call into `combined_loss`, and add it to
      `tracking.log_params`; verify a short smoke run
      (`python -m compgen.runners.fuzzy_logic_contrastive --epochs 2 --num-train 256 --num-eval 128 --batch-size 32 --quiet --no-track`)
      with the new mode on trains without error and reports mode-consistent
      `avg_positive_partners` in the per-variant JSON.

## 3. Documentation

- [x] 3.1 Note the new mode in the runner's config/docstring descriptions (and
      `compgen/losses/` README if one exists); verify the documented flag name
      matches the CLI and the loss keyword names match the code.
