# Tasks

## 1. Plotting helper

- [x] 1.1 In `compgen/runners/fuzzy_logic_contrastive/plots.py`, add a
      `lambda_contrastive: float = 0.0` keyword to `plot_training_curves` and a
      helper that extracts the per-epoch `train_metrics["contrastive_loss"]`
      series, tolerant of records missing the key; verify the helper returns an
      empty list for a baseline history and the per-epoch means for a
      contrastive history (quick REPL check with a fabricated `EpochRecord`).
- [x] 1.2 Lay out a 1×3 figure (MSE, contrastive loss, R², `figsize=(15, 4)`)
      when `lambda_contrastive != 0`, and keep the current 1×2 figure exactly
      when it is zero; verify by rendering both variants to temporary PNGs and
      inspecting the panel counts (`len(figure.axes)`).

## 2. Runner call site

- [x] 2.1 In `compgen/runners/fuzzy_logic_contrastive/run.py`, pass
      `variant.lambda_contrastive` into the `plot_training_curves` call;
      verify by running a short 2-epoch smoke run
      (`python -m compgen.runners.fuzzy_logic_contrastive --epochs 2 --num-train 128 --num-eval 32 --quiet`)
      and confirming the contrastive-variant PNG has the extra panel while the
      baseline PNG does not.

## 3. Documentation

- [x] 3.1 Update the runner's plot-related docstring/README mention (if any)
      under `compgen/runners/fuzzy_logic_contrastive/` to describe the
      contrastive-loss panel; verify the description matches the rendered
      output of the smoke run.
