# Tasks

## 1. Visualization helper

- [x] 1.1 Add a runner-local helper (e.g.
      `compgen/runners/fuzzy_logic_contrastive/pca.py`) that, given the model
      (eval mode, best checkpoint), a list of sampled batches, and a sample
      count, runs `return_attention=True` under `torch.no_grad()`, builds
      per-example features with
      `compgen.analytics.attention_row_features(attentions[-1], query_token=-1)`,
      and returns two figures: a 2-D `PCAProjector` figure with two
      `plot_projection` panels colored by first and second term ids
      (explained-variance ratio shown), and a 2-D t-SNE figure
      (`sklearn.manifold.TSNE`, `random_state` fixed from the run seed) with
      three panels colored by target label, first term id, and second term id;
      verify on a tiny untrained-model smoke (deterministic PCA coordinates
      and reproducible t-SNE coordinates across two calls, panel counts and
      colorings correct).
- [x] 1.2 Validate edge cases: sample count 0 skips cleanly and a batch count
      larger than requested samples is truncated to exactly the configured
      count; verify both with the helper directly.

## 2. Runner integration

- [x] 2.1 Add `pca_samples: int = 256` to `ExperimentConfig` (validated
      non-negative) and a `--pca-samples` flag in `__main__.py`; verify the
      resolved value appears in the persisted `config.json` and that 0 is
      accepted.
- [x] 2.2 Call the helper in `run.py` after evaluation when
      `config.pca_samples > 0`, save `<run_name>.pca.png` and
      `<run_name>.tsne.png` into the invocation's result directory, and log
      both through `tracking.log_artifact` when tracking is on; verify with a
      short smoke run
      (`python -m compgen.runners.fuzzy_logic_contrastive --epochs 2 --num-train 256 --num-eval 128 --batch-size 32 --quiet --no-track`)
      that eight figure files appear (a `.pca.png` and a `.tsne.png` per
      variant), and a second smoke with `--pca-samples 0` produces none and
      still completes.

## 3. Documentation

- [x] 3.1 Update the runner's module/config docstrings to describe the
      post-training PCA and t-SNE figures and the `--pca-samples` flag,
      noting the reference-paper alignment (Schug et al., latent-code
      clusters per fuzzy-logic term); verify the documented flags and
      defaults match the code.
