---
title: Fuzzy-Logic Contrastive Experiment Results (December 2026)
aliases:
  - Fuzzy logic methods results
  - Contrastive and multiterm results 50k and 200k
  - Attention-code contrastive results analysis
tags:
  - attention
  - contrastive-learning
  - fuzzy-logic
  - compositional-generalization
  - grokking
  - experiment-results
status: completed
created: 2026-12-25
---

# Fuzzy-Logic Contrastive Experiment Results (December 2026)

Task: `logic_4var_2term` reference setup — 8 heads, hidden 128, 2 layers,
FFN 256, per-head qk/v dim 2, batch 128, selective weight decay 0.1,
float64. Unless noted: **50k steps**, seed 2024 (single seed — treat
sub-0.0002 MSE differences as noise). "accuracy" = within-0.05 accuracy.
Source artifacts: `results/fuzzy_logic_contrastive/methods_round1/`
(`summary.json`, `summary.csv`, `selection.json`) and
`results/fuzzy_logic_contrastive/methods_round3/` (`summary.json`,
`summary.csv`, `balance_summary.json`). Reference baseline:
`results/fuzzy_logic_contrastive/baseline_reference_setup/`.

## Reference baseline (50k)

| Metric | Value |
| --- | --- |
| train / test MSE | 0.00163 / **0.00371** |
| test R² | 0.8868 |
| test within-0.05 acc | 83.8% |
| ID MSE | 0.00155 |
| OOD MSE / R² | 0.0399 / −0.1407 |
| OOD acc | 38.7% |

## 50k results — all methods

| Rank | Run | test MSE | test R² | acc | OOD MSE | OOD R² |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **B_ratio_beta0.5** (balanced contrastive) | **0.00336** | 0.8975 | 84.4% | 0.0378 | −0.079 |
| 2 | **W0_softmax_qk4** (wider Q/K baseline) | 0.00346 | 0.8947 | 85.6% | **0.0341** | **+0.026** |
| 3 | W4_multiterm_qk4_M4 | 0.00349 | 0.8937 | 85.8% | 0.0360 | −0.029 |
| 3 | W2_multiterm_qk4_M2 | 0.00349 | 0.8936 | 86.0% | 0.0361 | −0.033 |
| 5 | C005 (constant λ=0.005) | 0.00367 | 0.888 | 82.8% | 0.0360 | −0.030 |
| — | L0 linear baseline | 0.00368 | 0.888 | 83.9% | 0.0396 | −0.132 |
| — | M1 multiterm M2 global (qk2) | 0.00371 | 0.887 | 83.1% | 0.0379 | −0.085 |
| — | M2 multiterm M2 head (qk2) | 0.00398 | 0.879 | 82.8% | 0.0372 | −0.062 |
| — | C002 (λ=0.002) | 0.00399 | 0.878 | 82.5% | 0.0366 | −0.045 |
| — | Crow (row rep, λ=0.005) | 0.00431 | 0.869 | 82.1% | 0.0352 | −0.006 |
| — | C001 (λ=0.001) | 0.00458 | 0.860 | 81.1% | 0.0376 | −0.076 |
| — | B_delay10k_ramp10k_lam0.005 | 0.00474 | 0.855 | 79.6% | 0.0398 | −0.137 |
| — | C1 (λ=0.01) | 0.00540 | 0.836 | 77.8% | 0.0428 | −0.223 |
| — | Ctemp1 (τ=1.0) | 0.00576 | 0.825 | 78.3% | 0.0380 | −0.086 |
| — | C2 (λ=0.05) | 0.01459 | 0.555 | 48.7% | 0.0454 | −0.298 |

Contrastive loss (`test_contrastive_loss`) stayed at **~4.77–5.09** in every
contrastive run — its random/chance level — so the response-token attention
code never became term-separable.

## Long-horizon runs (200k steps, seed 2024)

Both 200k runs use the cosine LR schedule stretched over 200k steps, so the
50k point of a 200k curve is not comparable to a standalone 50k run. Metrics
below are final best-checkpoint evaluations on the full split.

| Metric | LONG baseline (200k) | LONG ratio β=0.5 (200k) | B_ratio β=0.5 (50k) | ref baseline (50k) |
| --- | --- | --- | --- | --- |
| test MSE | **0.00285** | 0.00310 | 0.00336 | 0.00371 |
| test R² | **0.9130** | 0.9056 | 0.8975 | 0.8868 |
| test acc | 87.1% | **87.4%** | 84.4% | 83.8% |
| ID MSE | **0.00082** | 0.00091 | 0.00159 | 0.00155 |
| OOD MSE | 0.04165 | **0.03914** | 0.03776 | 0.0399 |
| OOD R² | −0.191 | **−0.119** | −0.079 | −0.141 |
| OOD acc | 37.9% | **40.2%** | 39.3% | 38.7% |

### Training-curve trajectory (16k eval set)

| step | baseline test MSE / R² | ratio β0.5 test MSE / R² | ratio λ_eff |
| --- | --- | --- | --- |
| 1k | 0.0290 / 0.109 | 0.0297 / 0.089 | 0.00268 |
| 10k | 0.0109 / 0.666 | 0.0102 / 0.685 | 0.00075 |
| 25k | 0.0065 / 0.800 | 0.0066 / 0.798 | 0.00029 |
| 50k | 0.0047 / 0.857 | 0.0061 / 0.812 | 0.00041 |
| 100k | 0.0041 / 0.873 | 0.0042 / 0.870 | 0.00018 |
| 150k | 0.0037 / 0.886 | 0.0037 / 0.886 | 0.00019 |
| 200k | 0.0029 / 0.912 | 0.0034 / 0.898 (best ckpt 0.00310 / 0.906) | 3.8×10⁻⁵ |

Ratio-run effective λ per batch (`β·task_loss/contrastive_loss`): max 0.00268
(1k), median 0.00017, final 3.8×10⁻⁵; contrastive loss 4.84–5.02 throughout.
Periodic 1k-step evaluations fluctuate by ~±0.001 test MSE; no sharp transition
(grokking-like jump) appears in either 200k curve. Best checkpoint for both
200k runs was near the end (baseline argmin at 187k; ratio at 199k).

## Interpretation

1. **Constant contrastive weighting has a narrow sweet spot and mostly hurts.**
   Only λ=0.005 is roughly baseline-level; stronger λ degrades test MSE
   monotonically. The contrastive loss never leaves chance level (~4.8–5.1):
   the intended term-clustered geometry is not forming. Since
   λ·L_con ≈ 0.005×4.8 ≈ 0.024 is ~12× the task MSE (~0.002), even "small"
   λ adds a dominating, uninformative gradient. τ=1.0 and row-level codes do
   not fix this.
2. **Magnitude-balanced weighting fixes the optimization problem.**
   `B_ratio_beta0.5` (effective λ = 0.5·task_loss/contrastive_loss, auto-decaying
   to ~10⁻⁴–10⁻⁵) is the **best 50k run** (test MSE 0.00336, R² 0.8975,
   acc 84.4%). β=0.1 is too weak (0.00449). The contrastive term helps only
   as a small, appropriately scaled regularizer.
3. **Delaying without balancing does not rescue constant λ=0.005.**
   `B_delay10k_ramp10k_lam0.005` scores 0.00474 (worse than baseline and worse
   than constant λ=0.005 at 0.00367): the late-stage magnitude imbalance
   λ·5 ≈ 0.024 persists after the ramp.
4. **Multi-term attention gives no gain beyond widening Q/K.**
   At qk=2, M=2 global (0.00371) ≈ baseline and head gating is worse (0.00398).
   At qk=4, M=2 and M=4 both tie at 0.00349 but plain softmax at qk=4 (W0,
   0.00346) is slightly better and is the **only run with positive OOD R²
   (+0.026, OOD MSE 0.0341)** — best OOD of all 50k runs. The benefit comes
   from the wider Q/K projector, not the low-rank multi-term decomposition
   (note qk=4 also has more parameters). Linear attention baseline (0.00368)
   ≈ softmax baseline; adding contrastive to linear slightly hurts (0.00376,
   OOD 0.0413).
5. **Longer training improves ID fit gradually but does not solve OOD.**
   200k baseline improves test MSE ~23% over the 50k baseline (0.00371→0.00285,
   R² 0.913, acc 87.1%) and ID MSE (0.00155→0.00082), but OOD gets slightly
   worse (MSE 0.0399→0.0417, R² −0.141→−0.191, acc 37.9%). There is no sharp
   grokking transition — just slow convergence.
6. **Ratio-balanced contrastive retains OOD better at 200k, at a small ID
   cost.** Versus the 200k baseline, LONG ratio β=0.5 has slightly worse test
   MSE (0.00310 vs 0.00285) and R² (0.906 vs 0.913) but slightly higher
   within-0.05 acc (87.4% vs 87.1%) and **better OOD on all three metrics**
   (MSE 0.0391 vs 0.0417, R² −0.119 vs −0.191, acc 40.2% vs 37.9%). Relative
   to its own 50k version, training 4× longer improves test MSE/R² and ID MSE,
   while OOD MSE/R² drift slightly worse (0.0378→0.0391, −0.079→−0.119).
   Contrastive loss still ~4.9 (random), so the benefit is retention/mild
   regularization, not learned term geometry.

## Caveats

- Single seed (2024); ~0.0001-level differences are within plausible seed noise.
- qk=4 runs have more parameters than qk=2 baselines (capacity confound).
- 200k runs use a stretched cosine LR schedule (not matched LR trajectory at
  50k) — compare 200k runs only with each other.
- Final summary metrics are at each run's best test-MSE checkpoint (baseline
  argmin 187k, ratio 199k); history rows are 1k-step eval snapshots on the
  16k eval set and fluctuate by ~±0.001.

## Next experiments

- Repeat key configs across seeds (W0 qk=4, B_ratio_beta0.5, LONG pairs).
- Combine the two 50k winners: qk=4 softmax + ratio β=0.5, and sweep β around
  0.5 (e.g. 0.25, 1.0).
- Test literature-motivated upgrades to the contrastive term since the
  current loss never shows term structure: R2G-style repulsion across
  different terms, term-identity auxiliary supervision on the attention code,
  code normalization, and mature-only (task-loss-gated) application.
- Evaluate OOD periodically during long runs to see when/if OOD diverges, and
  try multi-term/qk=4 at 200k (low-rank constraints may need the long horizon).
