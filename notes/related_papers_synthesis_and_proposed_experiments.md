---
title: Ideas from the 2026 Literature - Attention Code Geometry, Grokking Timelines, and Structured Attention
aliases:
  - Literature Synthesis December 2026
  - R2G and UFO Inspired Regularization Ideas
  - Term Identity Auxiliary Supervision Proposal
tags:
  - transformers
  - attention
  - compositional-generalization
  - contrastive-learning
  - grokking
  - fuzzy-logic
  - research
  - literature-review
  - attention-as-hypernetwork
status: idea
created: 2026-12-24
---

# Ideas from the 2026 Literature: Attention Code Geometry, Grokking Timelines, and Structured Attention

Related: [[attention_contrastive_compositional_generalization]]

This note synthesizes a reading pass over the newly collected papers (39 PDFs added to `papers/`, December 2026) and turns the findings into concrete proposals for the fuzzy-logic experiment program. It focuses on the papers most relevant to our three active threads:

- **Method 1** — shared-term supervised contrastive regularization on final-layer response-token attention codes (rounds 1–2),
- **Method 2** — multi-term attention (rank $r$ split into $M$ gated rank-$k$ terms),
- **Phase 3** — balanced/scheduled contrastive weighting + 200k-step long-horizon runs.

## 1. The Cross-Paper Picture

Almost every paper we read converges on the same claim from a different angle:

> **Compositional / OOD generalization is gated by the *geometry* of internal representations (especially attention-derived ones); it emerges much later than in-distribution fit; and it can be actively induced by auxiliary pressure on that geometry — but only if the pressure is warm-up scheduled, normalized, and does not fight the task loss.**

Evidence per clause:

| Claim | Papers |
| --- | --- |
| Geometry gates generalization | R2G (2612.26251, ICML 2026); UFOs (2611.11862); Subspace Crystallization (2610.35112); How Few-Shot Examples Add Up (2605.16591, ICML 2026) |
| OOD emergence lags ID fit by ~100× | Loop, Think, & Generalize (2604.07822, COLM 2026); Grokked Transformers (2405.15071); Learning to grok (2406.02550) |
| Auxiliary pressure works, *if* scheduled/normalized/selective | UFOs (warm-up $\lambda(t)$, normalization, selective updates → 12–100× grokking speedup); R2G (self-regulating repulsion → +80% grokking rate); ORION (2611.27087, canonical-state supervision → recovers depth extrapolation) |
| Attention *placement* (syntax inference) is the bottleneck | Depth Is Not Enough (2612.12889); PoFormer (2612.19518) |
| Plain softmax attention is compositionally limited in principle | Functorial Architectures (2603.16123, proves no strict monoidal composition); Strassen Attention (2501.19215) |

This picture simultaneously (a) explains why Method 1 round 1 degraded test MSE, (b) validates the Phase-3 design (delay + ramp scheduling), and (c) suggests concrete upgrades below.

## 2. Context: Where We Stand

Reference baseline (reproduced, `logic_4var_2term`, 50k steps @ batch 128): train MSE 0.0016, test MSE 0.0037, test R² 0.887, test acc 83.8%, **OOD R² −0.14**.

Method 1 round 1: $\lambda = 0.01$ and $0.05$ both *degraded* test MSE (0.0054 / 0.0146); the contrastive loss stayed near its random level (~4.8–5.1) — i.e. **the attention codes never became term-separable**, and $\lambda \cdot \mathcal{L}_{contrastive}$ dominated the task loss. Round 2 sweeps lower $\lambda$ (0.001, 0.002, 0.005) plus Method 2 and wave-B variants (linear attention, row-level codes, temperature, wider Q/K).

## 3. Why Method 1 Round 1 Probably Failed — Three Diagnoses

### D1. Attraction-only pressure on an unformed geometry

Our supervised contrastive term *pulls together* codes of examples sharing a term. R2G's mechanistic finding is the opposite driver: the onset of grokking is a **structural reorganization in which representations disperse** — and their intervention *pushes apart* attention value vectors. Their loss is

$$
\mathcal{L}_{R2G} \;=\; \sum_{i} \frac{\lambda}{\lVert v_i - v_{\pi(i)} \rVert_2^2},
$$

over randomly permuted pairs $\pi$ of value vectors at chosen token positions. The reciprocal form is **self-regulating**: the gradient is large when representations are collapsed (where reorganization is needed) and vanishes once they are well-separated (so it never destroys the formed geometry). They show the naive quadratic form $-\lambda\sum\lVert v_i - v_{i'}\rVert^2$ is counter-productive late in training for exactly this reason.

Our contrastive loss sitting at random says there is **no term separation to begin with** — pulling same-term codes together in that regime mostly injects gradient noise that competes with the task loss, instead of building the separating structure first.

### D2. The task loss does not require the structure we are forcing

*No Hard Negatives Required* (2603.25722, CVPR 2026) diagnoses why contrastive models stay "bag-of-concepts": (i) the training objective doesn't *require* a compositional representation, and (ii) global pooling destroys the binding information before it can be learned. Their fix is to align *concept-centric parts* (short noun phrases + attention-pooled visual embeddings) with auxiliary multi-positive contrastive losses — real-data positives rather than synthetic hard negatives, because hard-negative shortcuts don't generalize.

Translated to our setting: the baseline solves the fuzzy task to 83.8% test accuracy **without** term-clustered codes (likely via a mix of memorization and shallow heuristics). The contrastive term asks for structure the task loss never demands → the two gradients conflict → test MSE degrades. The auxiliary signal must be made *cheap to satisfy in a way that also serves the task*, or applied where the task has already converged (see E1/E4).

### D3. No warm-up (and no scale protection)

UFOs (2611.11862) co-train an auxiliary autoencoder ("organizer") and train the primary network on

$$
\mathcal{L}_{composite} = \mathcal{L}_{task} + \lambda(t)\,\mathcal{L}_{aux},
$$

with three design rules that map one-to-one onto our failure mode:

1. **Warm-up**: $\lambda(t)$ starts at 0 and ramps to $\lambda_{set}$ — strong auxiliary pressure from step 0 prevents the network from fitting the data at all. (Our Phase-3 `delay10k_ramp10k` schedule is exactly this — validated.)
2. **Normalization**: representations are normalized to zero mean / unit variance before the auxiliary loss, so the network cannot satisfy it trivially by shrinking activation scale.
3. **Selective updates**: the organizer is updated only on the examples it already reconstructs well (lowest-error entries), so it never "learns away" the pressure on irregular representations.

Payoff in their grokking experiments: **12.25× fewer steps to grok with weight decay, >100× without**. The auxiliary-loss route is not a dead end — it is sensitive to schedule and normalization.

## 4. Proposed Experiments

### E1. Term-identity auxiliary supervision (ORION-style) — *highest priority*

**Idea.** Replace the unsupervised geometry wish ("codes should cluster by shared term") with a *supervised* signal the model demonstrably can learn: a tiny auxiliary head that **predicts the shared term identity from the attention code**, trained with a small cross-entropy loss.

$$
\mathcal{L}_{total} = \mathcal{L}_{task} + \lambda_{id}\,\mathcal{L}_{term\text{-}id},
\qquad
\mathcal{L}_{term\text{-}id} = \mathrm{CE}\big(\,\mathrm{Head}(z),\; \text{term id}\,\big)
$$

where $z$ is the final-layer response-token attention code (the same vector the contrastive term currently operates on) and `Head` is a single linear layer (num_terms-way classification).

**Why this is the strongest proposal:**

- **ORION precedent.** ORION (2611.27087) supervises *exact canonical execution states* through auxiliary heads and recovers depth extrapolation that positional, scale, and CoT interventions could not. The gain "depends strictly on exact canonical alignment" — hashed/looser state statistics failed. Term identity is our exact canonical signal.
- **We already have the labels.** The torch dataset (`compgen/datasets/torch_datasets/`) already carries **term identifiers** — no data pipeline change, just pass them through the collate to the step function.
- **It cannot stay at random.** A linear probe on term identity gives a *measurable* learning curve. If the auxiliary head reaches high accuracy while OOD R² improves, we have the causal story the thesis needs ("term-separable codes → compositional reuse"). If the head reaches high accuracy and OOD *doesn't* improve, that is equally informative: term separability of the code is necessary but not sufficient, and the bottleneck moves to how the value pathway *uses* the code.
- **It directly shapes the code geometry** the contrastive term was aiming at, but with dense, per-example gradients instead of batch-pair statistics that were near-random at our batch size.

**Design details:**

- $\lambda_{id}$: start at 0.001–0.01 with the same delay+ramp warm-up as Phase 3; keep the balanced (ratio-β) variant as backup.
- Head applied to the *detached-or-not* code: start with gradients flowing into the attention weights (that's the point), but log both.
- Variant for Method 2: supervise the **multi-term gate activations** (which term fires) instead of / in addition to the code — this is the natural bridge between E1 and the multi-term architecture, and gives the $M$ terms a semantic specialization pressure they currently lack.
- Metric to log: auxiliary accuracy on train/test/OOD splits. OOD auxiliary accuracy is itself a compositional-generalization measurement of the code.

**Implementation sketch:** new loss class in `compgen/losses/` (e.g. `term_identity.py`) mirroring `contrastive.py`'s interface; a config field (`term_id_weight`, `term_id_delay`, `term_id_ramp`) in the runner config; the step function passes `term_ids` from the batch. Roughly a half-day of work.

### E2. R2G-style repulsion between different-term codes

Add a separation term with the reciprocal self-regulating form, applied **across terms**:

$$
\mathcal{L}_{repel} = \sum_{i,\,j:\; t_i \neq t_j} \frac{\lambda_r}{\lVert z_i - z_j \rVert_2^2 + \epsilon}
$$

(subsample pairs for cost, as R2G does with permutations). Combined objective:

$$
\mathcal{L}_{total} = \mathcal{L}_{task} + \lambda_{con}\mathcal{L}_{contrastive} + \lambda_r\mathcal{L}_{repel}
$$

i.e. **pull within a term, push across terms, with the push self-regulating**. The push dominates early (codes collapsed → huge gradient), the pull takes over once clusters exist. This directly addresses D1.

Caveats: R2G was validated on attention **value** vectors, not QK-derived attention codes; our codes are softmax-normalized score vectors with bounded geometry, so the reciprocal form needs the $\epsilon$ floor and a scale check. Run it both on the attention code and on the final-layer hidden state at the response token.

### E3. Normalize codes before any auxiliary loss

UFO's rule 2: standardize $z$ (zero mean, unit variance per batch or per-dimension running stats) inside the auxiliary term so the model cannot satisfy it by shrinking the code norm. Cheap, purely defensive, applies to the existing contrastive term too. For softmax attention codes the norm is already bounded, so this matters mostly for hidden-state variants — but check the V-vector norms in our model before assuming.

### E4. Mature-only application of the auxiliary term (selective pressure)

UFO's rule 3, translated: apply the contrastive/identity term **only on examples whose task loss is already low** (e.g. the lowest 50% of per-example MSE in the batch), ramping selectivity up over training. Rationale: early in training the auxiliary gradient on hard/unfitted examples mostly fights the task; on fitted examples it reorganizes geometry "for free". Implementation: per-example MSE is already computed in the regression loss — a mask is a few lines.

### E5. Mechanistic diagnostics for the 200k long runs

Turn the long-horizon runs from a binary "did OOD move?" into a trajectory we can write about either way. Log every N steps (cheap, on a eval batch):

1. **Effective rank of attention weights** — entropy-based effective rank
   $$
   r_{eff}(W) = \exp\Big(-\sum_i \sigma_i \log \sigma_i\Big),\quad \sigma_i = \text{normalized singular values}
   $$
   for each $W_q, W_k, W_v$ (per head and concatenated). Subspace Crystallization (2610.35112) shows rank compression *tracks* the memorization→generalization transition (steepest fall ~900 steps after onset), and — critically — that **imposing** low rank *delays* grokking. Two consequences: (a) it's a leading indicator worth logging; (b) our multi-term variants *do* impose rank structure, so they may need the long horizon to shine (see §6).
2. **Term-separability score** of the codes — between/within-cluster ratio:
   $$
   S = \frac{\tfrac{1}{T(T-1)}\sum_{a \neq b} \lVert \mu_a - \mu_b \rVert^2}{\tfrac{1}{N}\sum_i \lVert z_i - \mu_{t_i} \rVert^2}
   $$
   (per-term centroids $\mu_a$). This measures *exactly* what the contrastive/identity terms try to cause, independently of whether they're in the loss. Watching $S$ over 200k steps in the *baseline* tells us whether geometry reorganizes spontaneously (R2G's claim) even when the task loss plateaus.
3. **Milestone timestamps**: step at which test acc crosses 90/95/99%. Loop-Think-&-Generalize places systematic generalization *after* near-perfect ID accuracy, at ~100× the memorization timescale — so the clock for OOD emergence should start at the 99%-acc step, not at step 0.

### E6. TPR-style role-binding multi-term variant (Method 2 extension)

TPR-Attention (2608.30124) gets combinatorial generalization from **multiplicative role–filler binding**: objects are superpositions $O = \sum_j r_j \otimes f_j$; attention matches by role similarity, extracts by unbinding (projecting onto role vectors), transforms, and **re-binds to a new role per head**.

Our multi-term attention is **additive**: each head's score operator is a sum of $M$ gated rank-$k$ bilinear forms. The terms currently have no reason to specialize. The TPR-inspired hybrid:

- give each term $m$ a learned **role vector** $r_m$;
- make the gate for term $m$ a (softmax) similarity between the query's context and $r_m$ — so gates implement *role matching* rather than free-floating mixing;
- optionally tie $r_m$ to term identity via E1 (supervise which role should fire).

This converts the multi-term mixture from "M generic low-rank experts" into "M semantic slots" — the difference between a mixture and a binding operation. Functorial Architectures (2603.16123) argues binding-style compositional structure is precisely what softmax attention cannot implement, so this variant is the principled member of the Method-2 family.

### E7. Wider-Q/K theory check (already in wave B — interpret it!)

Linear-Attention-Capacity (2612.03155) proves a Hebbian linear attention head stores exactly $d$ associations for *exact* reconstruction ($d$ = key width) but $\Omega(d^{3/2})$ for identification-level retrieval, with an $O(d^2)$ ceiling. Our linear-attention arm has **qk width 2 per head** → ~2 exact associations per head, 8 across 4 heads. The wave-B wider-Q/K run is therefore a *theory test*:

- **Prediction**: widening qk helps the linear-attention arm disproportionately (capacity scales with $d$), while softmax attention gains little (its capacity is governed differently).
- If confirmed, that's a clean, citable theory-experiment agreement for the thesis; if refuted, the approximate/identification capacity regime is doing the work and that's worth a paragraph too.

## 5. Long-Horizon Expectations (Phase 3, 200k steps)

Set expectations from the literature, so intermediate readouts are interpreted correctly:

1. **Three stages, ~100× lag.** Loop-Think-&-Generalize: memorization ~$10^2$ epochs → ID generalization → systematic/OOD generalization ~$10^4$ epochs, and OOD gains appear **only after near-perfect ID accuracy**. Our baseline is at 83.8% test acc at 50k — not near-perfect ID. So the expected trajectory of `LONG_baseline_200k`: test acc climbs toward ~99% first; OOD R² moves last, if at all within 200k. Absence of OOD movement by 200k is *consistent* with needing ~100× beyond ID convergence — it is not evidence against delayed emergence.
2. **Composition-type OOD is the hardest case.** Grokked-Transformers (2405.15071): ID generalization is consistent; OOD succeeds for *comparison* but fails for *composition*, because composition needs a reconfigured, cross-layer-sharing circuit. Our fuzzy OOD split is composition-type — treat it as the adversarial case, and consider their suggested lever (recurrence / cross-layer sharing) as a future arm; our architecture already builds independent deep-copied layers per depth, so a weight-tied recurrence arm is a natural follow-up.
3. **Artifact guard.** *Delayed Robustness Is Not Grokking* (2611.41174) shows some "delayed emergence" results are softmax-collapse / Adam-gradient-scaling artifacts. When an OOD jump appears: verify stability across eval batches/protocol, check it reproduces across seeds, and check weight-norm/softmax-temperature trajectories around the jump.
4. **Constrained-rank models may grok later.** Subspace Crystallization: rank constraints delayed onset; capping embedding rank stopped 15/20 runs from grokking. **A multi-term arm inside the 200k run is the fair test of Method 2** — 50k was possibly never a fair horizon for it.

## 6. Evaluation Audit: Composition Equivalence

*Evaluating Compositional Generalization* (2611.13498, NeurIPS 2026 D&B) shows benchmarks overestimate compositional generalization when train/test splits contain **composition equivalences** — different module combinations that reduce to identical end-to-end functions. Direct models exploit these and look compositional without being so.

One-hour audit for the fuzzy task: enumerate the truth-table / end-to-end function realized by each term pair; check whether any *test* pair's function equals a *train* pair's function (e.g. two distinct term pairs computing identical fuzzy truth values over the input grid). If any equivalences exist, report both raw test accuracy and equivalence-adjusted accuracy. Also check **module coverage**: how often each term appears in different companion contexts in train vs test — coverage shift degrades performance monotonically per their analysis.

## 7. Priority Order

| # | Action | Cost | Expected value |
| --- | --- | --- | --- |
| 1 | **E1 term-identity auxiliary supervision** (+ warm-up schedule) | ~half day | Highest — supervised, measurable, uses existing labels; ORION + UFO precedents |
| 2 | **E5 diagnostics in 200k runs** (effective rank, term separability, milestones) | ~2 hours | High — mechanistic trajectory regardless of outcome |
| 3 | **Multi-term arm in the 200k run** | trivial (config) | High — fair horizon for Method 2 per rank-compression findings |
| 4 | E2 R2G repulsion across terms | ~half day | Medium-high — addresses D1 directly; risk: bounded softmax-code geometry |
| 5 | E4 mature-only application mask | ~1 hour | Medium — cheap insurance |
| 6 | E7 wider-Q/K interpretation (wave B, already running) | 0 | Medium — free theory check |
| 7 | Composition-equivalence audit (§6) | ~1 hour | Medium — protects against overestimated test numbers |
| 8 | E6 TPR role-binding multi-term variant | 1–2 days | Speculative but principled; do after E1 reads out |

## 8. Open Questions

- Does term-separability $S$ (E5.2) rise *spontaneously* in the unregularized 200k baseline (R2G's claim), or only under auxiliary pressure (UFO's premise)? This is the cleanest single experiment separating the two papers' worldviews.
- If E1's auxiliary head reaches ~100% *train* accuracy but low *OOD* accuracy, the code separates terms in-distribution only — the compositional failure would then live in the *reuse* of codes OOD, pointing to value-pathway/recurrence interventions rather than stronger code shaping.
- For multi-term: does gate specialization (E1-on-gates) emerge spontaneously at long horizons, or only when supervised?
- Linear attention capacity says exact storage is $d=2$ per head — yet the linear arm trains at all. Which retrieval criterion (approximate vs identification) is the fuzzy task actually exercising? A probe of retrieval error tolerance per head would connect our experiment to the theory's regime boundary.

## 9. Papers Read (with local PDFs)

All PDFs in `papers/`; rows with priorities/tags in `papers/papers_sheet.csv`.

**Read in depth:** 2612.26251 (R2G), 2611.11862 (UFOs), 2604.07822 (Loop-Think-&-Generalize), 2612.12889 (Depth Is Not Enough), 2608.30124 (TPR-Attention), 2612.03155 (Linear Attention Superlinear Capacity), 2603.25722 (No Hard Negatives Required), 2405.15071 (Grokked Transformers).

**Key supporting (abstract + targeted sections):** 2611.27087 (ORION), 2610.35112 (Subspace Crystallization), 2611.41174 (Delayed Robustness Is Not Grokking), 2611.19477 (Grokking Can Be Steered), 2611.03156 (Dissecting Geometric Constraints), 2612.06913 (Lie Generation for Linear Attention), 2603.16123 (Functorial Architectures), 2611.13498 (Composition Equivalence benchmark), 2605.16591 (Function-vector decomposition), 2612.19518 (PoFormer), 2406.02550 (Learning to grok).
