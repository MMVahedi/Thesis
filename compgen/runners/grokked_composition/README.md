# GrokkedTransformer composition experiment

Native PyTorch port of the GrokkedTransformer composition task: dataset
generation/loading, a GPT-2-style causal decoder with the paper's switches,
step-based training at paper scale, and configurable attention/contrastive
comparison variants.

## Quick smoke run

From the repository root:

```bash
venv/bin/python -m compgen.runners.grokked_composition \
  --preset smoke \
  --data-dir data/grokked_composition_smoke \
  --output-dir results/grokked_composition_smoke \
  --max-steps 20 --eval-every-steps 10 \
  --save-step 10 --save-step-dense 10 --save-step-dense-interval 5 \
  --quiet
```

This generates a tiny dataset, trains the softmax baseline, writes
checkpoints/metrics/history/predictions/config/summary under a fresh UUID
directory, and prints the run directory.

Enable tracking with `--track` (or pass `--tracking-uri` to point MLflow at a
non-default store):

```bash
venv/bin/python -m compgen.runners.grokked_composition \
  --preset smoke --track --tracking-uri sqlite:////tmp/grokked_smoke.db \
  --data-dir data/grokked_composition_smoke \
  --output-dir results/grokked_composition_smoke --quiet
```

## Paper-scale baseline

With no overrides (or `--preset paper`) the defaults match the reference main
command: block size 10, batch 512, lr 1e-4, warmup 2000 constant schedule,
AdamW weight decay 0.01, fp16, 1.5M steps, fresh GPT-2-style initialization,
added vocabulary tokens, checkpoints every 50k steps plus dense checkpoints every
2k steps through 40k, and evaluation/prediction every 50k steps. Layer count,
widths, dataset ratio, and every other knob are flags:

```bash
venv/bin/python -m compgen.runners.grokked_composition \
  --data-dir data/grokked_composition \
  --output-dir results/grokked_composition \
  --phi 12.6 --num-layers 4
```

### Reusing an existing dataset

Pass `--no-generate-data --dataset-dir <path>` to skip generation and load an
existing `composition.<entities>.<relations>.<phi>` directory:

```bash
venv/bin/python -m compgen.runners.grokked_composition \
  --no-generate-data \
  --dataset-dir data/grokked_composition/composition.2000.200.12.6 \
  --output-dir results/grokked_composition
```

### Multi-hop inferred chains

`--num-hops` (default `2`) controls the number of relation edges in every
inferred composition chain. The default preserves the reference two-hop task and
its legacy `composition.<entities>.<relations>.<phi>` dataset directory name;
other hop counts add a `.hop<num_hops>` suffix such as
`composition.2000.200.12.6.hop3`. A complete example uses `num_hops + 3` tokens,
so the configured `block_size` must be at least that large. For a quick three-hop
smoke run, enlarge the tiny graph enough to have OOD chains:

```bash
venv/bin/python -m compgen.runners.grokked_composition \
  --preset smoke --num-hops 3 --block-size 10 \
  --num-entities 100 --out-degree 8 \
  --data-dir data/grokked_composition_smoke_hop3 \
  --output-dir results/grokked_composition_smoke_hop3 --quiet
```

When reusing generated multi-hop data, point `--dataset-dir` at its hop-suffixed
directory, e.g.
`data/grokked_composition/composition.2000.200.12.6.hop3`.

## Method comparison variants

Variants share all data, optimizer, and model settings and differ only in the
typed attention architecture and contrastive settings. `--attention-types` and
`--contrastive-lambdas` take space-separated (or comma-separated) lists and
form their cartesian product:

```bash
venv/bin/python -m compgen.runners.grokked_composition \
  --preset smoke \
  --attention-types softmax linear \
  --contrastive-lambdas 0.0 0.05 \
  --contrastive-representation code \
  --temperature 1.0 --positive-match any \
  --data-dir data/grokked_composition_smoke \
  --output-dir results/grokked_composition_smoke --quiet
```

`--contrastive-representation` selects the final decoder layer's response-token
attention reduction: `code` (response token's attention to itself across heads,
default), `row` (response token's attention row over keys), or `matrix` (full
flattened final-layer attention). A zero coefficient reduces exactly to the task
cross-entropy loss. Positive coefficients add the shared-term contrastive loss
from `compgen.losses.combined_loss` using dataset `term_ids`.

## Outputs

Each invocation creates a fresh UUID directory under `--output-dir` containing:

- `config.json` — fully resolved configuration (enums, defaults, variant names)
- `<variant>/metrics.json` — final metrics, best step, per-step history and
  evaluations, checkpoint paths
- `<variant>/history.jsonl` — per-step training/evaluation rows
- `<variant>/predictions.json` — greedy predictions and correctness on test
  probes (when prediction is enabled)
- `<variant>/checkpoints/checkpoint-<step>/` — model/optimizer/scheduler state
- `summary.json` — variant names with final metrics

Validation and test-probe metrics include loss, greedy exact-match accuracy,
teacher-forced exact-match, and token accuracy; probe metrics are broken down by
`id_atomic`, `ood_atomic`, `train_inferred`, `test_inferred_iid`, and
`test_inferred_ood`. Runs are recorded through `compgen.tracking` when tracking
is enabled.
