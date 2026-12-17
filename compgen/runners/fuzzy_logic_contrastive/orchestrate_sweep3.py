"""Round-3 sweep: deeper transformers and further parameter combinations.

Waits for the round-2 orchestrator (orchestrate_sweep.py) to finish, then runs
~50 new runs through compgen.runners.fuzzy_logic_contrastive. Deep models
(4-8 layers) run with reduced variant parallelism to fit GPU memory; small
models keep 8 workers. Idempotent: skips runs whose summary already exists.
"""

import json
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

REPO = Path("/home/mahdi/Workspace/Thesis")
RESULTS = REPO / "results/fuzzy_logic_contrastive/sweeps3"
LOG_DIR = Path("/tmp/opencode/sweep3_runs")

COMMON8 = ["--epochs", "200", "--batch-size", "64", "--num-train", "2000",
           "--num-eval", "1000", "--quiet", "--no-track", "--parallel", "8",
           "--pca-samples", "256"]
COMMON4 = ["--epochs", "200", "--batch-size", "64", "--num-train", "2000",
           "--num-eval", "1000", "--quiet", "--no-track", "--parallel", "4",
           "--pca-samples", "256"]
COMMON2 = ["--epochs", "200", "--batch-size", "64", "--num-train", "2000",
           "--num-eval", "1000", "--quiet", "--no-track", "--parallel", "2",
           "--pca-samples", "256"]


@dataclass(frozen=True)
class Run:
    group: str
    label: str
    parallel: int
    args: list


RUNS: list = []


def define(group, label, parallel=8, **kw):
    args = []
    for key, value in kw.items():
        args += ["--" + key.replace("_", "-"), str(value)]
    RUNS.append(Run(group, label, parallel, args))


# --- A: depth scaling (4/6/8 layers), reduced workers ---
for depth, workers in [(4, 4), (6, 4), (8, 2)]:
    for lam in [0.05, 0.1]:
        define("depth", f"L{depth}_lam{lam}_s2024", parallel=workers,
               lambda_contrastive=lam, num_layers=depth, seed=2024)
# extend the depth curve with a second seed where it is cheapest
for lam in [0.05, 0.1]:
    define("depth", f"L4_lam{lam}_s2025", parallel=4,
           lambda_contrastive=lam, num_layers=4, seed=2025)
define("depth", "L5_lam0.05_s2024", parallel=4,
       lambda_contrastive=0.05, num_layers=5, seed=2024)
define("depth", "L8_lam0.05_s2025", parallel=2,
       lambda_contrastive=0.05, num_layers=8, seed=2025)
# deep + representation form
for rep in ["row", "matrix"]:
    define("depth_rep", f"L4_{rep}_lam0.05_s2024", parallel=4,
           lambda_contrastive=0.05, num_layers=4, seed=2024,
           contrastive_representation=rep)
# deep + same-position matching
define("depth_match", "L4_spos_lam0.05_s2024", parallel=4,
       lambda_contrastive=0.05, num_layers=4, seed=2024,
       positive_match="same_position")

# --- B: width scaling (256 wide), reduced workers ---
for depth in [2, 4]:
    define("width", f"w256_L{depth}_lam0.05_s2024", parallel=4,
           lambda_contrastive=0.05, hidden_dim=256, num_heads=16,
           num_layers=depth, seed=2024)
# narrow model as the other end of the width axis
define("width", "w64_lam0.05_s2024", parallel=8,
       lambda_contrastive=0.05, hidden_dim=64, seed=2024)

# --- C: more seeds in the promising regions ---
for s in [2027, 2028, 2029]:
    define("seeds", f"lam0.05_s{s}", lambda_contrastive=0.05, seed=s)
for s in [2027, 2028]:
    define("seeds", f"lin_lam0.1_s{s}", lambda_contrastive=0.1, seed=s)

# --- D: match mode, more seeds/dose ---
for s in [2025, 2026]:
    define("match_mode3", f"spos_lam0.05_s{s}",
           lambda_contrastive=0.05, seed=s, positive_match="same_position")
define("match_mode3", "spos_lam0.1_s2027",
       lambda_contrastive=0.1, seed=2027, positive_match="same_position")

# --- E: representation, more seeds/dose ---
for rep in ["row", "matrix"]:
    define("representation3", f"{rep}_lam0.1_s2026",
           lambda_contrastive=0.1, seed=2026, contrastive_representation=rep)
define("representation3", "row_lam0.25_s2024",
       lambda_contrastive=0.25, seed=2024, contrastive_representation="row")

# --- F: temperature, finer/extended ---
for t in [0.25, 0.75, 1.5]:
    define("temperature3", f"T{t}_lam0.05_s2024",
           lambda_contrastive=0.05, temperature=t, seed=2024)
define("temperature3", "T0.5_lam0.1_s2025",
       lambda_contrastive=0.1, temperature=0.5, seed=2025)

# --- G: data scale ---
for n in [4000, 8000]:
    define("data_scale3", f"n{n}_lam0.05_s2025",
           lambda_contrastive=0.05, num_train=n, seed=2025)

# --- H: batch size / pool size ---
define("batch_size3", "b16_lam0.05_s2024",
       lambda_contrastive=0.05, batch_size=16, seed=2024)

# --- I: sequence length ---
for q in [20, 28]:
    define("seq_len3", f"seq{q}_lam0.05_s2024",
           lambda_contrastive=0.05, seq_len=q, seed=2024)

# --- J: head count extremes ---
define("head_count3", "h2_lam0.05_s2024",
       lambda_contrastive=0.05, num_heads=2, seed=2024)
for s in [2025]:
    define("head_count3", f"h32_lam0.05_s{s}",
           lambda_contrastive=0.05, num_heads=32, seed=s)

# --- K: task scale, more seeds ---
define("task_scale3", "4v3t_lam0.05_s2026",
       lambda_contrastive=0.05, task="logic_4var_3term", seed=2026)
for s in [2025, 2026]:
    define("task_scale3", f"4v2t_lam0.05_s{s}",
           lambda_contrastive=0.05, task="logic_4var_2term", seed=s)

# --- L: optimization/regularization interactions ---
define("regularization", "drop0.3_lam0.05_s2024",
       lambda_contrastive=0.05, dropout_rate=0.3, seed=2024)
define("regularization", "wd0.01_lam0.05_s2025",
       lambda_contrastive=0.05, weight_decay=0.01, seed=2025)
define("regularization", "drop0.3_spos_lam0.05_s2024",
       lambda_contrastive=0.05, dropout_rate=0.3,
       positive_match="same_position", seed=2024)

# --- M: fill the dose curve between 0.1 and 0.25 ---
for lam, s in [(0.15, 2024), (0.15, 2025), (0.15, 2026)]:
    define("dose_fill", f"lam0.15_s{s}", lambda_contrastive=lam, seed=s)


def is_complete(run: Run) -> bool:
    group_dir = RESULTS / run.group
    if not group_dir.is_dir():
        return False
    want = dict(zip(run.args[0::2], run.args[1::2]))
    for summary in group_dir.glob("*/summary.json"):
        config = json.loads((summary.parent / "config.json").read_text())
        if all(str(config.get(k[2:].replace("-", "_"), None)) == v
               for k, v in want.items()):
            return True
    return False


def wait_for_round_two():
    while subprocess.run(["pgrep", "-f", "orchestrate_sweep"],
                         stdout=subprocess.DEVNULL).returncode == 0:
        time.sleep(60)


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"round 3 defined: {len(RUNS)} runs; waiting for round 2 to finish",
          flush=True)
    wait_for_round_two()
    pending = [r for r in RUNS if not is_complete(r)]
    print(f"{len(pending)} runs to execute", flush=True)
    for index, run in enumerate(pending):
        common = {8: COMMON8, 4: COMMON4, 2: COMMON2}[run.parallel]
        cmd = [sys.executable, "-m", "compgen.runners.fuzzy_logic_contrastive",
               *common, *run.args, "--output-dir", str(RESULTS / run.group)]
        log_path = LOG_DIR / f"{run.group}_{run.label}.log"
        print(f"[{index + 1}/{len(pending)}] {run.group}/{run.label} "
              f"(parallel={run.parallel}) -> {log_path}", flush=True)
        with log_path.open("w") as log:
            subprocess.run(cmd, cwd=REPO, stdout=log,
                           stderr=subprocess.STDOUT, check=False)
        if not is_complete(run):
            print(f"    FAILED or incomplete, see {log_path}", flush=True)
    print("ROUND 3 FINISHED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
