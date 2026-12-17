"""Orchestrate the multi-group experiment sweep.

Defines every run of the 11 experiment groups, checks which ones already have
a summary.json (completed), and runs the remaining ones sequentially through
``compgen.runners.fuzzy_logic_contrastive`` with 8 parallel variant workers.
Pure stdlib; idempotent — safe to re-run after an interruption.
"""

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path("/home/mahdi/Workspace/Thesis")
RESULTS = REPO / "results/fuzzy_logic_contrastive/sweeps"
LOG_DIR = Path("/tmp/opencode/sweep_runs")

COMMON = [
    "--epochs", "200",
    "--batch-size", "64",
    "--num-train", "2000",
    "--num-eval", "1000",
    "--quiet",
    "--no-track",
    "--parallel", "8",
    "--pca-samples", "256",
]


@dataclass(frozen=True)
class Run:
    group: str
    label: str
    args: list


def build_runs() -> list:
    runs = []

    def define(group, label, **kw):
        args = []
        for key, value in kw.items():
            flag = "--" + key.replace("_", "-")
            args += [flag, str(value)]
        runs.append(Run(group, label, args))

    # E1: dose x seeds (seed 2024 exists for 0.05/0.1/0.25 in the root dir)
    for lam, seeds in [(0.05, [2025, 2026]), (0.1, [2025, 2026]), (0.25, [2025, 2026])]:
        for s in seeds:
            define("dose_seeds", f"lam{lam}_s{s}", lambda_contrastive=lam, seed=s)
    # E1b: low dose
    for s in [2024, 2025]:
        define("dose_seeds", f"lam0.02_s{s}", lambda_contrastive=0.02, seed=s)
    # E2: same-position matching at the OOD-best dose
    for s in [2024, 2025, 2026]:
        define("match_mode", f"spos_lam0.1_s{s}",
               lambda_contrastive=0.1, seed=s, positive_match="same_position")
    # E2b: match-mode x dose interaction
    for lam in [0.05, 0.25]:
        define("match_mode", f"spos_lam{lam}_s2024",
               lambda_contrastive=lam, seed=2024, positive_match="same_position")
    # E3: representation form
    for rep in ["row", "matrix"]:
        for s in [2024, 2025]:
            define("representation", f"{rep}_lam0.05_s{s}",
                   lambda_contrastive=0.05, seed=s, contrastive_representation=rep)
    # E4: harder task, 3 terms
    for lam in [0.05, 0.1]:
        for s in [2024, 2025]:
            define("task_scale", f"4v3t_lam{lam}_s{s}",
                   lambda_contrastive=lam, seed=s, task="logic_4var_3term")
    # E5: temperature
    for t in [0.5, 2.0]:
        for lam in [0.05, 0.1]:
            define("temperature", f"T{t}_lam{lam}_s2024",
                   lambda_contrastive=lam, temperature=t, seed=2024)
    # E6: data scale
    for lam in [0.05, 0.1]:
        define("data_scale", f"8k_lam{lam}_s2024",
               lambda_contrastive=lam, num_train=8000, seed=2024)
    # E7: batch size
    for b in [32, 128]:
        define("batch_size", f"b{b}_lam0.05_s2024",
               lambda_contrastive=0.05, batch_size=b, seed=2024)
    # E8: sequence length
    for lam in [0.05, 0.1]:
        define("seq_len", f"seq24_lam{lam}_s2024",
               lambda_contrastive=lam, seq_len=24, seed=2024)
    # E9: head count = latent-code width
    for h in [4, 16]:
        define("head_count", f"h{h}_lam0.05_s2024",
               lambda_contrastive=0.05, num_heads=h, seed=2024)
    # E10: depth
    for d in [1, 3]:
        define("depth", f"L{d}_lam0.05_s2024",
               lambda_contrastive=0.05, num_layers=d, seed=2024)
    # E11: task shape (3var_2t covered by existing dose runs)
    for task in ["logic_4var_2term", "logic_5var_2term"]:
        for lam in [0.05, 0.1]:
            define("task_shape", f"{task}_lam{lam}_s2024",
                   lambda_contrastive=lam, task=task, seed=2024)
    # E12: lambda breakdown
    for lam in [0.35, 0.75, 1.0, 1.5, 2.0]:
        define("lambda_breakdown", f"lam{lam}_s2024", lambda_contrastive=lam, seed=2024)
    for lam in [1.0, 2.0]:
        for s in [2025, 2026]:
            define("lambda_breakdown", f"lam{lam}_s{s}", lambda_contrastive=lam, seed=s)
    return runs


def is_complete(run: Run) -> bool:
    """True when a summary.json already exists under the group dir whose
    config matches this run's overriding arguments."""
    group_dir = RESULTS / run.group
    if not group_dir.is_dir():
        return False
    want = dict(zip(run.args[0::2], run.args[1::2]))
    for summary in group_dir.glob("*/summary.json"):
        config = json.loads((summary.parent / "config.json").read_text())
        if all(str(config.get(k[2:].replace("-", "_"), None)) == v for k, v in want.items()):
            return True
    return False


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    runs = build_runs()
    pending = [r for r in runs if not is_complete(r)]
    print(f"{len(runs)} runs defined, {len(runs) - len(pending)} already complete, "
          f"{len(pending)} to run", flush=True)
    for index, run in enumerate(pending):
        cmd = [sys.executable, "-m", "compgen.runners.fuzzy_logic_contrastive",
               *COMMON, *run.args,
               "--output-dir", str(RESULTS / run.group)]
        log_path = LOG_DIR / f"{run.group}_{run.label}.log"
        print(f"[{index + 1}/{len(pending)}] {run.group}/{run.label} -> {log_path}",
              flush=True)
        with log_path.open("w") as log:
            subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT,
                           check=False)
        if not is_complete(run):
            print(f"    FAILED or incomplete, see {log_path}", flush=True)
    print("ALL RUNS FINISHED", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
