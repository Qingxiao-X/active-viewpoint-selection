"""Build the main results table (slide 7 format) from evaluation output.

Reads the summary.csv written by ``avs.evaluate`` for both conditions and
prints a Markdown table. Run from the repository root after both
``eval_exp*_finalDC.sbatch`` jobs have finished:

    python scripts/make_results_table.py > results/main_table.md
"""

import argparse
import csv
import os

CONDITIONS = [
    ("Exp. 1: T-zone + Glasses", "results/exp1_glasses_contam_finalDC/summary.csv"),
    ("Exp. 2: T-zone Only", "results/exp2_noglasses_contam_finalDC/summary.csv"),
]
POLICIES = ["random", "greedy_heuristic", "greedy_preview", "learned"]


def _load(path):
    with open(path, newline="") as f:
        return {row["policy"]: row for row in csv.DictReader(f)}


def _fmt(x, pct=False, digits=2):
    v = float(x)
    if v != v:  # NaN
        return "n/a"
    return f"{v * 100:.0f}%" if pct else f"{v:.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="repository root")
    args = ap.parse_args()

    for title, rel in CONDITIONS:
        path = os.path.join(args.root, rel)
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}: run the evaluation job first")
        rows = _load(path)
        print(f"\n**{title}** (n = {rows[POLICIES[0]]['n_valid']} valid episodes per policy)\n")
        print("| Policy | Success Rate | Budget Exhausted | Mean Steps | Path Length (m) | Mean Previews |")
        print("|---|---:|---:|---:|---:|---:|")
        for p in POLICIES:
            r = rows[p]
            print(f"| {p} | {_fmt(r['success_rate'], pct=True)} | {_fmt(r['budget_exhausted_rate'], pct=True)} "
                  f"| {_fmt(r['mean_steps_to_success'])} | {_fmt(r['mean_path_length_m'], digits=3)} "
                  f"| {_fmt(r['mean_previews'])} |")


if __name__ == "__main__":
    main()
