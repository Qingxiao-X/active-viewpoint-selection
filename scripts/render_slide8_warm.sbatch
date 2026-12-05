#!/usr/bin/env bash
#SBATCH --job-name=slide8_warm
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:rtx:1
#SBATCH --time=00:25:00
#SBATCH --output=logs/slide8_warm_%j.log
#SBATCH --error=logs/slide8_warm_%j.log

set -euo pipefail
export PYTHONUNBUFFERED=1
cd "${PROJ_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

bash scripts/_isaac_exec.sh scripts/render_slide8_one.py --exp exp1 || true
bash scripts/_isaac_exec.sh scripts/render_slide8_one.py --exp exp2 || true

.venv/bin/python scripts/stitch_slide8_grid.py

tar -czf avs_finalDC_complete.tar.gz \
  results/slide7_visuals \
  results/slide8_visuals \
  results/exp1_glasses_contam_finalDC \
  results/exp2_noglasses_contam_finalDC \
  runs/accept_formal_DC.json

ls -lh results/slide7_visuals/ results/slide8_visuals/ avs_finalDC_complete.tar.gz
