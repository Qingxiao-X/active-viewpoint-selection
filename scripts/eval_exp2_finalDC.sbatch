#!/usr/bin/env bash
#SBATCH --job-name=eval_exp2_DC
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:rtx:1
#SBATCH --time=01:00:00
#SBATCH --output=logs/exp2_finalDC_evaluate_%j.log
#SBATCH --error=logs/exp2_finalDC_evaluate_%j.log

set -euo pipefail
export PYTHONUNBUFFERED=1
cd "${PROJ_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"

rm -rf results/exp2_noglasses_contam_finalDC
bash scripts/_isaac_exec.sh -m avs.evaluate \
  --config configs/isaac_example.yaml \
  train.datasets=[data/exp2_noglasses_contam] \
  train.out_dir=runs/exp2_noglasses_contam \
  eval.checkpoint=runs/exp2_noglasses_contam \
  eval.gallery_file=data/exp2_noglasses_contam/gallery.npz \
  eval.accept_file=runs/accept_formal_DC.json \
  eval.out_dir=results/exp2_noglasses_contam_finalDC \
  eval.scene_source=test_split \
  eval.episodes_per_scene=4 \
  eval.budget=5 \
  env.isaac.asym_skin_enabled=true \
  env.isaac.enable_glasses=false \
  perception.lens_contamination_enabled=true \
  env.isaac.debug_save_dir=null
