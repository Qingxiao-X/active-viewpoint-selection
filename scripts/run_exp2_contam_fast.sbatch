#!/usr/bin/env bash
#SBATCH --job-name=avs_exp2_contam
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gres=gpu:rtx:1
#SBATCH --time=01:15:00
#SBATCH --output=logs/exp2_contam_%j.log
#SBATCH --error=logs/exp2_contam_%j.log

set -euo pipefail
export PYTHONUNBUFFERED=1
PROJ_DIR="${PROJ_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
VENV_PY="${PROJ_DIR}/.venv/bin/python"
cd "${PROJ_DIR}"

NAME="exp2_noglasses_contam"

echo ">>> [1/4] Collect 30 scenes x 2 starts (${NAME}: asym_skin=true, glasses=false, lens_contam=true)"
bash "${PROJ_DIR}/scripts/_isaac_exec.sh" -m avs.collect \
  --config configs/isaac_example.yaml \
  env.isaac.asym_skin_enabled=true \
  env.isaac.enable_glasses=false \
  perception.lens_contamination_enabled=true \
  env.isaac.debug_save_dir=results/${NAME}/sample_renders \
  collect.n_scenes=30 \
  collect.starts_per_scene=2 \
  collect.out_dir=data/${NAME}

echo ">>> [2/4] Train MLP (${NAME})"
"${VENV_PY}" -m avs.train \
  --config configs/isaac_example.yaml \
  train.datasets=[data/${NAME}] \
  train.out_dir=runs/${NAME}

echo ">>> [3/4] Set identical operating point as Group 1 (min_top1_similarity=0.27, min_det_score=0.70)"
"${VENV_PY}" - <<'PY'
import json
data = {
    "accept": {
        "min_top1_similarity": 0.27,
        "min_margin": 0.0,
        "min_det_score": 0.70,
    },
    "calibration": {
        "min_top1_similarity": 0.27,
        "min_margin": 0.0,
        "calibrated": True,
        "note": "Matched operating point with exp1_glasses_contam for controlled comparison",
    },
}
with open("runs/exp2_noglasses_contam/accept.json", "w") as f:
    json.dump(data, f, indent=2)
print("Saved runs/exp2_noglasses_contam/accept.json")
PY

echo ">>> [4/4] Evaluate 4 Policies (${NAME}: 4 episodes/scene, budget=5)"
bash "${PROJ_DIR}/scripts/_isaac_exec.sh" -m avs.evaluate \
  --config configs/isaac_example.yaml \
  env.isaac.asym_skin_enabled=true \
  env.isaac.enable_glasses=false \
  perception.lens_contamination_enabled=true \
  env.isaac.debug_save_dir=null \
  train.datasets=[data/${NAME}] \
  train.out_dir=runs/${NAME} \
  eval.checkpoint=runs/${NAME} \
  eval.gallery_file=data/${NAME}/gallery.npz \
  eval.accept_file=runs/${NAME}/accept.json \
  eval.episodes_per_scene=4 \
  eval.budget=5 \
  eval.out_dir=results/${NAME}

echo "========================================================"
echo ">>> ${NAME} 全部完成！4 個 Policy 表現分數："
echo "========================================================"
cat results/${NAME}/summary.csv
echo ""
echo ">>> 成對比較 (paired.csv)："
cat results/${NAME}/paired.csv
