#!/usr/bin/env bash
set -euo pipefail

PROJ_DIR="${PROJ_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
# Path to the Isaac Sim 5.1 Singularity/Apptainer image (required).
SANDBOX="${ISAAC_SANDBOX:?set ISAAC_SANDBOX to the Isaac Sim 5.1 .sif image}"
# Writable cache/log directory for Omniverse Kit.
KIT_DIR="${KIT_DIR:-$HOME/.cache/avs_isaac_kit}"

mkdir -p "${KIT_DIR}/cache" "${KIT_DIR}/data/Kit/Isaac-Sim Python/5.1" "${KIT_DIR}/logs"

# 1. 建立無頭 EGL Vulkan ICD 設定檔（解決無 X11 視窗環境下的 ERROR_INCOMPATIBLE_DRIVER）
cat << 'JSON' > "${KIT_DIR}/nvidia_egl_icd.json"
{
    "file_format_version" : "1.0.1",
    "ICD" : {
        "library_path" : "libEGL_nvidia.so.0",
        "api_version" : "1.3.194"
    }
}
JSON

# 2. 建立離線與隱私設定，跳過計算節點無外網導致的 120 秒連線逾時
cat << 'TOML' > "${KIT_DIR}/data/Kit/Isaac-Sim Python/5.1/user.config.toml"
[settings.app.extensions]
registryEnabled = false

[settings.exts."omni.kit.registry.nucleus"]
registries = []

[settings.privacy]
performanceData = false
personalData = false
TOML

# 3. 動態掛載運算節點上的圖形裝置節點
EXTRA_BINDS=""
[ -e /dev/nvidia-modeset ] && EXTRA_BINDS="${EXTRA_BINDS} --bind /dev/nvidia-modeset:/dev/nvidia-modeset"
[ -d /dev/dri ] && EXTRA_BINDS="${EXTRA_BINDS} --bind /dev/dri:/dev/dri"

env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER -u PYTHONHOME -u PYTHONPATH \
  singularity exec --nv ${EXTRA_BINDS} \
    --bind "${PROJ_DIR}:${PROJ_DIR}" \
    --bind "${KIT_DIR}/cache:/isaac-sim/kit/cache" \
    --bind "${KIT_DIR}/data:/isaac-sim/kit/data" \
    --bind "${KIT_DIR}/logs:/isaac-sim/kit/logs" \
    --pwd "${PROJ_DIR}" \
    "${SANDBOX}" \
    env VK_DRIVER_FILES="${KIT_DIR}/nvidia_egl_icd.json" \
        VK_ICD_FILENAMES="${KIT_DIR}/nvidia_egl_icd.json" \
        NO_ALBUMENTATIONS_UPDATE=1 \
        PYTHONPATH="${PROJ_DIR}" \
        /isaac-sim/python.sh "$@"
