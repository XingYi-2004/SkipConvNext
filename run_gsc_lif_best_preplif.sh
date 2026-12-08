#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/media/lijin/SkipConvNext"
TRAIN_DIR="${TRAIN_DIR:-/media/lijin/SkipConvNext_lif_best}"
CONDA_ENV="${CONDA_ENV:-spik}"

if [[ ! -d "${TRAIN_DIR}" ]]; then
    echo "[ERROR] Training directory does not exist: ${TRAIN_DIR}" >&2
    exit 1
fi

cd "${TRAIN_DIR}"

if [[ ! -e Datasets ]]; then
    ln -s "${ROOT_DIR}/Datasets" Datasets
elif [[ ! -e Datasets/GSC && -d "${ROOT_DIR}/Datasets/GSC" ]]; then
    mkdir -p Datasets
    ln -s "${ROOT_DIR}/Datasets/GSC" Datasets/GSC
fi

RUN_LOG="logs/runs/gsc_lif_best_preplif_gpu3_$(date +%Y%m%d_%H%M%S).log"
mkdir -p logs/runs logs/logging/gsc checkpoints/gsc model_structure/gsc

echo "[INFO] Start GSC LIF best pre-PLIF run"
echo "[INFO] Train dir: ${TRAIN_DIR}"
echo "[INFO] Conda env: ${CONDA_ENV}"
echo "[INFO] GPU: 3"
echo "[INFO] Config: ASR2, GSC(L2), LIF, k=7, dilation=[1,4,7], rd=8, lr=2e-3, batch=1024, epochs=300"
echo "[INFO] Run log: ${RUN_LOG}"
echo

PYTHONUNBUFFERED=1 conda run --no-capture-output -n "${CONDA_ENV}" \
    python main_former_v2_gsc_spikconvnext.py 2>&1 | tee "${RUN_LOG}"
