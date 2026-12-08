#!/usr/bin/env bash

THRESHOLD=500   # MB
INTERVAL=20

while true; do
  IDS=($(nvidia-smi --query-gpu=index,memory.used \
        --format=csv,nounits,noheader | awk -F',' -v t=$THRESHOLD '$2 < t {print $1}'))

  if [ ${#IDS[@]} -gt 0 ]; then
    GPU=${IDS[0]}
    echo "[INFO] Using GPU $GPU"
    export CUDA_VISIBLE_DEVICES=$GPU
    python main_former_v2_gsc_spikconvnext.py
    break
  fi

  echo "[INFO] No free GPU, retry..."
  sleep $INTERVAL
done
