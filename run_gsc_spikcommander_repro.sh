#!/usr/bin/env bash
set -euo pipefail

cd /media/lijin/SkipConvNext

CONDA_ENV="${CONDA_ENV:-spik}"
GPU_ID="${GPU_ID:-3}"
EPOCHS="${EPOCHS:-300}"
BATCH_SIZE="${BATCH_SIZE:-256}"
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
MAX_VALID_BATCHES="${MAX_VALID_BATCHES:-0}"
MAX_TEST_BATCHES="${MAX_TEST_BATCHES:-0}"
SCOMMANDER_VARIANT="${SCOMMANDER_VARIANT:-original}"
WAIT_FOR_GPU_MEMORY_MB="${WAIT_FOR_GPU_MEMORY_MB:-0}"

RUN_TAG="gsc_spikcommander_${SCOMMANDER_VARIANT}_gpu${GPU_ID}_$(date +%Y%m%d_%H%M%S)"
RUN_LOG="logs/runs/${RUN_TAG}.log"
mkdir -p logs/runs logs/logging/gsc checkpoints/gsc model_structure/gsc

echo "[INFO] Start GSC SpikCommander reproduction"
echo "[INFO] Workdir: $(pwd)"
echo "[INFO] Conda env: ${CONDA_ENV}"
echo "[INFO] GPU: ${GPU_ID}"
echo "[INFO] Epochs: ${EPOCHS}"
echo "[INFO] Batch size: ${BATCH_SIZE}"
echo "[INFO] SCommander variant: ${SCOMMANDER_VARIANT}"
if [[ "${WAIT_FOR_GPU_MEMORY_MB}" != "0" ]]; then
    echo "[INFO] Wait until GPU ${GPU_ID} memory <= ${WAIT_FOR_GPU_MEMORY_MB} MiB"
fi
if [[ "${MAX_TRAIN_BATCHES}" != "0" || "${MAX_VALID_BATCHES}" != "0" || "${MAX_TEST_BATCHES}" != "0" ]]; then
    echo "[INFO] Smoke limits: train=${MAX_TRAIN_BATCHES}, valid=${MAX_VALID_BATCHES}, test=${MAX_TEST_BATCHES}"
fi
echo "[INFO] Run log: ${RUN_LOG}"
echo

if [[ "${WAIT_FOR_GPU_MEMORY_MB}" != "0" ]]; then
    while true; do
        USED_MB="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU_ID}" | tr -d ' ')"
        if [[ "${USED_MB}" -le "${WAIT_FOR_GPU_MEMORY_MB}" ]]; then
            echo "[INFO] GPU ${GPU_ID} is available: ${USED_MB} MiB used"
            break
        fi
        echo "[INFO] GPU ${GPU_ID} busy: ${USED_MB} MiB used; sleeping 300s"
        sleep 300
    done
fi

TMP_PY="$(mktemp /tmp/gsc_spikcommander_repro.XXXXXX.py)"
trap 'rm -f "${TMP_PY}"' EXIT

cat > "${TMP_PY}" <<PY
import datetime
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.getcwd())

if not hasattr(np, "int"):
    np.int = int

from best_config_GSC_spikcommander import Config
from datasets import GSC_dataloaders, SpecAugment
import main_former_v2_gsc_spikconvnext as train_script
from models.spikcommander import SpikCommander
from utils import count_parameters, init_logger


class LimitedLoader:
    def __init__(self, loader, max_batches):
        self.loader = loader
        self.max_batches = max_batches

    def __iter__(self):
        for idx, batch in enumerate(self.loader):
            if idx >= self.max_batches:
                break
            yield batch

    def __len__(self):
        return min(len(self.loader), self.max_batches)


config = Config()
config.gpu = ${GPU_ID}
config.epochs = ${EPOCHS}
config.batch_size = ${BATCH_SIZE}
config.scheduler_type = getattr(config, "scheduler_type", "cosine")
config.dilation_rates = getattr(config, "dilation_rates", "mstasa")
config.model_type = "spikcommander"
config.scommander_variant = "${SCOMMANDER_VARIANT}"
config.run_name = f"spikcommander_{config.scommander_variant}"
config.current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
config.run_info = (
    f"||{config.dataset}"
    f"||{config.depths}depths"
    f"||{config.window_size}ms"
    f"||bins={config.hop_length}"
    f"||lr_w={config.lr_w}"
    f"||heads={config.num_heads}"
    f"||block={config.block_type}"
    f"||variant={config.scommander_variant}"
    f"||batch={config.batch_size}"
)
config.wandb_run_name = config.run_name + f"||seed={config.seed}" + config.run_info
config.save_model_path = f"{config.wandb_run_name}_REPL_{config.current_time}.pt"

max_train_batches = int("${MAX_TRAIN_BATCHES}")
max_valid_batches = int("${MAX_VALID_BATCHES}")
max_test_batches = int("${MAX_TEST_BATCHES}")

print("[INFO] Effective SpikCommander config")
print(f"dataset={config.dataset}")
print(f"datasets_path={config.datasets_path}")
print(f"gpu={config.gpu}")
print(f"epochs={config.epochs}")
print(f"batch_size={config.batch_size}")
print(f"backend={config.backend}")
print(f"model_type={config.model_type}")
print(f"block_type={config.block_type}")
print(f"scommander_variant={config.scommander_variant}")
print(f"spike_mode={config.spike_mode}")
print(f"depths={config.depths}")
print(f"hidden={config.n_hidden_neurons_list}")
print(f"num_heads={config.num_heads}")
print(f"attention_window={config.attention_window}")
print(f"scheduler_type={config.scheduler_type}")
print(f"save_model_path={config.save_model_path}")
print()

logger = init_logger(config, "training")
train_script.logger = logger
logger.info("Logger is properly initialized and ready to use.")
logger.info("The GPU is {}".format(config.gpu))

device = torch.device(f"cuda:{config.gpu}" if torch.cuda.is_available() else "cpu")
print(f"[INFO] using device {device}")
print()

seed_val = config.seed
np.random.seed(seed_val)
torch.manual_seed(seed_val)
torch.cuda.manual_seed_all(seed_val)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

logger.info("##############################################\\n")
logger.info("Seed :{}".format(seed_val))
logger.info("The epoch is: {}".format(config.epochs))
logger.info("The batch size is : {}".format(config.batch_size))
logger.info("The backend is: {}".format(config.backend))
logger.info("The num_heads is: {}".format(config.num_heads))
logger.info("The attn_window_size is: {}".format(config.attention_window))

print("[INFO] Building GSC dataloaders...")
train_loader, valid_loader, test_loader = GSC_dataloaders(config)
if max_train_batches > 0:
    train_loader = LimitedLoader(train_loader, max_train_batches)
if max_valid_batches > 0:
    valid_loader = LimitedLoader(valid_loader, max_valid_batches)
if max_test_batches > 0:
    test_loader = LimitedLoader(test_loader, max_test_batches)
print(
    "[INFO] Dataloaders ready: "
    f"train_batches={len(train_loader)}, "
    f"valid_batches={len(valid_loader)}, "
    f"test_batches={len(test_loader)}"
)

train_script.augs = SpecAugment(config)

for hidden_dim in config.n_hidden_neurons_list:
    config.n_hidden_neurons = hidden_dim
    config.hidden_dims = config.mlp_ratio * hidden_dim

    logger.info("The mF is: {}".format(config.mF))
    logger.info("The F is: {}".format(config.F))
    logger.info("The mT is: {}".format(config.mT))
    logger.info("The pS is: {}".format(config.pS))
    logger.info("The window_size is {}".format(config.window_size))
    logger.info("The hop_length is {}".format(config.hop_length))
    logger.info("The n_mels is {}".format(config.n_mels))
    logger.info("The hidden_dim is: {}".format(hidden_dim))
    logger.info("The spike_mode is: {}".format(config.spike_mode))
    logger.info("The block_mode is :{}".format(config.block_type))
    logger.info("The scommander_variant is :{}".format(config.scommander_variant))
    logger.info("The gate_v_threshold is: {}".format(config.gate_v_threshold))

    print("[INFO] Building SpikCommander model...")
    model = SpikCommander(config).to(device)

    now = datetime.datetime.now()
    formatted_time = now.strftime("%Y%m%d_%H%M%S")
    folder_path = os.path.join("model_structure", config.dataset)
    os.makedirs(folder_path, exist_ok=True)
    filename = os.path.join(folder_path, f"model_structure_spikcommander_{config.dataset}_{formatted_time}.txt")
    with open(filename, "w") as f:
        print(model, file=f)

    model_size = count_parameters(model)
    print(f"===> Dataset    = {config.dataset}")
    print(f"===> Model type = {config.model_type}")
    print(f"===> Model size = {model_size:.6f} MB")
    print("[INFO] Starting training loop now...")
    print()

    logger.info("Model size:{}MB".format(model_size))
    logger.info("lr_w: {}".format(config.lr_w))
    logger.info("weight_decay: {}".format(config.weight_decay))

    if config.optimizer_w == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=config.lr_w, betas=(0.9, 0.999))
    elif config.optimizer_w == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.lr_w,
            betas=(0.9, 0.999),
            weight_decay=config.weight_decay,
        )
    else:
        raise ValueError(f"Unsupported optimizer_w: {config.optimizer_w}")

    scheduler, use_plateau = train_script.build_scheduler(config, optimizer, train_loader)
    logger.info("Scheduler type: {}".format(getattr(config, "scheduler_type", "cosine")))
    if getattr(config, "scheduler_type", "cosine") == "cosine":
        logger.info("T_max: {}".format(getattr(config, "t_max", 40)))

    train_script.train_model(
        config,
        train_loader,
        valid_loader,
        test_loader,
        device,
        model,
        optimizer,
        scheduler,
        config.epochs,
        use_plateau,
    )

print("[INFO] Training finished.")
PY

PYTHONUNBUFFERED=1 conda run --no-capture-output -n "${CONDA_ENV}" python "${TMP_PY}" 2>&1 | tee "${RUN_LOG}"

echo
echo "[INFO] Finished. Run log: ${RUN_LOG}"
