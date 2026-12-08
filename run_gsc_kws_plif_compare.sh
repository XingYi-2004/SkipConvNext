#!/usr/bin/env bash
set -euo pipefail

cd /media/lijin/SkipConvNext

# =========================
# User settings
# =========================
CONDA_ENV="${CONDA_ENV:-spik}"
GPU_ID="${GPU_ID:-2}"
EPOCHS="${EPOCHS:-300}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}"
MAX_VALID_BATCHES="${MAX_VALID_BATCHES:-0}"
MAX_TEST_BATCHES="${MAX_TEST_BATCHES:-0}"
DISABLE_RESONANT_BRANCH="${DISABLE_RESONANT_BRANCH:-0}"

RUN_TAG="gsc_spikconvnext_kws_plif_gpu${GPU_ID}_$(date +%Y%m%d_%H%M%S)"
if [[ "${DISABLE_RESONANT_BRANCH}" == "1" ]]; then
    RUN_TAG="gsc_spikconvnext_no_resonant_gpu${GPU_ID}_$(date +%Y%m%d_%H%M%S)"
fi
RUN_LOG="logs/runs/${RUN_TAG}.log"
# =========================

mkdir -p logs/runs logs/logging/gsc checkpoints/gsc model_structure/gsc

echo "[INFO] Start GSC KWS-PLIF comparison run"
echo "[INFO] Workdir: $(pwd)"
echo "[INFO] Conda env: ${CONDA_ENV}"
echo "[INFO] GPU: ${GPU_ID}"
echo "[INFO] Epochs: ${EPOCHS}"
echo "[INFO] Batch size: ${BATCH_SIZE}"
if [[ "${MAX_TRAIN_BATCHES}" != "0" || "${MAX_VALID_BATCHES}" != "0" || "${MAX_TEST_BATCHES}" != "0" ]]; then
    echo "[INFO] Smoke limits: train=${MAX_TRAIN_BATCHES}, valid=${MAX_VALID_BATCHES}, test=${MAX_TEST_BATCHES}"
fi
echo "[INFO] Disable ResonantBranch: ${DISABLE_RESONANT_BRANCH}"
echo "[INFO] Run log: ${RUN_LOG}"
echo "[INFO] Git commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo

TMP_PY="$(mktemp /tmp/gsc_kws_plif_compare.XXXXXX.py)"
trap 'rm -f "${TMP_PY}"' EXIT

cat > "${TMP_PY}" <<PY
import datetime
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.getcwd())

# SpikingJelly auto-cuda compatibility with numpy>=1.24
if not hasattr(np, "int"):
    np.int = int

from best_config_GSC_former import Config
from datasets import GSC_dataloaders, SpecAugment
import main_former_v2_gsc_spikconvnext as train_script
from models.spikconvnext import SpikConvNext
from utils import build_optimizer, init_logger

# =========================
# Process-local config patch
# =========================
config = Config()

config.gpu = ${GPU_ID}
config.epochs = ${EPOCHS}
config.batch_size = ${BATCH_SIZE}
max_train_batches = int("${MAX_TRAIN_BATCHES}")
max_valid_batches = int("${MAX_VALID_BATCHES}")
max_test_batches = int("${MAX_TEST_BATCHES}")
disable_resonant_branch = bool(int("${DISABLE_RESONANT_BRANCH}"))

# Optimized comparison setting:
# Main model uses LIF; resonant branches use channel-wise PLIF.
config.neuron_type = "lif"
config.branch_neuron_type = "plif"
config.routing_pooling = "max"
config.branch_tau_step = 1.5
config.scrmlp_expansion_ratio = 2
config.disable_resonant_branch = disable_resonant_branch

# Make output names easier to distinguish.
config.run_name = "spikconvnext_kws_plif"
if config.disable_resonant_branch:
    config.run_name = "spikconvnext_no_resonant"
config.current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
config.run_info = (
    f"||{config.dataset}"
    f"||{config.depths}depths"
    f"||{config.window_size}ms"
    f"||bins={config.hop_length}"
    f"||lr_w={config.lr_w}"
    f"||heads={config.num_heads}"
    f"||neuron={config.neuron_type}"
    f"||branch={config.branch_neuron_type}"
    f"||pool={config.routing_pooling}"
    f"||scr={config.scrmlp_expansion_ratio}"
    f"||no_resonant={config.disable_resonant_branch}"
)
config.wandb_run_name = config.run_name + f"||seed={config.seed}" + config.run_info
config.save_model_path = f"{config.wandb_run_name}_REPL_{config.current_time}.pt"

print("[INFO] Effective comparison config")
print(f"dataset={config.dataset}")
print(f"datasets_path={config.datasets_path}")
print(f"gpu={config.gpu}")
print(f"epochs={config.epochs}")
print(f"batch_size={config.batch_size}")
print(f"max_train_batches={max_train_batches}")
print(f"max_valid_batches={max_valid_batches}")
print(f"max_test_batches={max_test_batches}")
print(f"backend={config.backend}")
print(f"neuron_type={config.neuron_type}")
print(f"branch_neuron_type={config.branch_neuron_type}")
print(f"routing_pooling={config.routing_pooling}")
print(f"branch_tau_step={config.branch_tau_step}")
print(f"scrmlp_expansion_ratio={config.scrmlp_expansion_ratio}")
print(f"disable_resonant_branch={config.disable_resonant_branch}")
print(f"save_model_path={config.save_model_path}")
print()

logger = init_logger(config, "training")
train_script.logger = logger
logger.info("Logger is properly initialized and ready to use.")
logger.info("The GPU is {}".format(config.gpu))

if torch.cuda.is_available():
    device = torch.device(config.gpu)
else:
    device = torch.device("cpu")

print(f"[INFO] using device {device}")
print()

# Reproducibility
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


class LimitedLoader:
    def __init__(self, loader, max_batches, name):
        self.loader = loader
        self.max_batches = max_batches
        self.name = name

    def __iter__(self):
        for idx, batch in enumerate(self.loader):
            if idx >= self.max_batches:
                break
            yield batch

    def __len__(self):
        return min(len(self.loader), self.max_batches)


if max_train_batches > 0:
    train_loader = LimitedLoader(train_loader, max_train_batches, "train")
if max_valid_batches > 0:
    valid_loader = LimitedLoader(valid_loader, max_valid_batches, "valid")
if max_test_batches > 0:
    test_loader = LimitedLoader(test_loader, max_test_batches, "test")

print(
    "[INFO] Dataloaders ready: "
    f"train_batches={len(train_loader)}, "
    f"valid_batches={len(valid_loader)}, "
    f"test_batches={len(test_loader)}"
)

for hidden_dim in config.n_hidden_neurons_list:
    config.n_hidden_neurons = hidden_dim
    config.hidden_dims = 4 * hidden_dim

    logger.info("The mF is: {}".format(config.mF))
    logger.info("The F is: {}".format(config.F))
    logger.info("The mT is: {}".format(config.mT))
    logger.info("The pS is: {}".format(config.pS))
    logger.info("The window_size is {}".format(config.window_size))
    logger.info("The hop_length is {}".format(config.hop_length))
    logger.info("The n_mels is {}".format(config.n_mels))
    logger.info("The hidden_dim is: {}".format(hidden_dim))
    logger.info("The spike_mode is: {}".format(config.spike_mode))
    logger.info("The neuron_type is: {}".format(getattr(config, "neuron_type", "lif")))
    logger.info("The branch_neuron_type is: {}".format(getattr(config, "branch_neuron_type", "none")))
    logger.info("The routing_pooling is: {}".format(getattr(config, "routing_pooling", "none")))
    logger.info("The scrmlp_expansion_ratio is: {}".format(getattr(config, "scrmlp_expansion_ratio", "none")))
    logger.info("The disable_resonant_branch is: {}".format(getattr(config, "disable_resonant_branch", False)))
    logger.info("The block_mode is :{}".format(config.block_type))
    logger.info("The gate_v_threshold is: {}".format(config.gate_v_threshold))

    print("[INFO] Building model...")
    model = SpikConvNext(config).to(device)

    now = datetime.datetime.now()
    formatted_time = now.strftime("%Y%m%d_%H%M%S")
    folder_path = os.path.join("model_structure", config.dataset)
    os.makedirs(folder_path, exist_ok=True)
    filename = os.path.join(folder_path, f"model_structure_{config.dataset}_{formatted_time}.txt")
    with open(filename, "w") as f:
        print(model, file=f)

    model_size = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"===> Dataset    = {config.dataset}")
    print(f"===> Model type = {config.model_type}")
    print(f"===> Model size = {model_size:.6f} MB")
    print("[INFO] Starting training loop now...")
    print()

    logger.info("Model size:{}MB".format(model_size))
    logger.info("lr_w: {}".format(config.lr_w))
    logger.info("weight_decay: {}".format(config.weight_decay))

    optimizer = build_optimizer(config, model)
    scheduler, use_plateau = train_script.build_scheduler(config, optimizer, train_loader)

    scheduler_type = getattr(config, "scheduler_type", "cosine")
    logger.info("Scheduler type: {}".format(scheduler_type))

    if scheduler_type == "cosine":
        logger.info("T_max: {}".format(getattr(config, "t_max", 40)))
    elif scheduler_type == "step":
        logger.info(
            "Step size: {}, Gamma: {}".format(
                getattr(config, "step_size", 30),
                getattr(config, "gamma", 0.1),
            )
        )
    elif scheduler_type == "plateau":
        logger.info(
            "Plateau patience: {}, Factor: {}".format(
                getattr(config, "plateau_patience", 10),
                getattr(config, "plateau_factor", 0.5),
            )
        )
    elif scheduler_type == "onecycle":
        logger.info(
            "Max LR: {}, Pct start: {}".format(
                getattr(config, "max_lr", 5e-3),
                getattr(config, "pct_start", 0.3),
            )
        )

    train_script.augs = SpecAugment(config)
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
