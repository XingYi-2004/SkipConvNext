#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="/media/lijin/SkipConvNext"
TRAIN_DIR="${TRAIN_DIR:-/media/lijin/SkipConvNext_lif_best}"
CONDA_ENV="${CONDA_ENV:-spik}"
GPU_ID="${GPU_ID:-0}"
DEPTHS="${DEPTHS:-3}"
EPOCHS="${EPOCHS:-300}"
BATCH_SIZE="${BATCH_SIZE:-1024}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-}"
WAIT_FOR_GPU_MEMORY_MB="${WAIT_FOR_GPU_MEMORY_MB:-0}"
SCHEDULER_TYPE="${SCHEDULER_TYPE:-}"
MLP_RATIO="${MLP_RATIO:-}"
DROPOUT_L="${DROPOUT_L:-}"
DROPOUT_P="${DROPOUT_P:-}"
AUG_F="${AUG_F:-}"
AUG_PS="${AUG_PS:-}"
T_MAX="${T_MAX:-}"
ETA_MIN="${ETA_MIN:-}"
SEED="${SEED:-}"
GATE_RESIDUAL="${GATE_RESIDUAL:-}"
GATE_RES_SCALE_INIT="${GATE_RES_SCALE_INIT:-}"
LAYER_SCALE_INIT="${LAYER_SCALE_INIT:-}"
MS_LAYER_SCALE_INIT="${MS_LAYER_SCALE_INIT:-}"
SCRMLP_LAYER_SCALE_INIT="${SCRMLP_LAYER_SCALE_INIT:-}"
SCRMLP_EXPANSION_RATIO="${SCRMLP_EXPANSION_RATIO:-}"
ROUTING_POOLING="${ROUTING_POOLING:-}"
BRANCH_NEURON_TYPE="${BRANCH_NEURON_TYPE:-}"
ROUTING_TYPE="${ROUTING_TYPE:-}"
TAR_WINDOW_SIZE="${TAR_WINDOW_SIZE:-}"
TAR_ENERGY_MODE="${TAR_ENERGY_MODE:-}"
TAR_TOPK="${TAR_TOPK:-}"
USE_TF_SEE="${USE_TF_SEE:-}"
TFSEE_STEM_DIM="${TFSEE_STEM_DIM:-}"
USE_LSA_BRANCH="${USE_LSA_BRANCH:-}"
LSA_NUM_HEADS="${LSA_NUM_HEADS:-}"
LSA_WINDOW_SIZE="${LSA_WINDOW_SIZE:-}"
RUN_NOTE="${RUN_NOTE:-depth_ablation}"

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

mkdir -p logs/runs logs/logging/gsc checkpoints/gsc model_structure/gsc

TAG_NOTE="$(echo "${RUN_NOTE}" | tr -cs '[:alnum:]_-' '_')"
RUN_TAG="gsc_lif_preplif_${TAG_NOTE}_depth${DEPTHS}_gpu${GPU_ID}_$(date +%Y%m%d_%H%M%S)"
RUN_LOG="logs/runs/${RUN_TAG}.log"

echo "[INFO] Start GSC pre-PLIF LIF depth ablation"
echo "[INFO] Train dir: ${TRAIN_DIR}"
echo "[INFO] Conda env: ${CONDA_ENV}"
echo "[INFO] GPU: ${GPU_ID}"
echo "[INFO] Depths: ${DEPTHS}"
echo "[INFO] Epochs: ${EPOCHS}"
echo "[INFO] Batch size: ${BATCH_SIZE}"
if [[ -n "${GRAD_ACCUM_STEPS}" ]]; then
    echo "[INFO] Gradient accumulation steps override: ${GRAD_ACCUM_STEPS}"
    echo "[INFO] Effective batch size: $((BATCH_SIZE * GRAD_ACCUM_STEPS))"
fi
if [[ -n "${SCHEDULER_TYPE}" ]]; then
    echo "[INFO] Scheduler override: ${SCHEDULER_TYPE}"
fi
if [[ -n "${MLP_RATIO}" ]]; then
    echo "[INFO] MLP ratio override: ${MLP_RATIO}"
fi
if [[ -n "${DROPOUT_L}" ]]; then
    echo "[INFO] Dropout_l override: ${DROPOUT_L}"
fi
if [[ -n "${DROPOUT_P}" ]]; then
    echo "[INFO] Dropout_p override: ${DROPOUT_P}"
fi
if [[ -n "${AUG_F}" ]]; then
    echo "[INFO] SpecAugment F override: ${AUG_F}"
fi
if [[ -n "${AUG_PS}" ]]; then
    echo "[INFO] SpecAugment pS override: ${AUG_PS}"
fi
if [[ -n "${T_MAX}" ]]; then
    echo "[INFO] Cosine T_max override: ${T_MAX}"
fi
if [[ -n "${ETA_MIN}" ]]; then
    echo "[INFO] Cosine eta_min override: ${ETA_MIN}"
fi
if [[ -n "${SEED}" ]]; then
    echo "[INFO] Seed override: ${SEED}"
fi
if [[ -n "${GATE_RESIDUAL}" ]]; then
    echo "[INFO] Gate residual override: ${GATE_RESIDUAL}"
fi
if [[ -n "${GATE_RES_SCALE_INIT}" ]]; then
    echo "[INFO] Gate residual scale init override: ${GATE_RES_SCALE_INIT}"
fi
if [[ -n "${LAYER_SCALE_INIT}" ]]; then
    echo "[INFO] LayerScale init override: ${LAYER_SCALE_INIT}"
fi
if [[ -n "${MS_LAYER_SCALE_INIT}" ]]; then
    echo "[INFO] MS LayerScale init override: ${MS_LAYER_SCALE_INIT}"
fi
if [[ -n "${SCRMLP_LAYER_SCALE_INIT}" ]]; then
    echo "[INFO] SCRMLP LayerScale init override: ${SCRMLP_LAYER_SCALE_INIT}"
fi
if [[ -n "${SCRMLP_EXPANSION_RATIO}" ]]; then
    echo "[INFO] SCRMLP expansion ratio override: ${SCRMLP_EXPANSION_RATIO}"
fi
if [[ -n "${ROUTING_POOLING}" ]]; then
    echo "[INFO] Routing pooling override: ${ROUTING_POOLING}"
fi
if [[ -n "${BRANCH_NEURON_TYPE}" ]]; then
    echo "[INFO] Branch neuron type override: ${BRANCH_NEURON_TYPE}"
fi
if [[ -n "${ROUTING_TYPE}" ]]; then
    echo "[INFO] Routing type override: ${ROUTING_TYPE}"
fi
if [[ -n "${TAR_WINDOW_SIZE}" ]]; then
    echo "[INFO] TAR window size override: ${TAR_WINDOW_SIZE}"
fi
if [[ -n "${TAR_ENERGY_MODE}" ]]; then
    echo "[INFO] TAR energy mode override: ${TAR_ENERGY_MODE}"
fi
if [[ -n "${TAR_TOPK}" ]]; then
    echo "[INFO] TAR topk override: ${TAR_TOPK}"
fi
if [[ -n "${USE_TF_SEE}" ]]; then
    echo "[INFO] TF-SEE override: ${USE_TF_SEE}"
fi
if [[ -n "${TFSEE_STEM_DIM}" ]]; then
    echo "[INFO] TF-SEE stem dim override: ${TFSEE_STEM_DIM}"
fi
if [[ -n "${USE_LSA_BRANCH}" ]]; then
    echo "[INFO] LSA branch override: ${USE_LSA_BRANCH}"
fi
if [[ -n "${LSA_NUM_HEADS}" ]]; then
    echo "[INFO] LSA num heads override: ${LSA_NUM_HEADS}"
fi
if [[ -n "${LSA_WINDOW_SIZE}" ]]; then
    echo "[INFO] LSA window size override: ${LSA_WINDOW_SIZE}"
fi
echo "[INFO] Baseline to beat: pre-PLIF depth=2 best valid/test = 96.24% / 95.94%"
if [[ "${WAIT_FOR_GPU_MEMORY_MB}" != "0" ]]; then
    echo "[INFO] Wait until GPU ${GPU_ID} memory <= ${WAIT_FOR_GPU_MEMORY_MB} MiB"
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

TMP_PY="$(mktemp /tmp/gsc_lif_preplif_depth.XXXXXX.py)"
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

from best_config_GSC_former import Config
from datasets import GSC_dataloaders, SpecAugment
import main_former_v2_gsc_spikconvnext as train_script
from models.spikconvnext import SpikConvNext
from utils import build_optimizer, count_parameters, init_logger

config = Config()
if "${SEED}":
    config.seed = int("${SEED}")
config.gpu = ${GPU_ID}
config.depths = ${DEPTHS}
config.epochs = ${EPOCHS}
config.batch_size = ${BATCH_SIZE}
if "${GRAD_ACCUM_STEPS}":
    config.grad_accum_steps = int("${GRAD_ACCUM_STEPS}")
if "${SCHEDULER_TYPE}":
    config.scheduler_type = "${SCHEDULER_TYPE}"
if "${MLP_RATIO}":
    mlp_ratio_value = float("${MLP_RATIO}")
    config.mlp_ratio = int(mlp_ratio_value) if mlp_ratio_value.is_integer() else mlp_ratio_value
if "${DROPOUT_L}":
    config.dropout_l = float("${DROPOUT_L}")
if "${DROPOUT_P}":
    config.dropout_p = float("${DROPOUT_P}")
if "${AUG_F}":
    config.F = int("${AUG_F}")
if "${AUG_PS}":
    config.pS = float("${AUG_PS}")
if "${T_MAX}":
    config.t_max = int("${T_MAX}")
if "${ETA_MIN}":
    config.eta_min = float("${ETA_MIN}")
if "${GATE_RESIDUAL}":
    config.gate_residual = "${GATE_RESIDUAL}".lower() in ("1", "true", "yes", "on")
if "${GATE_RES_SCALE_INIT}":
    config.gate_res_scale_init = float("${GATE_RES_SCALE_INIT}")
if "${LAYER_SCALE_INIT}":
    config.layer_scale_init = float("${LAYER_SCALE_INIT}")
if "${MS_LAYER_SCALE_INIT}":
    config.ms_layer_scale_init = float("${MS_LAYER_SCALE_INIT}")
if "${SCRMLP_LAYER_SCALE_INIT}":
    config.scrmlp_layer_scale_init = float("${SCRMLP_LAYER_SCALE_INIT}")
if "${SCRMLP_EXPANSION_RATIO}":
    scrmlp_expansion_ratio_value = float("${SCRMLP_EXPANSION_RATIO}")
    config.scrmlp_expansion_ratio = (
        int(scrmlp_expansion_ratio_value)
        if scrmlp_expansion_ratio_value.is_integer()
        else scrmlp_expansion_ratio_value
    )
if "${ROUTING_POOLING}":
    config.routing_pooling = "${ROUTING_POOLING}"
if "${BRANCH_NEURON_TYPE}":
    config.branch_neuron_type = "${BRANCH_NEURON_TYPE}"
if "${ROUTING_TYPE}":
    config.routing_type = "${ROUTING_TYPE}"
if "${TAR_WINDOW_SIZE}":
    config.tar_window_size = int("${TAR_WINDOW_SIZE}")
if "${TAR_ENERGY_MODE}":
    config.tar_energy_mode = "${TAR_ENERGY_MODE}"
if "${TAR_TOPK}":
    config.tar_topk = int("${TAR_TOPK}")
if "${USE_TF_SEE}":
    config.use_tf_see = "${USE_TF_SEE}".lower() in ("1", "true", "yes", "on")
if "${TFSEE_STEM_DIM}":
    config.tfsee_stem_dim = int("${TFSEE_STEM_DIM}")
if "${USE_LSA_BRANCH}":
    config.use_lsa_branch = "${USE_LSA_BRANCH}".lower() in ("1", "true", "yes", "on")
if "${LSA_NUM_HEADS}":
    config.lsa_num_heads = int("${LSA_NUM_HEADS}")
if "${LSA_WINDOW_SIZE}":
    config.lsa_window_size = int("${LSA_WINDOW_SIZE}")
config.neuron_type = "lif"
config.spike_mode = "lif"
config.run_name = f"spikconvnext_preplif_lif_${RUN_NOTE}_depth{config.depths}"
config.current_time = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
config.run_info = (
    f"||{config.dataset}"
    f"||{config.depths}depths"
    f"||{config.window_size}ms"
    f"||bins={config.hop_length}"
    f"||lr_w={config.lr_w}"
    f"||heads={config.num_heads}"
    f"||lif_preplif"
    f"||sched={getattr(config, 'scheduler_type', 'cosine')}"
    f"||mlp={config.mlp_ratio:g}"
    f"||dp_l={config.dropout_l:g}"
    f"||dp_p={config.dropout_p:g}"
    f"||F={config.F}"
    f"||pS={config.pS:g}"
    f"||tmax={config.t_max}"
    f"||eta_min={getattr(config, 'eta_min', 0):g}"
    f"||batch={config.batch_size}"
)
config.wandb_run_name = config.run_name + f"||seed={config.seed}" + config.run_info
safe_note = "${TAG_NOTE}"[:48].strip("_") or "run"
config.save_model_path = (
    f"{safe_note}"
    f"_seed{config.seed}"
    f"_d{config.depths}"
    f"_gpu{config.gpu}"
    f"_REPL_{config.current_time}.pt"
)
config.make_plot = False

print("[INFO] Effective pre-PLIF LIF depth-ablation config")
print(f"dataset={config.dataset}")
print(f"datasets_path={config.datasets_path}")
print(f"gpu={config.gpu}")
print(f"depths={config.depths}")
print(f"epochs={config.epochs}")
print(f"batch_size={config.batch_size}")
print(f"grad_accum_steps={getattr(config, 'grad_accum_steps', 1)}")
print(f"effective_batch_size={config.batch_size * getattr(config, 'grad_accum_steps', 1)}")
print(f"neuron_type={config.neuron_type}")
print(f"spike_mode={config.spike_mode}")
print(f"scheduler_type={getattr(config, 'scheduler_type', 'cosine')}")
print(f"mlp_ratio={config.mlp_ratio:g}")
print(f"dropout_l={config.dropout_l:g}")
print(f"dropout_p={config.dropout_p:g}")
print(f"F={config.F}")
print(f"pS={config.pS:g}")
print(f"t_max={config.t_max}")
print(f"eta_min={getattr(config, 'eta_min', 0):g}")
print(f"gate_residual={getattr(config, 'gate_residual', False)}")
print(f"gate_res_scale_init={getattr(config, 'gate_res_scale_init', 0.1):g}")
print(f"layer_scale_init={getattr(config, 'layer_scale_init', 0):g}")
print(f"ms_layer_scale_init={getattr(config, 'ms_layer_scale_init', getattr(config, 'layer_scale_init', 0)):g}")
print(f"scrmlp_layer_scale_init={getattr(config, 'scrmlp_layer_scale_init', getattr(config, 'layer_scale_init', 0)):g}")
print(f"scrmlp_expansion_ratio={getattr(config, 'scrmlp_expansion_ratio', 2):g}")
print(f"routing_pooling={getattr(config, 'routing_pooling', 'mean')}")
print(f"branch_neuron_type={getattr(config, 'branch_neuron_type', config.neuron_type)}")
print(f"routing_type={getattr(config, 'routing_type', 'original')}")
print(f"tar_window_size={getattr(config, 'tar_window_size', 5)}")
print(f"tar_energy_mode={getattr(config, 'tar_energy_mode', 'rms')}")
print(f"tar_topk={getattr(config, 'tar_topk', 0)}")
print(f"use_tf_see={getattr(config, 'use_tf_see', False)}")
print(f"tfsee_stem_dim={getattr(config, 'tfsee_stem_dim', config.n_hidden_neurons // 4)}")
print(f"use_lsa_branch={getattr(config, 'use_lsa_branch', False)}")
print(f"lsa_num_heads={getattr(config, 'lsa_num_heads', 4)}")
print(f"lsa_window_size={getattr(config, 'lsa_window_size', 9)}")
print(f"dilation_rates={config.dilation_rates}")
print(f"reduction={config.reduction}")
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
logger.info("The grad_accum_steps is: {}".format(getattr(config, "grad_accum_steps", 1)))
logger.info(
    "The effective batch size is: {}".format(
        config.batch_size * getattr(config, "grad_accum_steps", 1)
    )
)
logger.info("The backend is: {}".format(config.backend))
logger.info("The num_heads is: {}".format(config.num_heads))
logger.info("The attn_window_size is: {}".format(config.attention_window))

print("[INFO] Building GSC dataloaders...")
train_loader, valid_loader, test_loader = GSC_dataloaders(config)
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
    logger.info("The neuron_type is: {}".format(getattr(config, "neuron_type", "lif")))
    logger.info("The block_mode is :{}".format(config.block_type))
    logger.info("The gate_v_threshold is: {}".format(config.gate_v_threshold))

    print("[INFO] Building SpikConvNext pre-PLIF LIF model...")
    model = SpikConvNext(config).to(device)

    formatted_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_path = os.path.join("model_structure", config.dataset)
    os.makedirs(folder_path, exist_ok=True)
    filename = os.path.join(
        folder_path,
        f"model_structure_preplif_lif_depth{config.depths}_{config.dataset}_{formatted_time}.txt",
    )
    with open(filename, "w") as f:
        print(model, file=f)

    model_size = count_parameters(model)
    print(f"===> Dataset    = {config.dataset}")
    print(f"===> Model type = {config.model_type}")
    print(f"===> Depths     = {config.depths}")
    print(f"===> Model size = {model_size:.6f} MB")
    print("[INFO] Starting training loop now...")
    print()

    logger.info("Model size:{}MB".format(model_size))
    logger.info("lr_w: {}".format(config.lr_w))
    logger.info("weight_decay: {}".format(config.weight_decay))

    optimizer = build_optimizer(config, model)
    if getattr(config, "scheduler_type", "cosine") == "cosine" and hasattr(config, "eta_min"):
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config.t_max,
            eta_min=config.eta_min,
        )
        use_plateau = False
    else:
        scheduler, use_plateau = train_script.build_scheduler(config, optimizer, train_loader)
    logger.info("Scheduler type: {}".format(getattr(config, "scheduler_type", "cosine")))
    if getattr(config, "scheduler_type", "cosine") == "cosine":
        logger.info("Cosine T_max: {}".format(getattr(config, "t_max", 40)))
        logger.info("Cosine eta_min: {}".format(getattr(config, "eta_min", 0.0)))
    if getattr(config, "scheduler_type", "cosine") == "step":
        logger.info(
            "Step size: {}, Gamma: {}".format(
                getattr(config, "step_size", 30), getattr(config, "gamma", 0.1)
            )
        )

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
