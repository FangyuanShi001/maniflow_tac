#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  ./run_univtac_maniflow_baseline.sh MODE GPU ZARR_PATH [EXP_NAME] [train|smoke|resume] [RUN_DIR]

Examples:
  ./run_univtac_maniflow_baseline.sh visual 0 /data/zarr/pull_out_key/maniflow.zarr
  ./run_univtac_maniflow_baseline.sh vt 0 /data/zarr/pull_out_key/maniflow.zarr pull_out_key_vt smoke
  ./run_univtac_maniflow_baseline.sh visual 0 /data/zarr/pull_out_key/maniflow.zarr \
    pull_out_key_visual resume /data/outputs/2026.08.04/12.00.00_pull_out_key_visual

Optional environment variables:
  PYTHON_BIN           Python executable (default: python)
  MANIFLOW_OUTPUT_DIR  Output root (default: <repo>/ManiFlow/data/outputs)
  MANIFLOW_RUN_DIR     Existing run directory used by resume
  MANIFLOW_NUM_EPOCHS  Target total number of epochs (default from YAML: 800)
  MANIFLOW_VT_BATCH_SIZE  VT batch size (default: 64)
EOF
}

if (( $# < 3 || $# > 6 )); then
  usage >&2
  exit 2
fi

MODE=$1
GPU=$2
ZARR_PATH=$3
PROFILE=${5:-train}
RUN_DIR=${6:-${MANIFLOW_RUN_DIR:-}}
CALL_DIR=$PWD
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

if [[ "$ZARR_PATH" != /* ]]; then
  ZARR_PATH="$CALL_DIR/$ZARR_PATH"
fi

if [[ "$MODE" != "visual" && "$MODE" != "vt" ]]; then
  echo "MODE must be visual or vt, got: $MODE" >&2
  exit 2
fi

if [[ ! "$GPU" =~ ^[0-9]+$ ]]; then
  echo "GPU must be one non-negative integer, got: $GPU" >&2
  exit 2
fi

if [[ "$PROFILE" != "train" && "$PROFILE" != "smoke" && "$PROFILE" != "resume" ]]; then
  echo "PROFILE must be train, smoke, or resume, got: $PROFILE" >&2
  exit 2
fi

if [[ ! -d "$ZARR_PATH" ]]; then
  echo "Zarr directory does not exist: $ZARR_PATH" >&2
  exit 2
fi

if [[ ! -f "$ZARR_PATH/.zgroup" && ! -f "$ZARR_PATH/zarr.json" ]]; then
  echo "Not a Zarr v2/v3 root: $ZARR_PATH" >&2
  exit 2
fi

TASK_DIR=${ZARR_PATH%/*}
TASK_NAME=${TASK_DIR##*/}
EXP_NAME=${4:-${TASK_NAME}_maniflow_${MODE}}
PYTHON_BIN=${PYTHON_BIN:-python}
OUTPUT_ROOT=${MANIFLOW_OUTPUT_DIR:-$SCRIPT_DIR/data/outputs}
VT_BATCH_SIZE=${MANIFLOW_VT_BATCH_SIZE:-64}

if [[ ! "$EXP_NAME" =~ ^[A-Za-z0-9._-]+$ ]]; then
  echo "EXP_NAME may only contain letters, numbers, dot, underscore, and hyphen." >&2
  exit 2
fi

if [[ -n "${MANIFLOW_NUM_EPOCHS:-}" && ! "$MANIFLOW_NUM_EPOCHS" =~ ^[1-9][0-9]*$ ]]; then
  echo "MANIFLOW_NUM_EPOCHS must be a positive integer, got: $MANIFLOW_NUM_EPOCHS" >&2
  exit 2
fi

if [[ ! "$VT_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]]; then
  echo "MANIFLOW_VT_BATCH_SIZE must be a positive integer, got: $VT_BATCH_SIZE" >&2
  exit 2
fi

if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo "Python executable not found: $PYTHON_BIN" >&2
  exit 2
fi

if [[ "$PROFILE" == "resume" ]]; then
  if [[ -z "$RUN_DIR" ]]; then
    echo "resume requires RUN_DIR as the sixth argument or MANIFLOW_RUN_DIR." >&2
    exit 2
  fi
  if [[ "$RUN_DIR" != /* ]]; then
    RUN_DIR="$CALL_DIR/$RUN_DIR"
  fi
  if [[ ! -s "$RUN_DIR/checkpoints/latest.ckpt" ]]; then
    echo "Resume checkpoint is missing or empty: $RUN_DIR/checkpoints/latest.ckpt" >&2
    exit 2
  fi
  if [[ ! -s "$RUN_DIR/.hydra/config.yaml" ]]; then
    echo "Resume Hydra config is missing or empty: $RUN_DIR/.hydra/config.yaml" >&2
    exit 2
  fi

  "$PYTHON_BIN" - "$RUN_DIR/.hydra/config.yaml" "univtac_$MODE" "$ZARR_PATH" <<'PY'
import sys

from omegaconf import OmegaConf

config_path, expected_task, requested_zarr = sys.argv[1:]
cfg = OmegaConf.load(config_path)
stored_task = OmegaConf.select(cfg, "robotwin_task.name", default=None)
if stored_task is None:
    stored_task = OmegaConf.select(cfg, "task.name", default=None)
if stored_task != expected_task:
    raise SystemExit(
        f"Resume task mismatch: checkpoint={stored_task}, requested={expected_task}"
    )

expected_points = 1024 if expected_task == "univtac_visual" else 2048
stored_points = OmegaConf.select(cfg, "policy.visual_cond_len", default=None)
if stored_points != expected_points:
    raise SystemExit(
        f"Resume point-count mismatch: checkpoint={stored_points}, "
        f"requested={expected_points}"
    )

stored_zarr = OmegaConf.select(
    cfg, "robotwin_task.dataset.zarr_path", default=None
)
if stored_zarr is None:
    stored_zarr = OmegaConf.select(cfg, "task.dataset.zarr_path", default=None)
if stored_zarr != requested_zarr:
    print(
        f"Resume data path changed: {stored_zarr} -> {requested_zarr}",
        file=sys.stderr,
    )
PY
  HYDRA_RUN_DIR=$RUN_DIR
else
  HYDRA_RUN_DIR="$OUTPUT_ROOT/\${now:%Y.%m.%d}/\${now:%H.%M.%S}_$EXP_NAME"
fi

TRAIN_ARGS=(
  --config-name=maniflow_univtac_baseline_5090
  "task=univtac_${MODE}"
  "task.dataset.zarr_path=$ZARR_PATH"
  "exp_name=$EXP_NAME"
  "training.device=cuda:0"
  "hydra.run.dir=$HYDRA_RUN_DIR"
  "hydra.sweep.dir=$HYDRA_RUN_DIR"
  "multi_run.run_dir=$HYDRA_RUN_DIR"
  "multi_run.wandb_name_base=\${now:%Y.%m.%d-%H.%M.%S}_$EXP_NAME"
)

if [[ -n "${MANIFLOW_NUM_EPOCHS:-}" ]]; then
  TRAIN_ARGS+=("training.num_epochs=$MANIFLOW_NUM_EPOCHS")
fi

if [[ "$MODE" == "visual" ]]; then
  TRAIN_ARGS+=(
    policy.visual_cond_len=1024
    policy.pointcloud_encoder_cfg.num_points=1024
    dataloader.batch_size=64
    val_dataloader.batch_size=64
  )
else
  TRAIN_ARGS+=(
    policy.visual_cond_len=2048
    policy.pointcloud_encoder_cfg.num_points=2048
    dataloader.batch_size="$VT_BATCH_SIZE"
    val_dataloader.batch_size="$VT_BATCH_SIZE"
  )
fi

if [[ "$PROFILE" == "smoke" ]]; then
  TRAIN_ARGS+=(
    training.resume=false
    training.num_epochs=1
    training.max_train_steps=5
    training.max_val_steps=2
    training.val_every=1
    dataloader.batch_size=16
    dataloader.num_workers=4
    dataloader.persistent_workers=false
    val_dataloader.batch_size=16
    val_dataloader.num_workers=4
    checkpoint.save_ckpt=false
    logging.mode=offline
    logging.resume=false
  )
elif [[ "$PROFILE" == "resume" ]]; then
  TRAIN_ARGS+=(
    training.resume=true
    logging.resume=false
  )
else
  TRAIN_ARGS+=(
    training.resume=false
    logging.resume=false
  )
fi

printf 'ManiFlow %s: mode=%s gpu=%s data=%s output=%s\n' \
  "$PROFILE" "$MODE" "$GPU" "$ZARR_PATH" "$HYDRA_RUN_DIR"
cd "$SCRIPT_DIR"
CUDA_VISIBLE_DEVICES="$GPU" exec "$PYTHON_BIN" \
  -m maniflow.workspace.train_maniflow_robotwin_workspace \
  "${TRAIN_ARGS[@]}"
