#!/usr/bin/env bash
# ============================================================================
# Inference / reproduction launcher for the dual-stream (flow + role/seg) VPT Wan model.
#
# Runs `train.py --eval_only`, skipping training dataset loading and training steps
# so no WISA-80K training videos are needed on disk.
#
# Standard torchrun launch (single- or multi-node). Set topology via env vars:
# NNODES, NODE_RANK, NPROC_PER_NODE, MASTER_ADDR, MASTER_PORT.
#
# Triple-discrete (flow/seg) timestep conditioning is auto-enabled at load time when
# `cond_proj` weights are detected in `LORA_WEIGHTS_PATH`; during inference all three
# streams share the synchronized diffusion timestep (t_v = t_f = t_r, Paper Sec. 3.5).
# ============================================================================
set -euo pipefail

# ---- paths (override via env) ----------------------------------------------
SCRIPT_SELF="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_SELF}/../../../../.." && pwd)}"
SCRIPT_DIR="examples/training/sft/wan/3dgs_dissolve"

# Base Wan model: a local dir or a HuggingFace repo id.
PRETRAINED_MODEL_PATH="${PRETRAINED_MODEL_PATH:-Wan-AI/Wan2.1-T2V-1.3B-Diffusers}"
# Path to the trained VPT LoRA checkpoint (.safetensors or directory containing it). REQUIRED.
LORA_WEIGHTS_PATH="${LORA_WEIGHTS_PATH:-./checkpoints/vpt_lora/pytorch_lora_weights.safetensors}"

# ---- benchmark selection ---------------------------------------------------
# videophy | videophy2 | vbench
BENCHMARK="${BENCHMARK:-videophy}"
case "$BENCHMARK" in
  videophy)  VALIDATION_DATASET_FILE="${SCRIPT_DIR}/videophy.json"  ;;
  videophy2) VALIDATION_DATASET_FILE="${SCRIPT_DIR}/videophy2.json" ;;
  vbench)    VALIDATION_DATASET_FILE="${SCRIPT_DIR}/vbench.json"    ;;
  *) echo "Unknown BENCHMARK=$BENCHMARK" >&2; exit 2 ;;
esac

SAVE_VIDEOS_DIR="${SAVE_VIDEOS_DIR:-./outputs/wan_eval_${BENCHMARK}}"
OUTPUT_DIR="${OUTPUT_DIR:-./outputs/wan_infer_workdir}"

# ---- guidance knobs --------------------------------------------------------
WAN_VALIDATION_GUIDANCE_SCALE="${WAN_VALIDATION_GUIDANCE_SCALE:-1.8}"
WAN_VALIDATION_FLOW_GUIDANCE_SCALE="${WAN_VALIDATION_FLOW_GUIDANCE_SCALE:-0.0}"
WAN_VALIDATION_SEG_GUIDANCE_SCALE="${WAN_VALIDATION_SEG_GUIDANCE_SCALE:-0.0}"
WAN_VALIDATION_INNER_GUIDANCE="${WAN_VALIDATION_INNER_GUIDANCE:-1}"   # 1=inner (chain) CFG, 0=text-only CFG

# Optional Cross-step Auto-Guidance (Paper Sec. 3.5, Eq. 4):
#   Provide an intermediate checkpoint (e.g. step 001600) via WAN_AUTOGUIDANCE_BAD_LORA
#   and set WAN_AUTOGUIDANCE_WEIGHT = 1 + gamma (e.g. 2.2 for paper's gamma = 1.2).
WAN_AUTOGUIDANCE_BAD_LORA="${WAN_AUTOGUIDANCE_BAD_LORA:-}"
WAN_AUTOGUIDANCE_WEIGHT="${WAN_AUTOGUIDANCE_WEIGHT:-1.0}"

# ---- eval env consumed by the validation code ------------------------------
export WAN_EVAL_STYLE="$BENCHMARK"
export WAN_EVAL_VIDEO_FPS="${WAN_EVAL_VIDEO_FPS:-16}"
case "$BENCHMARK" in
  videophy|videophy2) export WAN_SKIP_EXISTING_VIDEO="${WAN_SKIP_EXISTING_VIDEO:-1}" ;;
  *)                  export WAN_SKIP_EXISTING_VIDEO="${WAN_SKIP_EXISTING_VIDEO:-0}" ;;
esac
export WAN_VALIDATION_MAX_VIDEOS_PER_FORWARD="${WAN_VALIDATION_MAX_VIDEOS_PER_FORWARD:-5}"
export WAN_VALIDATION_GUIDANCE_SCALE WAN_VALIDATION_FLOW_GUIDANCE_SCALE \
       WAN_VALIDATION_SEG_GUIDANCE_SCALE WAN_VALIDATION_INNER_GUIDANCE \
       WAN_AUTOGUIDANCE_BAD_LORA WAN_AUTOGUIDANCE_WEIGHT

# inner-guidance boolean flag
if [[ "$WAN_VALIDATION_INNER_GUIDANCE" =~ ^(0|false|no|off)$ ]]; then
  INNER_FLAG=(--no-validation_enable_inner_guidance)
else
  INNER_FLAG=(--validation_enable_inner_guidance)
fi

AUTOGUIDANCE_FLAGS=(--autoguidance_weight "$WAN_AUTOGUIDANCE_WEIGHT")
if [[ -n "$WAN_AUTOGUIDANCE_BAD_LORA" ]]; then
  AUTOGUIDANCE_FLAGS+=(--autoguidance_bad_lora_path "$WAN_AUTOGUIDANCE_BAD_LORA")
fi

# ---- distributed topology (standard torchrun) ------------------------------
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
NPROC_PER_NODE="${NPROC_PER_NODE:-$(nvidia-smi -L 2>/dev/null | wc -l)}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29500}"
DP_DEGREE=$(( NNODES * NPROC_PER_NODE ))

cd "$REPO_ROOT"

echo "-------------------- infer.sh --------------------"
echo "benchmark=$BENCHMARK  nodes=$NNODES x gpus=$NPROC_PER_NODE (dp=$DP_DEGREE)"
echo "gs=$WAN_VALIDATION_GUIDANCE_SCALE flow=$WAN_VALIDATION_FLOW_GUIDANCE_SCALE seg=$WAN_VALIDATION_SEG_GUIDANCE_SCALE inner=$WAN_VALIDATION_INNER_GUIDANCE"
if [[ -n "$WAN_AUTOGUIDANCE_BAD_LORA" ]]; then
  echo "autoguidance_w=$WAN_AUTOGUIDANCE_WEIGHT  bad_lora=$WAN_AUTOGUIDANCE_BAD_LORA"
fi
echo "save_videos_dir=$SAVE_VIDEOS_DIR"
echo "--------------------------------------------------"

torchrun --nproc_per_node="$NPROC_PER_NODE" --nnodes="$NNODES" --node_rank="$NODE_RANK" --master_addr="$MASTER_ADDR" --master_port="$MASTER_PORT" \
  train.py \
  --parallel_backend ptd --pp_degree 1 --dp_degree "$DP_DEGREE" --dp_shards 1 --cp_degree 1 --tp_degree 1 \
  --model_name wan \
  --pretrained_model_name_or_path "$PRETRAINED_MODEL_PATH" \
  --eval_only \
  --train_steps 0 \
  --save_videos_dir "$SAVE_VIDEOS_DIR" \
  --val_num_per_prompt 1 \
  --val_batch_size 1 \
  --validation_guidance_scale "$WAN_VALIDATION_GUIDANCE_SCALE" \
  --validation_flow_guidance_scale "$WAN_VALIDATION_FLOW_GUIDANCE_SCALE" \
  --validation_seg_guidance_scale "$WAN_VALIDATION_SEG_GUIDANCE_SCALE" \
  "${INNER_FLAG[@]}" \
  "${AUTOGUIDANCE_FLAGS[@]}" \
  --dataloader_num_workers 1 \
  --training_type lora \
  --load_lora_weights11 "$LORA_WEIGHTS_PATH" \
  --seed 42 \
  --rank 32 \
  --lora_alpha 32 \
  --target_modules 'blocks.*(to_q|to_k|to_v|to_out.0)' \
  --enable_slicing \
  --enable_tiling \
  --validation_dataset_file "$VALIDATION_DATASET_FILE" \
  --tracker_name "finetrainers-wan-${BENCHMARK}" \
  --output_dir "$OUTPUT_DIR" \
  --init_timeout 2600 --nccl_timeout 2600 \
  --report_to none

echo "-------------------- done: videos in ${SAVE_VIDEOS_DIR} --------------------"
