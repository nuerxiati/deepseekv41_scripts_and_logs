#!/usr/bin/env bash
# Single-node Ascend training. Run inside a dedicated container.
set -eo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
# Fill these locally or export them before running. Do not commit local values.
export COMPONENTS_ROOT="${COMPONENTS_ROOT:-}"
export MODEL_PATH="${MODEL_PATH:-}"
export TRAIN_FILE="${TRAIN_FILE:-}"
export TEST_FILE="${TEST_FILE:-}"
export RAY_HEAD="${RAY_HEAD:-}"
export NIC="${NIC:-}"
export LOG_PATH="${LOG_PATH:-}"
CANN_ENV="${CANN_ENV:-}"
SHMEM_LIB="${SHMEM_LIB:-}"
STEPS="${STEPS:-20}"
SUB_EXP_NAME="${SUB_EXP_NAME:-v5}"
export NNODES=1
export TRAINER_MODE="${TRAINER_MODE:-sync}"
export EP_SIZE="${EP_SIZE:-8}"
export EFSDP_SIZE="${EFSDP_SIZE:-1}"
export PREFETCH_FWD="${PREFETCH_FWD:-2}"
export PREFETCH_BWD="${PREFETCH_BWD:-2}"
# 推理 MegaMoE 用 2，训练 MegaMoE 用 mega_moe（自动切固定长度）
export ENABLE_FUSED_MC2="${ENABLE_FUSED_MC2:-0}"
export MEGAMOE_AUDIT="${MEGAMOE_AUDIT:-0}"
export EP_DISPATCHER="${EP_DISPATCHER:-all2all}"
export FIXED_LENGTH="${FIXED_LENGTH:-0}"
export DTYPE_OVERRIDES="${DTYPE_OVERRIDES:-0}"
export VERL_DSV41_OFFLOAD_PIN_MEMORY="${VERL_DSV41_OFFLOAD_PIN_MEMORY:-0}"
export FSDP_TURBO_SINGLETON_PREFETCH="${FSDP_TURBO_SINGLETON_PREFETCH:-$VERL_DSV41_OFFLOAD_PIN_MEMORY}"
export FSDP_TURBO_GRAD_D2H_STAGING="${FSDP_TURBO_GRAD_D2H_STAGING:-$VERL_DSV41_OFFLOAD_PIN_MEMORY}"
export FSDP_TURBO_GRAD_D2H_STAGING_SLOTS="${FSDP_TURBO_GRAD_D2H_STAGING_SLOTS:-4}"
export FSDP_TURBO_GRAD_D2H_STAGING_SLOT_MB="${FSDP_TURBO_GRAD_D2H_STAGING_SLOT_MB:-256}"
export UPDATE_PROFILE="${UPDATE_PROFILE:-false}"
export PROFILE_STEP="${PROFILE_STEP:-6}"
export PROFILE_RANKS="${PROFILE_RANKS:-0}"
die() { echo "$*" >&2; exit 2; }
for key in PREFETCH_FWD PREFETCH_BWD; do
    [[ ${!key} =~ ^(0|[1-9][0-9]*)$ ]] || die "$key 必须为非负整数"
done
[[ $TRAINER_MODE == sync || $TRAINER_MODE == colocate_async ]] || die "训练模式错误"
[[ $EP_SIZE =~ ^[1-9][0-9]*$ && $EFSDP_SIZE =~ ^[1-9][0-9]*$ ]] && (( EP_SIZE * EFSDP_SIZE == NNODES * 8 )) || die "EP × EFSDP 应等于总卡数"
[[ $ENABLE_FUSED_MC2 =~ ^(0|2)$ && $EP_DISPATCHER =~ ^(all2all|mega_moe)$ ]] || die "MegaMoE 参数错误"
[[ $FIXED_LENGTH =~ ^[01]$ && $MEGAMOE_AUDIT =~ ^[01]$ ]] || die "固定长度和审计开关只接受 0 或 1"
[[ $MEGAMOE_AUDIT == 0 || $ENABLE_FUSED_MC2 == 2 ]] || die "推理审计需要 ENABLE_FUSED_MC2=2"
if [[ $EP_DISPATCHER == mega_moe || $FIXED_LENGTH == 1 ]]; then
    export USE_DYNAMIC_BSZ=False MY_ENV_DSV41_TND_ALIGNMENT=1536
else
    export USE_DYNAMIC_BSZ=True MY_ENV_DSV41_TND_ALIGNMENT=8
fi
for key in COMPONENTS_ROOT MODEL_PATH TRAIN_FILE TEST_FILE RAY_HEAD NIC LOG_PATH; do
    [[ -n "${!key}" ]] || die "请先填写 $key，参见 shell_v5/README.md"
done
for key in COMPONENTS_ROOT MODEL_PATH TRAIN_FILE TEST_FILE LOG_PATH; do
    [[ "${!key}" = /* ]] || die "$key 需要绝对路径"
done
for key in DTYPE_OVERRIDES VERL_DSV41_OFFLOAD_PIN_MEMORY FSDP_TURBO_SINGLETON_PREFETCH FSDP_TURBO_GRAD_D2H_STAGING; do
    [[ "${!key}" =~ ^[01]$ ]] || die "$key 只能为 0 或 1"
done
for key in STEPS PROFILE_STEP FSDP_TURBO_GRAD_D2H_STAGING_SLOTS FSDP_TURBO_GRAD_D2H_STAGING_SLOT_MB; do
    [[ "${!key}" =~ ^[1-9][0-9]*$ ]] || die "$key 必须为正整数"
done
[[ $SUB_EXP_NAME =~ ^[A-Za-z0-9_-]+$ ]] || die "SUB_EXP_NAME 只支持字母、数字、横线和下划线"
[[ $UPDATE_PROFILE == true || $UPDATE_PROFILE == false ]] || die "UPDATE_PROFILE 必须为 true 或 false"
[[ $UPDATE_PROFILE == false || $PROFILE_STEP -le $STEPS ]] || die "采集步超过总步数"
[[ -f "$MODEL_PATH/config.json" && -f "$TRAIN_FILE" && -f "$TEST_FILE" ]] || die "请检查模型和数据文件"
for d in verl FSDPTurbo vllm vllm-ascend; do
    [[ -d "$COMPONENTS_ROOT/$d" ]] || die "缺少组件 $d"
done
FSDP_SRC="$COMPONENTS_ROOT/FSDPTurbo/fsdp_turbo"
if [[ $FSDP_TURBO_SINGLETON_PREFETCH == 1 ]]; then
    grep -q enable_singleton_unshard_prefetch "$FSDP_SRC/distributed/fine_grained_fully_shard/param_group.py" || die "请更新 FSDPTurbo 单分片预取实现"
fi
if [[ $FSDP_TURBO_GRAD_D2H_STAGING == 1 ]]; then
    [[ -f "$FSDP_SRC/distributed/fully_shard_parallel/grad_d2h_staging.py" ]] || die "请更新 FSDPTurbo 梯度中转实现"
fi
if [[ $DTYPE_OVERRIDES == 1 ]]; then
    [[ -f "$COMPONENTS_ROOT/verl/verl/workers/engine/fsdp/cpu_fp32_audit.py" ]] || die "请更新 verl 的 FP32 支持"
    grep -q _fp32_audit_updates "$FSDP_SRC/memory/swap_optimizer/swap_optimizer.py" || die "请更新 AdamWSwap 审计支持"
fi
if [[ -n "$CANN_ENV" ]]; then source "$CANN_ENV" || die "CANN 环境初始化失败"; fi
set -u
export DEVICE=npu
export TOKENIZER_PATH="$MODEL_PATH"
export WORKING_DIR="$COMPONENTS_ROOT/verl"
export CKPTS_DIR="${CKPTS_DIR:-$LOG_PATH/checkpoints/$SUB_EXP_NAME}"
_CUSTOM_OPP="$COMPONENTS_ROOT/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
for opp in "$COMPONENTS_ROOT/runtime_034/fla_npu/opp/vendors/fla_npu_transformer" "$_CUSTOM_OPP"; do
    if [[ -d "$opp" ]]; then
        export ASCEND_CUSTOM_OPP_PATH="$opp${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
        export LD_LIBRARY_PATH="$opp/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
done
if [[ -n "$SHMEM_LIB" ]]; then export LD_LIBRARY_PATH="$SHMEM_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; fi
export SKIP_MOE_PAD_TOKENS=0

export NPUS_PER_NODE=8
export GEN_TP=1
export GEN_DP=8
export GEN_EP=8
export CP_SIZE=1
export FSDP_SIZE=8
export SAMPLE_N=8
export TRAIN_BSZ=8
export MAX_PROMPT_LEN=1024
export MAX_RESPONSE_LEN=512
export MAX_PIXELS=331776
export VERL_DSV41_MAX_IMAGE_PIXELS=${MAX_PIXELS}
export BALANCE_BATCH=True
export USE_REMOVE_PADDING=True
export ACTOR_PPO_MAX_TOKEN_LEN=2048
export OPTIMIZER=AdamWSwap
export OPTIMIZER_IMPL=fsdp_turbo.memory.swap_optimizer
if [ "${OPTIMIZER}" = "AdamW" ]; then export VERL_DSV41_LAZY_OPTIMIZER_LOAD=1; else export VERL_DSV41_LAZY_OPTIMIZER_LOAD=0; fi
export CHUNK_LOSS=0
export CHUNK_LOSS_SIZE=512
export RECOMPUTE_PLAN='["model.layers.{*}"]'
export VERL_DSV41_MEM_PHASE=1
export VERL_DSV41_MEM_SNAPSHOT_STEP=0
export MY_ENV_DSV41_CP_PAD_MULTIPLE=8
export MY_ENV_DSV41_CP_KEEP_TRAIN_MODE=1
export MY_ENV_DSV41_CP_GATHER_OUTPUT=1
export MY_ENV_UPDATE_PROFILE=${MY_ENV_UPDATE_PROFILE:-1}
export MY_ENV_FUSED_SINKHORN=${MY_ENV_FUSED_SINKHORN:-1}
export MY_ENV_FUSED_MHC_POST=${MY_ENV_FUSED_MHC_POST:-1}
export USE_KL=${USE_KL:-0}
export MY_ENV_DSV41_ENGRAM_SHARE_MODEL=1
export MY_ENV_DSV41_ENGRAM_SPREAD=1
export MY_ENV_DSV41_NUMA_INTERLEAVE=0
export VLLM_ENGRAM_DP_SHARED_MEMORY=1
export MY_ENV_VLLM_SLEEP_PIN_MEMORY=${MY_ENV_VLLM_SLEEP_PIN_MEMORY:-0}
export FREE_CACHE_ENGINE=False
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.36}
export MY_ENV_DSV41_FEATURES=thpoff
export MY_ENV_DSV41_DISABLE_THP=1
export MY_ENV_DSV41_ENGRAM_FETCH_PROBE=1
export MY_ENV_DSV41_ENGRAM_FETCH_PROBE_CALLS=64
export MY_ENV_DSV41_AB_RECOMPUTE_FULL=1
export VERL_DSV41_CPU_FP32=$DTYPE_OVERRIDES
export VERL_DSV41_SWAP_FP32_AUDIT=$DTYPE_OVERRIDES
export VERL_DSV41_DIRECT_SHARD_LOAD=1
export VERL_DSV41_LOCAL_EXPERT_EXPORT=${VERL_DSV41_LOCAL_EXPERT_EXPORT:-1}
if [[ "$DTYPE_OVERRIDES" == 1 ]]; then
    export VERL_DSV41_RETAIN_UPDATED_PARAMS=0
else
    export VERL_DSV41_RETAIN_UPDATED_PARAMS=defer
fi
export VERL_DSV41_ALIGN_NOBI=${VERL_DSV41_ALIGN_NOBI:-1}
export VERL_DSV41_VISION=0
export VERL_DSV41_EMPTY_CACHE_AFTER_BUILD=1
export VERL_DSV41_EMPTY_CACHE_BEFORE_OPT=1
export VERL_DSV41_OPT_STATE_DEBUG_DIR="$LOG_PATH/opt_state_debug"
mkdir -p "$VERL_DSV41_OPT_STATE_DEBUG_DIR"
export MY_ENV_TRAIN_FUSED_VISION_ATTN=1
export MY_ENV_TRAIN_SPARSE_FLASH_ATTN=${MY_ENV_TRAIN_SPARSE_FLASH_ATTN:-1}
export MY_ENV_TRAIN_FUSED_LIGHTNING_INDEXER=${MY_ENV_TRAIN_FUSED_LIGHTNING_INDEXER:-0}
export MY_ENV_TRAIN_FUSED_COMPRESSOR=${MY_ENV_TRAIN_FUSED_COMPRESSOR:-0}
export MY_ENV_TRAIN_FUSED_MHC=${MY_ENV_TRAIN_FUSED_MHC:-0}
export MY_ENV_TRAIN_TRITON_INPLACE_ROPE=${MY_ENV_TRAIN_TRITON_INPLACE_ROPE:-0}
export PYTHONPATH="$COMPONENTS_ROOT/runtime_034:$COMPONENTS_ROOT/vllm:$COMPONENTS_ROOT/vllm-ascend:$COMPONENTS_ROOT/FSDPTurbo:$COMPONENTS_ROOT/verl:${PYTHONPATH:-}"
ulimit -n 1048576 2>/dev/null || ulimit -n 655350 2>/dev/null || true
CACHE_ROOT="${MY_ENV_CACHE_ROOT:-${TMPDIR:-/tmp}/deepseek_v5_$(id -u)}"
export HF_HOME=$CACHE_ROOT/huggingface
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export TORCH_EXTENSIONS_DIR=$CACHE_ROOT/torch_extensions
export XDG_CACHE_HOME=$CACHE_ROOT/xdg
export TRITON_CACHE_DIR=$CACHE_ROOT/triton
export TORCHINDUCTOR_CACHE_DIR=$CACHE_ROOT/torchinductor
export VLLM_CACHE_ROOT=$CACHE_ROOT/vllm
export TMPDIR="$CACHE_ROOT/tmp"
export RAY_TMPDIR="$CACHE_ROOT/ray"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TMPDIR" "$RAY_TMPDIR" \
         "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" \
         "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"
export RAY_PORT="${RAY_PORT:-6766}"
export RAY_memory_usage_threshold=0.99
export RAY_memory_monitor_refresh_ms=0
export HCCL_EXEC_TIMEOUT=1800
export HCCL_EVENT_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=1200
export ACL_DEVICE_SYNC_TIMEOUT=1800
export HCCL_ASYNC_ERROR_HANDLING=0
export P2P_HCCL_BUFFSIZE=30
export HCCL_BUFFSIZE=1024
unset HCCL_HOST_SOCKET_PORT_RANGE
unset HCCL_NPU_SOCKET_PORT_RANGE
export VLLM_VERSION=0.34.0
export TORCH_NPU_DEVICE_CAPABILITY=9.0
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export ASCEND_CONNECT_TIMEOUT=10000 ASCEND_TRANSFER_TIMEOUT=10000
export OMP_PROC_BIND=false OMP_NUM_THREADS=10
export TASK_QUEUE_ENABLE=1
export CURRENT_IP="$RAY_HEAD"
export SOCKET_IFNAME="$NIC" HCCL_SOCKET_IFNAME="$NIC" GLOO_SOCKET_IFNAME="$NIC"
export HCCL_IF_IP="$CURRENT_IP" TP_SOCKET_IFNAME="$NIC"
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export MY_ENV_DSV41_MODEL_INIT=${MY_ENV_DSV41_MODEL_INIT:-zero}
export MY_ENV_DSV41_ENGRAM_INIT=${MY_ENV_DSV41_ENGRAM_INIT:-zero}
export VLLM_ASCEND_ENGRAM_LOAD_THREADS=${VLLM_ASCEND_ENGRAM_LOAD_THREADS:-16}
export VERL_DSV41_ZERO_INIT=0

EXP_NAME=run_deepseek_v41_top32_grpo_fsdp_turbo_npu
MODEL_SCRIPT="$SCRIPT_DIR/$EXP_NAME.sh"
mkdir -p "$LOG_PATH"
JOB_LOG_DIR=$(mktemp -d "$LOG_PATH/$EXP_NAME-$(date +%Y%m%d-%H%M%S)-$SUB_EXP_NAME-XXXXXX")
export JOB_LOG_DIR
if [[ $MEGAMOE_AUDIT == 1 ]]; then export MEGAMOE_AUDIT_DIR="$JOB_LOG_DIR"; else unset MEGAMOE_AUDIT_DIR; fi
export VERL_DSV41_MEM_SNAPSHOT_DIR="$JOB_LOG_DIR"
export MY_ENV_DSV41_LOG_FILE="$JOB_LOG_DIR/driver.log"
export ASCEND_PROCESS_LOG_PATH="$JOB_LOG_DIR/plog/"
export MY_PROFILING_PATH="$JOB_LOG_DIR/profiling"
export ROLLOUT_PROFILE_PATH="$MY_PROFILING_PATH/vllm"
mkdir -p "$ASCEND_PROCESS_LOG_PATH" "$MY_PROFILING_PATH"
cp "$MODEL_SCRIPT" "$SCRIPT_DIR/ray_start.sh" "$JOB_LOG_DIR/"
printf '日志目录 %s\n' "$JOB_LOG_DIR"
cat > "$JOB_LOG_DIR/experiment_meta.txt" <<EOF
steps=$STEPS
optimizer=$OPTIMIZER
fp32=$DTYPE_OVERRIDES
pin_memory=$VERL_DSV41_OFFLOAD_PIN_MEMORY
singleton_prefetch=$FSDP_TURBO_SINGLETON_PREFETCH
staging=$FSDP_TURBO_GRAD_D2H_STAGING
slots=$FSDP_TURBO_GRAD_D2H_STAGING_SLOTS
slot_mb=$FSDP_TURBO_GRAD_D2H_STAGING_SLOT_MB
profile=$UPDATE_PROFILE
prefetch=$PREFETCH_FWD/$PREFETCH_BWD
ep=$EP_SIZE/$EFSDP_SIZE
enable_fused_mc2=$ENABLE_FUSED_MC2
dispatcher=$EP_DISPATCHER
tnd_alignment=$MY_ENV_DSV41_TND_ALIGNMENT
EOF

if [[ ${CHECK_ONLY:-0} == 1 ]]; then
    bash "$MODEL_SCRIPT" trainer.total_training_steps="$STEPS" --cfg job | tee "$JOB_LOG_DIR/config.yaml"
    exit 0
fi
command -v ray >/dev/null || die "请先安装 Ray"
ip -o -4 addr show dev "$NIC" | awk -v want="$CURRENT_IP" 'split($4, a, "/") && a[1] == want {found=1} END {exit !found}' ||
    die "RAY_HEAD 和 NIC 与当前容器的训练网卡不匹配"
if pgrep -x raylet >/dev/null || pgrep -x gcs_server >/dev/null; then
    die "当前容器已有 Ray 进程，请使用独立容器"
fi
unset RAY_ADDRESS
ray start --head --port="$RAY_PORT" --object-store-memory=50000000000 \
    --node-ip-address="$CURRENT_IP" --include-dashboard=false --resources="{\"NPU\": $NPUS_PER_NODE}"
trap 'ray stop >/dev/null 2>&1 || true' EXIT
export RAY_ADDRESS="$CURRENT_IP:$RAY_PORT"
python3 - <<'PY'
import os
import time
import ray

ray.init(address=os.environ["RAY_ADDRESS"])
try:
    for _ in range(60):
        if ray.cluster_resources().get("NPU", 0) >= int(os.environ["NPUS_PER_NODE"]):
            break
        time.sleep(2)
    else:
        raise SystemExit("Ray 未注册足够的 NPU 资源")
finally:
    ray.shutdown()
PY
bash "$MODEL_SCRIPT" trainer.total_training_steps="$STEPS" 2>&1 | tee "$JOB_LOG_DIR/$EXP_NAME.log"
touch "$JOB_LOG_DIR/done"
