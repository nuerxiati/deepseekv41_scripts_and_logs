set -o pipefail

# shell_v3m4: 四机拓扑（来自 shell_v2m4）+ components_v3 / r5 融合路径 / MoonEP / chunkmoe
# 数据面：rack13os6/7/8/4 = 172.27.13.105/106/107/108；单卡 HBM 144GB。主节点 .105。

# 改用容器默认 CANN（当前 deepseek_v41_1203 为 cann-9.2.2）。
# 共享盘 9.3.0 在 EP32 KV profile / Engram 末片上多次失败（DispatchV4 / Gloo timeout），先对齐 1212 四机跑通路径。
# source /mnt/share/n00999851/dsk_v41/cann/cann/set_env.sh
# if [ -f /mnt/share/n00999851/dsk_v41/cann/nnal/atb/set_env.sh ]; then
#     # shellcheck disable=SC1091
#     source /mnt/share/n00999851/dsk_v41/cann/nnal/atb/set_env.sh
# fi
echo "ASCEND_HOME_PATH=${ASCEND_HOME_PATH:-unset} (container default, no shared cann-9.3 source)"

REPO=/mnt/share/n00999851/dsk_v41/components_v3/verl
COMPONENTS_ROOT=/mnt/share/n00999851/dsk_v41/components_v3
# vendor 算子包在 components 下（rebase 分支里只有 .gitkeep）
_CUSTOM_OPP="/mnt/share/n00999851/dsk_v41/components/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
export ASCEND_CUSTOM_OPP_PATH="${_CUSTOM_OPP}${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="${_CUSTOM_OPP}/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# 四机全尺寸：沿用 v2m4 已验证的权重与 dapo 数据
export MODEL_PATH=${MODEL_PATH:-/mnt/share/c00954197/model/deepseek-V4.1-Flash-1017-bf16}
export TOKENIZER_PATH=${TOKENIZER_PATH:-$MODEL_PATH}
export TRAIN_FILE=${TRAIN_FILE:-/mnt/share/n00999851/dsk_v41/data/dapo_math_17k.parquet}
export TEST_FILE=${TEST_FILE:-/mnt/share/n00999851/dsk_v41/data/dapo_math_17k_val64.parquet}
STEPS=4
TAG=${MY_ENV_DSV41_EXP_TAG:-A5_32p_v3m4}
MEMLOG_S=${MY_ENV_DSV41_MEMLOG_S:-15}
PARALLEL=${MY_ENV_DSV41_PARALLEL:-1}
MIN_MEM_GB=${MY_ENV_DSV41_MIN_MEM_GB:-1000}

export NPUS_PER_NODE=8
export NNODES=4
export GEN_TP=1
export GEN_DP=32
export GEN_EP=32
export CP_SIZE=1
export FSDP_SIZE=32
export EP_SIZE=32

export SAMPLE_N=8
export TRAIN_BSZ=64

export MAX_PROMPT_LEN=2048
export MAX_RESPONSE_LEN=6144
export MAX_PIXELS=331776
export VERL_DSV41_MAX_IMAGE_PIXELS=${MAX_PIXELS}

export TRAINER_MODE=colocate_async
export BALANCE_BATCH=True
export USE_REMOVE_PADDING=True
export USE_DYNAMIC_BSZ=True
export ACTOR_PPO_MAX_TOKEN_LEN=8192
export OPTIMIZER=AdamWSwap
export OPTIMIZER_IMPL=fsdp_turbo.memory.swap_optimizer
if [ "${OPTIMIZER}" = "AdamW" ]; then export VERL_DSV41_LAZY_OPTIMIZER_LOAD=1; else export VERL_DSV41_LAZY_OPTIMIZER_LOAD=0; fi
export CHUNK_LOSS=0
export CHUNK_LOSS_SIZE=512
export RECOMPUTE_PLAN='["model.layers.{*}"]'
export VERL_DSV41_MEM_PHASE=1
export VERL_DSV41_MEM_SNAPSHOT_STEP=0
export CPU_AFFINITY_CONF=1,npu0:144-155,npu1:156-167,npu2:48-59,npu3:60-71,npu4:72-83,npu5:84-95,npu6:168-179,npu7:180-191

# =======================================================================================================
export MY_ENV_DSV41_CP_PAD_MULTIPLE=8
export MY_ENV_DSV41_CP_KEEP_TRAIN_MODE=1
export MY_ENV_DSV41_CP_GATHER_OUTPUT=1
export MY_ENV_DSV41_TND_ALIGNMENT=${MY_ENV_DSV41_TND_ALIGNMENT:-8}
export MY_ENV_UPDATE_PROFILE=${MY_ENV_UPDATE_PROFILE:-1}

# =============================================== 融合算子（v3 / r5） ===============================================
# r5 单机：MY_ENV_FUSED_SINKHORN=1，CANN 9.2.2 无 premix 时走 Triton，不把 hydra 钉成 ascendc。
# MHC post 同样先不钉 ascendc，避免 9.2.2 上 fallback 被禁。其余融合算子基线先关。
export MY_ENV_FUSED_SINKHORN=${MY_ENV_FUSED_SINKHORN:-1}
export MY_ENV_FUSED_MHC_POST=${MY_ENV_FUSED_MHC_POST:-1}
export MY_ENV_TRAIN_FUSED_CLIPPED_SWIGLU=${MY_ENV_TRAIN_FUSED_CLIPPED_SWIGLU:-0}
export MY_ENV_TRAIN_FUSED_RMS_NORM=${MY_ENV_TRAIN_FUSED_RMS_NORM:-0}
export MY_ENV_TRAIN_SPARSE_FLASH_ATTN=${MY_ENV_TRAIN_SPARSE_FLASH_ATTN:-0}
export MY_ENV_TRAIN_FUSED_LIGHTNING_INDEXER=${MY_ENV_TRAIN_FUSED_LIGHTNING_INDEXER:-0}
export MY_ENV_TRAIN_FUSED_COMPRESSOR=${MY_ENV_TRAIN_FUSED_COMPRESSOR:-0}
# =======================================================================================================

export USE_KL=${USE_KL:-0}
export MY_ENV_DSV41_ENGRAM_SHARE_MODEL=1
export MY_ENV_DSV41_ENGRAM_SPREAD=1
export MY_ENV_DSV41_NUMA_INTERLEAVE=0
export VLLM_ENGRAM_DP_SHARED_MEMORY=1
export MY_ENV_VLLM_SLEEP_PIN_MEMORY=0
export VLLM_ASCEND_PIN_MEMORY=0

# 四机 colocate：sleep level 2 释放 vLLM 权重池，避免和 update_actor 叠显存（1216 经验）
export FREE_CACHE_ENGINE=True
export MY_ENV_DSV41_SLEEP_LEVEL=2
export ENABLE_SLEEP_MODE=True
# 0.55 在 96G 上 KV 报 No available memory for cache blocks；0.70 才能过 init。
# wake 余量靠 offload_policy（非压低 util）。
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.70}
export MAX_NUM_SEQS=128
export MY_ENV_DSV41_FEATURES=thpoff
export MY_ENV_DSV41_DISABLE_THP=1
export MY_ENV_DSV41_ENGRAM_FETCH_PROBE=1
export MY_ENV_DSV41_ENGRAM_FETCH_PROBE_CALLS=64
export MY_ENV_DSV41_ENGRAM_PIN_MEMORY=0
export MY_ENV_DSV41_AB_RECOMPUTE_FULL=1
export VERL_DSV41_OFFLOAD_PIN_MEMORY=0
export VERL_DSV41_DIRECT_SHARD_LOAD=1
export VERL_DSV41_LOCAL_EXPERT_EXPORT=${VERL_DSV41_LOCAL_EXPERT_EXPORT:-1}
# 96G：defer 会在 on_step_end→update_weights→wake 时仍占 NPU 分片，与 vLLM wake 叠加 OOM。
# 关掉 retain，让 update_actor 后参数回 CPU，再 wake rollout。
export VERL_DSV41_RETAIN_UPDATED_PARAMS=${VERL_DSV41_RETAIN_UPDATED_PARAMS:-}
export VERL_DSV41_ALIGN_NOBI=${VERL_DSV41_ALIGN_NOBI:-1}
export VERL_DSV41_VISION=0
export VERL_DSV41_EMPTY_CACHE_AFTER_BUILD=1
export VERL_DSV41_EMPTY_CACHE_BEFORE_OPT=1
export VERL_DSV41_OPT_STATE_DEBUG_DIR=/mnt/share/n00999851/dsk_v41/logs/opt_state_debug
mkdir -p "$VERL_DSV41_OPT_STATE_DEBUG_DIR"

export MY_ENV_TRAIN_FUSED_VISION_ATTN=0
export MY_ENV_TRAIN_TRITON_INPLACE_ROPE=${MY_ENV_TRAIN_TRITON_INPLACE_ROPE:-0}

if [ -x /usr/local/python3.12.16/bin/python3 ]; then
    export PATH=/usr/local/python3.12.16/bin:$PATH
fi
export PYTHONPATH="$COMPONENTS_ROOT/vllm:$COMPONENTS_ROOT/vllm-ascend:$COMPONENTS_ROOT/FSDPTurbo:$COMPONENTS_ROOT/verl:${PYTHONPATH:-}"
ulimit -n 1048576 2>/dev/null || ulimit -n 655350 2>/dev/null || true

# ---------------- caches ----------------
CACHE_ROOT=${MY_ENV_CACHE_ROOT:-/tmp/n00999851/dsk_v41_cache_v3m4}
export HF_HOME=$CACHE_ROOT/huggingface
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_HUB_CACHE=$HF_HOME/hub
export TRANSFORMERS_CACHE=$HF_HOME/transformers
export TORCH_EXTENSIONS_DIR=$CACHE_ROOT/torch_extensions
export XDG_CACHE_HOME=$CACHE_ROOT/xdg
export TRITON_CACHE_DIR=$CACHE_ROOT/triton
export TORCHINDUCTOR_CACHE_DIR=$CACHE_ROOT/torchinductor
export VLLM_CACHE_ROOT=$CACHE_ROOT/vllm
export TMPDIR=/tmp/n00999851/tmp
export RAY_TMPDIR=/dev/shm/n00999851/ray_tmp
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$TMPDIR" "$RAY_TMPDIR" \
         "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR" \
         "$TORCHINDUCTOR_CACHE_DIR" "$VLLM_CACHE_ROOT"

# ---------------- network / Ray / Ascend ----------------
export RAY_PORT=${RAY_PORT:-6394}
export RAY_AUTH_MODE=disabled
export RAY_memory_usage_threshold=0.99
export RAY_memory_monitor_refresh_ms=0

export HCCL_EXEC_TIMEOUT=1800
export HCCL_EVENT_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=1200
export ACL_DEVICE_SYNC_TIMEOUT=1800
export HCCL_ASYNC_ERROR_HANDLING=0
export P2P_HCCL_BUFFSIZE=30
# EP32 MC2：256 干净卡上 tiling 报 561002（buff 太小）；1024 在残留 ~55GB HBM 时 CreateChannels ret[9]。
# 空卡起步用 1024（与 1212 四机成功配置一致）+ AIV。
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-1024}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
# 与 1212 四机成功跑法对齐：固定端口段，避免 auto 在多机 EP 下踩坑
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60150}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61150}

export VLLM_VERSION=0.30.0
export TORCH_NPU_DEVICE_CAPABILITY=9.0
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_DP_STORE_TIMEOUT_S=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export ASCEND_CONNECT_TIMEOUT=10000 ASCEND_TRANSFER_TIMEOUT=10000
export OMP_PROC_BIND=false OMP_NUM_THREADS=10
export TASK_QUEUE_ENABLE=1

# profiling defaults（任务 3 再开）
export PROFILE_STEP=2
export ROLLOUT_PROFILE=false
export UPDATE_PROFILE=false
export WITH_MODULES=false
export WITH_STACK=false
export WITH_MEMORY=false
export WITH_SHAPE=false
export PROFILE_RANKS=0

# ---------------- 实验开关默认值（任务脚本段会覆盖） ----------------
export OFFLOAD_POLICY=False
export PARAM_OFFLOAD=True
export OPTIMIZER_OFFLOAD=False
export PREFETCH_FWD=2
export PREFETCH_BWD=2
export RECOMPUTE_ENABLE=true
export EP_DISPATCHER=all2all
export DTYPE_OVERRIDES=0
unset MOE_CHUNK_SIZE MOE_NUM_CHUNKS CHUNK_MOE_RECOMPUTE
unset MY_ENV_DSV41_SWAP_BLOCK_INPUT

# 获取节点数据面 IP。四机：172.27.13.105/106/107/108，主节点 .105。
NIC="${NIC:-data0.172}"
export CURRENT_IP="$(hostname -I | tr ' ' '\n' | grep -m1 '^172\.27\.13\.' || true)"
if [ -z "$CURRENT_IP" ]; then
  echo "ERROR: cannot determine data-network IP on NIC=$NIC (expect 172.27.13.x)" >&2
  exit 2
fi

# ========== 当前实验配置：改这里，不要从外面传参 ==========
# 本轮固定 OFFLOAD_POLICY=True + fp32。任务3：最佳配置 tok32768 采 update_actor profiling。
MASTER_ADDR=172.27.13.105
STEPS=4
SUB_EXP_NAME="t3_bsz64_fsdpoff_fp32_tok32768_prof_steps4"
export OFFLOAD_POLICY=True
export PARAM_OFFLOAD=False
export OPTIMIZER_OFFLOAD=False
export ROLLOUT_GPU_MEM_UTIL=0.70
export VERL_DSV41_RETAIN_UPDATED_PARAMS=
export PREFETCH_FWD=2
export PREFETCH_BWD=2
export RECOMPUTE_ENABLE=true
export MY_ENV_DSV41_AB_RECOMPUTE_FULL=1
export RECOMPUTE_PLAN='["model.layers.{*}"]'
export EP_DISPATCHER=all2all
unset MOE_CHUNK_SIZE MOE_NUM_CHUNKS CHUNK_MOE_RECOMPUTE
unset MY_ENV_DSV41_SWAP_BLOCK_INPUT
export DTYPE_OVERRIDES=0
export ACTOR_PPO_MAX_TOKEN_LEN=32768
export UPDATE_PROFILE=true
export PROFILE_STEP=3
export VERL_DSV41_MEM_SNAPSHOT_STEP=0
export MY_ENV_DSV41_SWAP_HOST_PINNED=0
# ========================================================

if [ "${MY_ENV_DSV41_AB_RECOMPUTE_FULL:-1}" = "0" ]; then
  export RECOMPUTE_ENABLE=false
fi
export NIC
export SOCKET_IFNAME="$NIC"
export HCCL_SOCKET_IFNAME=$SOCKET_IFNAME
export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME
export HCCL_IF_IP=$CURRENT_IP
export TP_SOCKET_IFNAME=$SOCKET_IFNAME

echo "$MASTER_ADDR"
echo "$CURRENT_IP"
echo "SUB_EXP_NAME=$SUB_EXP_NAME OFFLOAD_POLICY=$OFFLOAD_POLICY PARAM_OFFLOAD=$PARAM_OFFLOAD OPTIMIZER_OFFLOAD=$OPTIMIZER_OFFLOAD DTYPE_OVERRIDES=$DTYPE_OVERRIDES EP_DISPATCHER=$EP_DISPATCHER TOKEN_LEN=$ACTOR_PPO_MAX_TOKEN_LEN SWAP_BLOCK=${MY_ENV_DSV41_SWAP_BLOCK_INPUT:-0} MEM_SNAP=$VERL_DSV41_MEM_SNAPSHOT_STEP"

# MoonEP 昇腾后端依赖 npu_patch。必须放在实验配置之后，否则 EP_DISPATCHER 还是默认 all2all。
if [ "${EP_DISPATCHER:-all2all}" = "moonep" ]; then
    MOONEP_ROOT=${MOONEP_ROOT:-/mnt/share/a5comm/env128/moonep}
    export PYTHONPATH="${MOONEP_ROOT}:${MOONEP_ROOT}/npu_patch:${PYTHONPATH}"
    export LD_LIBRARY_PATH="${MOONEP_ROOT}/npu_patch/lib:${LD_LIBRARY_PATH:-}"
    if [ -f "${MOONEP_ROOT}/npu_patch/3rdparty/shmem/install/set_env.sh" ]; then
        # shellcheck disable=SC1091
        source "${MOONEP_ROOT}/npu_patch/3rdparty/shmem/install/set_env.sh"
    else
        export SHMEM_HOME_PATH=${SHMEM_HOME_PATH:-${MOONEP_ROOT}/npu_patch/3rdparty/shmem/install}
    fi
    echo "MoonEP npu_patch enabled: MOONEP_ROOT=${MOONEP_ROOT}"
fi

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export VERL_PLATFORM=huawei

EXP_NAME="run_deepseek_v41_top32_grpo_fsdp_turbo_npu"
DEFAULT_SH=${EXP_NAME}.sh
EXTRA_ARGS_STR=${EXTRA_ARGS:-}
EXTRA_ARGS=()
if [ -n "$EXTRA_ARGS_STR" ]; then read -r -a EXTRA_ARGS <<< "$EXTRA_ARGS_STR"; fi

LOG_PATH="/mnt/share/n00999851/dsk_v41/logs"
mkdir -p ${LOG_PATH}/tmp
TS_FILE=${LOG_PATH}/tmp/unified_timestamp_${EXP_NAME}_v3m4_${MASTER_ADDR//./_}.txt
# 避免 worker 读到上一轮残留 TS：master 先 rm 再写 READY；launch_4n 先起 master、见到 READY 再起 worker。
READY_FILE=${TS_FILE}.ready
if [ "$MASTER_ADDR" = "$CURRENT_IP" ]; then
  rm -f "$TS_FILE" "$READY_FILE"
  UNIFIED_TIMESTAMP=$(date +"%m-%d-%H-%M-%S")
  echo "$UNIFIED_TIMESTAMP" > "$TS_FILE"
  # 先 sync TS，再放 READY，避免 worker 读到空 TS
  sync "$TS_FILE" 2>/dev/null || true
  echo "ready" > "$READY_FILE"
else
  echo "waiting for master READY at $READY_FILE ..."
  while [ ! -f "$READY_FILE" ] || [ ! -f "$TS_FILE" ]; do
    sleep 1
  done
  UNIFIED_TIMESTAMP=$(cat "$TS_FILE")
  echo "got UNIFIED_TIMESTAMP=$UNIFIED_TIMESTAMP"
fi
export JOB_LOG_DIR=${LOG_PATH}/${EXP_NAME}-${UNIFIED_TIMESTAMP}-${SUB_EXP_NAME}
export VERL_DSV41_MEM_SNAPSHOT_DIR=${JOB_LOG_DIR}
LOG_FILE=${JOB_LOG_DIR}/${EXP_NAME}.log
export MY_ENV_DSV41_LOG_FILE=${JOB_LOG_DIR}/1112_driver.log
NODE_LIST_FILE=${JOB_LOG_DIR}/node_list.txt
export ASCEND_PROCESS_LOG_PATH=${JOB_LOG_DIR}/plog/
export MY_PROFILING_PATH=${JOB_LOG_DIR}/profiling
export ROLLOUT_PROFILE_PATH=${MY_PROFILING_PATH}/vllm
mkdir -p ${JOB_LOG_DIR}
mkdir -p ${ASCEND_PROCESS_LOG_PATH}
mkdir -p ${MY_PROFILING_PATH}

export MY_ENV_DSV41_MODEL_INIT=${MY_ENV_DSV41_MODEL_INIT:-zero}
export MY_ENV_DSV41_ENGRAM_INIT=${MY_ENV_DSV41_ENGRAM_INIT:-zero}
export VERL_DSV41_ZERO_INIT=${VERL_DSV41_ZERO_INIT:-0}

cat > "${JOB_LOG_DIR}/experiment_meta.txt" <<EOF
sub_exp=${SUB_EXP_NAME}
shell=shell_v3m4
components=components_v3
steps=${STEPS}
master_addr=${MASTER_ADDR}
current_ip=${CURRENT_IP}
trainer_mode=${TRAINER_MODE}
train_bsz=${TRAIN_BSZ}
actor_ppo_max_token_len=${ACTOR_PPO_MAX_TOKEN_LEN}
offload_policy=${OFFLOAD_POLICY}
param_offload=${PARAM_OFFLOAD}
optimizer_offload=${OPTIMIZER_OFFLOAD}
prefetch=${PREFETCH_FWD}/${PREFETCH_BWD}
recompute_enable=${RECOMPUTE_ENABLE}
recompute_plan=${RECOMPUTE_PLAN}
ep_dispatcher=${EP_DISPATCHER}
moe_num_chunks=${MOE_NUM_CHUNKS:-}
moe_chunk_size=${MOE_CHUNK_SIZE:-}
swap_block_input=${MY_ENV_DSV41_SWAP_BLOCK_INPUT:-0}
dtype_overrides=${DTYPE_OVERRIDES}
rollout_gpu_mem_util=${ROLLOUT_GPU_MEM_UTIL}
free_cache_engine=${FREE_CACHE_ENGINE}
sleep_level=${MY_ENV_DSV41_SLEEP_LEVEL:-unset}
retain_updated_params=${VERL_DSV41_RETAIN_UPDATED_PARAMS}
update_profile=${UPDATE_PROFILE}
profile_step=${PROFILE_STEP}
memory_snapshot_step=${VERL_DSV41_MEM_SNAPSHOT_STEP}
optimizer=${OPTIMIZER}
EOF

ray stop --force >/dev/null 2>&1 || true
sleep 2

if [ "$MASTER_ADDR" = "$CURRENT_IP" ]; then
  echo "${CURRENT_IP} *" >> ${NODE_LIST_FILE}
  cp $(dirname $0)/${DEFAULT_SH} ${JOB_LOG_DIR}/.
  cp $(realpath "$0") ${JOB_LOG_DIR}/.
  ray start --head --port 6766 --object-store-memory=50000000000 --dashboard-host=$MASTER_ADDR --node-ip-address=$CURRENT_IP --dashboard-port=8260 --resources='{"NPU": '$NPUS_PER_NODE'}'
  stable=0
  while true; do
      ray_status_output=$(ray status)
      npu_count=$(echo "$ray_status_output" | grep -oP '(?<=/)\d+\.\d+(?=\s*NPU)' | head -n 1)
      npu_count_int=$(echo "$npu_count" | awk '{print int($1+0)}')
      device_count=$((npu_count_int / $NPUS_PER_NODE))
      if [ "$device_count" -eq "$NNODES" ]; then
          stable=$((stable + 1))
          echo "Ray sees $device_count devices (from $npu_count NPU), stable ${stable}/3."
          if [ "$stable" -ge 5 ]; then
              echo "Ray cluster is ready with $device_count devices, starting Python script."
              ray status
              # 预检：verl 用 available_resources_per_node 看 NPU；短暂抖动会报 available=0。
              python3 - <<'PY'
import time, sys
import ray
ray.init(address="auto")
ok = False
for i in range(30):
    import ray._private.state as st
    per = st.available_resources_per_node()
    total = sum(info.get("NPU", 0) for info in per.values())
    cluster = ray.cluster_resources().get("NPU", 0)
    print(f"[npu-precheck] try={i} available_NPU={total} cluster_NPU={cluster} nodes={len(per)}", flush=True)
    if total >= 32 and cluster >= 32:
        ok = True
        break
    time.sleep(2)
ray.shutdown()
sys.exit(0 if ok else 2)
PY
              pre_ec=$?
              if [ "$pre_ec" -ne 0 ]; then
                  echo "NPU precheck failed (need 32 available); not starting training." >&2
                  touch ${JOB_LOG_DIR}/done
                  exit 2
              fi
              bash $(dirname $0)/${DEFAULT_SH} trainer.total_training_steps=$STEPS "${EXTRA_ARGS[@]}" 2>&1 | tee $LOG_FILE
              train_ec=${PIPESTATUS[0]}
              touch ${JOB_LOG_DIR}/done
              exit "$train_ec"
          fi
      else
          stable=0
          echo "Waiting for Ray to allocate $NNODES devices. Current device count: $device_count"
      fi
      sleep 5
  done
else
  echo "${CURRENT_IP}" >> ${NODE_LIST_FILE}
  while true; do
      sleep 5
      ray start --address="$MASTER_ADDR:6766" --object-store-memory=50000000000 --resources='{"NPU": '$NPUS_PER_NODE'}' --node-ip-address=$CURRENT_IP
      ray status
      if [ $? -eq 0 ]; then
          echo "Successfully connected to the Ray cluster!"
          break
      else
          echo "Failed to connect to the Ray cluster. Retrying in 5 seconds..."
          sleep 5
      fi
  done
fi
if [ "$MASTER_ADDR" != "$CURRENT_IP" ]; then
  echo "waiting for job completion marker..."
  while [ ! -f ${JOB_LOG_DIR}/done ]; do sleep 10; done
  echo "job done, stopping local ray"
  ray stop --force >/dev/null 2>&1 || true
fi
