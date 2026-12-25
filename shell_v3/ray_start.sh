set -o pipefail

# source /usr/local/Ascend/cann-9.2.0/set_env.sh
# source /usr/local/Ascend/ascend-toolkit/set_env.sh
# source /usr/local/Ascend/nnal/atb/set_env.sh
# if [ -n "${CANN_ENV:-}" ]; then
#     # Optional newer CANN (for example the shared 9.3.0 install used by TND).
#     source "$CANN_ENV"
# fi

REPO=/mnt/share/n00999851/dsk_v41/components_v3/verl
COMPONENTS_ROOT=/mnt/share/n00999851/dsk_v41/components_v3
# CANN 9.2.2 的 libopapi 没有 HcPre / MoeGatingTopKHash。编译好的 vendor 包不在
# rebase 分支里（那边只有 .gitkeep），沿用 components 下已有的 custom_transformer。
_CUSTOM_OPP="/mnt/share/n00999851/dsk_v41/components/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer"
export ASCEND_CUSTOM_OPP_PATH="${_CUSTOM_OPP}${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="${_CUSTOM_OPP}/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MODEL_PATH=${MODEL_PATH:-/mnt/share/g00815994/dsv41/DeepSeek-V4.1-Flash-top32-bf16}
export TOKENIZER_PATH=${TOKENIZER_PATH:-$MODEL_PATH}
export TRAIN_FILE=${TRAIN_FILE:-/mnt/share/g00815994/dsv41/rl_data/countbenchqa_lite_train.parquet}
export TEST_FILE=${TEST_FILE:-/mnt/share/g00815994/dsv41/rl_data/countbenchqa_lite_val.parquet}
STEPS=${STEPS:-3}
TAG=${MY_ENV_DSV41_EXP_TAG:-A5_8p_longrun}
MEMLOG_S=${MY_ENV_DSV41_MEMLOG_S:-15}
PARALLEL=${MY_ENV_DSV41_PARALLEL:-1}
MIN_MEM_GB=${MY_ENV_DSV41_MIN_MEM_GB:-1000}

export NPUS_PER_NODE=8
export NNODES=1
export GEN_TP=1
export GEN_DP=8
export GEN_EP=8
export CP_SIZE=1
export FSDP_SIZE=8
export EP_SIZE=8

export SAMPLE_N=8
export TRAIN_BSZ=8

export MAX_PROMPT_LEN=1024
export MAX_RESPONSE_LEN=512
export MAX_PIXELS=331776
export VERL_DSV41_MAX_IMAGE_PIXELS=${MAX_PIXELS}

export TRAINER_MODE=colocate_async
export BALANCE_BATCH=True
export USE_REMOVE_PADDING=True
export USE_DYNAMIC_BSZ=True
export ACTOR_PPO_MAX_TOKEN_LEN=3072
export OPTIMIZER=AdamWSwap
export OPTIMIZER_IMPL=fsdp_turbo.memory.swap_optimizer
# Keep large AdamW moments on host until immediately before optimizer.step().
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
# [1203]
export MY_ENV_DSV41_TND_ALIGNMENT=${MY_ENV_DSV41_TND_ALIGNMENT:-8}
export MY_ENV_UPDATE_PROFILE=${MY_ENV_UPDATE_PROFILE:-1} # 打印 [MYPROF] 分段耗时

# =============================================== 融合算子 ===============================================
export MY_ENV_FUSED_SINKHORN=${MY_ENV_FUSED_SINKHORN:-1} # 【融合算子】【update_actor】Sinkhorn 系数计算
export MY_ENV_FUSED_MHC_POST=${MY_ENV_FUSED_MHC_POST:-1} # 【融合算子】【update_actor】MHC 的 post（残差回混：mhc_post/mhc_post_backward
# =======================================================================================================

export USE_KL=${USE_KL:-0}
export MY_ENV_DSV41_ENGRAM_SHARE_MODEL=1
export MY_ENV_DSV41_ENGRAM_SPREAD=1
export MY_ENV_DSV41_NUMA_INTERLEAVE=0
export VLLM_ENGRAM_DP_SHARED_MEMORY=1
export MY_ENV_VLLM_SLEEP_PIN_MEMORY=0

# ---------------- model / run policy (same as A3 longrun) ----------------
export USE_KL=${USE_KL:-0}
export MY_ENV_DSV41_ENGRAM_SHARE_MODEL=1
export MY_ENV_DSV41_ENGRAM_SPREAD=1
export MY_ENV_DSV41_NUMA_INTERLEAVE=0
export VLLM_ENGRAM_DP_SHARED_MEMORY=1
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-7200}
export MY_ENV_VLLM_SLEEP_PIN_MEMORY=${MY_ENV_VLLM_SLEEP_PIN_MEMORY:-0}
# Sleep mode offloads the vLLM weight pool to pinned host memory; on this
# A5 host that allocation fails (aclrtMallocHostWithCfg 207001) after
# Engram and FSDP offload have consumed most RAM. Keep the engine resident
# and reserve HBM headroom for actor backward instead.
export FREE_CACHE_ENGINE=False
# 0.6 left only ~20 MiB free during step-10 actor backward. 0.5 frees
# ~9 GiB per card while retaining enough KV cache for the 1664-token workload.
export ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.36}
export MY_ENV_DSV41_FEATURES=thpoff
export MY_ENV_DSV41_DISABLE_THP=1
export MY_ENV_DSV41_ENGRAM_FETCH_PROBE=1
export MY_ENV_DSV41_ENGRAM_FETCH_PROBE_CALLS=64
export MY_ENV_DSV41_AB_RECOMPUTE_FULL=1
export VERL_DSV41_OFFLOAD_PIN_MEMORY=0
# export VERL_DSV41_SWAP_DEBUG=${VERL_DSV41_SWAP_DEBUG:-1}
# export VERL_DSV41_MEM_PHASE=${VERL_DSV41_MEM_PHASE:-1}
export VERL_DSV41_DIRECT_SHARD_LOAD=1
# Colocated DP8/EP8 pairs trainer rank i with engine rank i. Both FSDP and
# vLLM's default "linear" EP placement shard experts as contiguous rank slices,
# so export only the local 1/8 instead of all-gathering/broadcasting all experts
# to every rank. This is the dominant update_weights cost (measured ~375 s/step
# with the full export). Validate step-1/2 pearson and probs_diff after changes.
export VERL_DSV41_LOCAL_EXPERT_EXPORT=${VERL_DSV41_LOCAL_EXPERT_EXPORT:-1}
# cpu_offload + AdamWSwap otherwise D2Hs each updated shard and update_weights
# H2Ds it again. defer keeps the device shard for that sync, then writes it
# back on a side thread during the next generate. copy writes back immediately
# and still skips the second H2D. 0 restores the old round trip. The step
# falls back to the round trip when the shards do not fit beside the rollout.
export VERL_DSV41_RETAIN_UPDATED_PARAMS=${VERL_DSV41_RETAIN_UPDATED_PARAMS:-defer}
# A5: the batch-invariant Triton matmul path overflows the Ascend UB during
# long-sequence rollout autotune (first seen at step 2 of the 200-step run).
# The validated A5 DP8 reference exposes this switch for the same reason.
export VERL_DSV41_ALIGN_NOBI=${VERL_DSV41_ALIGN_NOBI:-1}
export VERL_DSV41_VISION=0
export VERL_DSV41_EMPTY_CACHE_AFTER_BUILD=1
export VERL_DSV41_EMPTY_CACHE_BEFORE_OPT=1
export VERL_DSV41_OPT_STATE_DEBUG_DIR=/mnt/share/n00999851/dsk_v41/logs/opt_state_debug
mkdir -p "$VERL_DSV41_OPT_STATE_DEBUG_DIR"

# A5 safe defaults: keep production eager behavior first; fused A5 ops can be enabled
# with the MY_ENV_TRAIN_* switches after the first successful iteration.
export MY_ENV_TRAIN_FUSED_VISION_ATTN=1
export MY_ENV_TRAIN_SPARSE_FLASH_ATTN=${MY_ENV_TRAIN_SPARSE_FLASH_ATTN:-1}
export MY_ENV_TRAIN_FUSED_LIGHTNING_INDEXER=${MY_ENV_TRAIN_FUSED_LIGHTNING_INDEXER:-0}
export MY_ENV_TRAIN_FUSED_COMPRESSOR=${MY_ENV_TRAIN_FUSED_COMPRESSOR:-0}
export MY_ENV_TRAIN_FUSED_MHC=${MY_ENV_TRAIN_FUSED_MHC:-0}
export MY_ENV_TRAIN_TRITON_INPLACE_ROPE=${MY_ENV_TRAIN_TRITON_INPLACE_ROPE:-0}

if [ -x /usr/local/python3.12.16/bin/python3 ]; then
    export PATH=/usr/local/python3.12.16/bin:$PATH
fi
export PYTHONPATH="$COMPONENTS_ROOT/vllm:$COMPONENTS_ROOT/vllm-ascend:$COMPONENTS_ROOT/FSDPTurbo:$COMPONENTS_ROOT/verl:${PYTHONPATH:-}"
ulimit -n 1048576 2>/dev/null || ulimit -n 655350 2>/dev/null || true

# ---------------- caches: container-local, exec-capable ----------------
CACHE_ROOT=${MY_ENV_CACHE_ROOT:-/tmp/n00999851/dsk_v41_cache_v2}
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

# ---------------- network / Ray / Ascend env ----------------
export RAY_PORT=${RAY_PORT:-6394}
export RAY_AUTH_MODE=disabled
export RAY_memory_usage_threshold=0.99
export RAY_memory_monitor_refresh_ms=0

# HCCL 相关配置
export HCCL_EXEC_TIMEOUT=1800
export HCCL_EVENT_TIMEOUT=7200
export HCCL_CONNECT_TIMEOUT=1200
export ACL_DEVICE_SYNC_TIMEOUT=1800
export HCCL_ASYNC_ERROR_HANDLING=0
export P2P_HCCL_BUFFSIZE=30
export HCCL_BUFFSIZE=1024
unset HCCL_HOST_SOCKET_PORT_RANGE
unset HCCL_NPU_SOCKET_PORT_RANGE

export VLLM_VERSION=0.30.0
# torch_npu returns None for device capability by default; TorchDynamo compares it
# against (9, 0) on a cold compile cache. Advertise the A5 compatibility value.
export TORCH_NPU_DEVICE_CAPABILITY=9.0
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_ENGINE_READY_TIMEOUT_S=3600
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export ASCEND_CONNECT_TIMEOUT=10000 ASCEND_TRANSFER_TIMEOUT=10000
export OMP_PROC_BIND=false OMP_NUM_THREADS=10

export TASK_QUEUE_ENABLE=1

# profiling
export PROFILE_STEP=6 # 采集指定步数
export ROLLOUT_PROFILE=false
export UPDATE_PROFILE=false
export WITH_MODULES=false # 采集python调用栈
export WITH_STACK=true # 采集算子调用栈
export WITH_MEMORY=false # 采集内存
export WITH_SHAPE=true # 采集张量形状
export PROFILE_RANKS=0 # 采集rank0

# export CPU_AFFINITY_CONF=1,npu0:144-155,npu1:156-167,npu2:48-59,npu3:60-71,npu4:72-83,npu5:84-95,npu6:168-179,npu7:180-191 # 116 124
# export CPU_AFFINITY_CONF=1,npu0:96-107,npu1:108-119,npu2:0-11,npu3:12-23,npu4:24-35,npu5:36-47,npu6:120-131,npu7:132-143  #156 118 120 
# export CPU_AFFINITY_CONF=1,npu0:144-155,npu1:156-167,npu2:0-11,npu3:12-23,npu4:24-35,npu5:36-47,npu6:168-179,npu7:180-191 # 188

#===========================================================================================================================================
#===========================================================================================================================================


# 获取节点IP
# MASTER_ADDR="${MASTER_ADDR:-172.27.11.101}"
# NIC="${NIC:-data0.172}"
# export CURRENT_IP="$(hostname -I | tr ' ' '\n' | grep -m1 '^172\.27\.' || true)"
# if [ -z "$CURRENT_IP" ]; then
#   echo "ERROR: cannot determine data-network IP on NIC=$NIC" >&2
#   exit 2
# fi
MASTER_ADDR="${RAY_HEAD}"
NIC="${NIC:-enp39s0f0}"
# 资源池机器的 node_ip 是 197.73.x；原 12-12 脚本只匹配 197.53.x，在池内机器上必须同时识别。
export CURRENT_IP="$(hostname -I | tr ' ' '\n' | grep -m1 -E '^197\.(53|73)\.' || true)"
if [ -z "$CURRENT_IP" ]; then
  echo "ERROR: cannot determine data-network IP on NIC=$NIC" >&2
  exit 2
fi
if [ -z "$MASTER_ADDR" ]; then
  # Single-node docker exec does not inherit the host RAY_HEAD.
  MASTER_ADDR="$CURRENT_IP"
fi
export NIC
export SOCKET_IFNAME="$NIC"
export HCCL_SOCKET_IFNAME=$SOCKET_IFNAME
export GLOO_SOCKET_IFNAME=$SOCKET_IFNAME
export HCCL_IF_IP=$CURRENT_IP
export TP_SOCKET_IFNAME=$SOCKET_IFNAME

echo $MASTER_ADDR
echo $CURRENT_IP

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1

EXP_NAME="run_deepseek_v41_top32_grpo_fsdp_turbo_npu"
SUB_EXP_NAME="${SUB_EXP_NAME:-v3_triton_premix_r5}"
DEFAULT_SH=${EXP_NAME}.sh
EXTRA_ARGS_STR=${EXTRA_ARGS:-}
EXTRA_ARGS=()
if [ -n "$EXTRA_ARGS_STR" ]; then read -r -a EXTRA_ARGS <<< "$EXTRA_ARGS_STR"; fi

LOG_PATH="/mnt/share/n00999851/dsk_v41/logs"
mkdir -p ${LOG_PATH}/tmp
if [ "$MASTER_ADDR" = "$CURRENT_IP" ]; then
  # 主节点生成统一的时间戳
  rm -f ${LOG_PATH}/tmp/unified_timestamp_${EXP_NAME}.txt
  UNIFIED_TIMESTAMP=$(date +"%m-%d-%H-%M-%S")
  echo $UNIFIED_TIMESTAMP > ${LOG_PATH}/tmp/unified_timestamp_${EXP_NAME}.txt
else
  # 从节点等待并读取主节点生成的时间戳
  sleep 2
  while [ ! -f ${LOG_PATH}/tmp/unified_timestamp_${EXP_NAME}.txt ]; do
    sleep 1
  done
  UNIFIED_TIMESTAMP=$(cat ${LOG_PATH}/tmp/unified_timestamp_${EXP_NAME}.txt)
fi
# 所有节点使用相同的时间戳创建目录
export JOB_LOG_DIR=${LOG_PATH}/${EXP_NAME}-${UNIFIED_TIMESTAMP}-${SUB_EXP_NAME}
export VERL_DSV41_MEM_SNAPSHOT_DIR=${JOB_LOG_DIR}
LOG_FILE=${JOB_LOG_DIR}/${EXP_NAME}.log
export MY_ENV_DSV41_LOG_FILE=${JOB_LOG_DIR}/1112_driver.log
NODE_LIST_FILE=${JOB_LOG_DIR}/node_list.txt
export ASCEND_PROCESS_LOG_PATH=${JOB_LOG_DIR}/plog/
export MY_PROFILING_PATH=${JOB_LOG_DIR}/profiling
export ROLLOUT_PROFILE_PATH=${MY_PROFILING_PATH}/vllm
# 确保目录存在（所有节点都尝试创建，但只有主节点会成功创建父目录）
mkdir -p ${JOB_LOG_DIR}
mkdir -p ${ASCEND_PROCESS_LOG_PATH}
mkdir -p ${MY_PROFILING_PATH}

# 启动加速（已验证档，行为等价）：actor 参数的 RNG 填充随后被 checkpoint 直读整段覆盖，
# engram 主机表仅尾部 padding 行保留初始值；降级为 memset 0 可省 ~150s(model_init)+~100s(engram)。
export MY_ENV_DSV41_MODEL_INIT=${MY_ENV_DSV41_MODEL_INIT:-zero}
export MY_ENV_DSV41_ENGRAM_INIT=${MY_ENV_DSV41_ENGRAM_INIT:-zero}

# export VERL_DSV41_ZERO_INIT=1 # MY_ENV_DSV41_STEPS=1

# 12-12 跑通时该开关未跳过 checkpoint；当前未提交代码会因此跳过权重加载。
export VERL_DSV41_ZERO_INIT=0
cat > "${JOB_LOG_DIR}/experiment_meta.txt" <<EOF
sub_exp=${SUB_EXP_NAME}
retain_updated_params=${VERL_DSV41_RETAIN_UPDATED_PARAMS}
steps=${STEPS}
trainer_mode=${TRAINER_MODE}
use_remove_padding=${USE_REMOVE_PADDING}
use_dynamic_bsz=${USE_DYNAMIC_BSZ}
optimizer=${OPTIMIZER}
optimizer_impl=${OPTIMIZER_IMPL}
rollout_gpu_mem_util=${ROLLOUT_GPU_MEM_UTIL}
free_cache_engine=${FREE_CACHE_ENGINE}
cpu_affinity_conf=${CPU_AFFINITY_CONF:-unset}
memory_snapshot_step=${VERL_DSV41_MEM_SNAPSHOT_STEP}
EOF

# clear stale local ray from previous failed jobs
ray stop --force >/dev/null 2>&1 || true
sleep 2

if [ "$MASTER_ADDR" = "$CURRENT_IP" ]; then
  # 主节点启动
  echo "${CURRENT_IP} *" >> ${NODE_LIST_FILE}
  cp $(dirname $0)/${DEFAULT_SH} ${JOB_LOG_DIR}/.
  cp $(realpath "$0") ${JOB_LOG_DIR}/.
  ray start --head --port 6766 --object-store-memory=50000000000 --dashboard-host=$MASTER_ADDR --node-ip-address=$CURRENT_IP --dashboard-port=8260 --resources='{"NPU": '$NPUS_PER_NODE'}'
  ray_ec=$?
  if [ "$ray_ec" -ne 0 ]; then
    echo "ray start --head failed with exit ${ray_ec}" >&2
    exit "$ray_ec"
  fi
  while true; do
      ray_status_output=$(ray status)
      npu_count=$(echo "$ray_status_output" | grep -oP '(?<=/)\d+\.\d+(?=\s*NPU)' | head -n 1)
      npu_count_int=$(echo "$npu_count" | awk '{print int($1)}')
      device_count=$((npu_count_int / $NPUS_PER_NODE))
      # 判断 device_count 是否与 NNODES 相等
      if [ "$device_count" -eq "$NNODES" ]; then
          echo "Ray cluster is ready with $device_count devices (from $npu_count NPU resources), starting Python script."
          ray status
          bash $(dirname $0)/${DEFAULT_SH} trainer.total_training_steps=$STEPS "${EXTRA_ARGS[@]}" 2>&1 | tee $LOG_FILE
          train_ec=${PIPESTATUS[0]}
          touch ${JOB_LOG_DIR}/done
          exit "$train_ec"
      else
          echo "Waiting for Ray to allocate $NNODES devices. Current device count: $device_count"
          sleep 5
      fi
  done
else
  # 子节点尝试往主节点注册ray直到成功
  echo "${CURRENT_IP}" >> ${NODE_LIST_FILE}
  while true; do
      # 尝试连接 Ray 集群
      sleep 5
      ray start --address="$MASTER_ADDR:6766" --object-store-memory=50000000000 --resources='{"NPU": '$NPUS_PER_NODE'}' --node-ip-address=$CURRENT_IP
      # 检查连接是否成功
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
