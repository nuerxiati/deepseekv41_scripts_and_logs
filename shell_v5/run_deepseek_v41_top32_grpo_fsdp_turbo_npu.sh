#!/usr/bin/env bash
set -euo pipefail

: "${MODEL_PATH:?请从 ray_start.sh 启动}" "${TRAIN_FILE:?}" "${TEST_FILE:?}" "${CKPTS_DIR:?}"
INFER_BACKEND=${INFER_BACKEND:-vllm}
PROJECT_NAME=${PROJECT_NAME:-GRPO-DeepSeekV41}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-GRPO-DSV41-v5}

NPUS_PER_NODE=${NPUS_PER_NODE:-}
NNODES=${NNODES:-1}

GEN_TP=${GEN_TP:-8}
GEN_DP=${GEN_DP:-1}
GEN_EP=${GEN_EP:-8}
FSDP_SIZE=${FSDP_SIZE:-16}
TP_SIZE=${TP_SIZE:-1}
EP_SIZE=${EP_SIZE:-8}
EFSDP_SIZE=${EFSDP_SIZE:-1}
VP_SIZE=${VP_SIZE:-8}
CP_SIZE=${CP_SIZE:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.6}
TRAINER_MODE=${TRAINER_MODE:-sync}
USE_REMOVE_PADDING=${USE_REMOVE_PADDING:-False}
USE_DYNAMIC_BSZ=${USE_DYNAMIC_BSZ:-False}
ACTOR_PPO_MAX_TOKEN_LEN=${ACTOR_PPO_MAX_TOKEN_LEN:-16384}
export VERL_DSV41_MEM_SNAPSHOT_STEP=${VERL_DSV41_MEM_SNAPSHOT_STEP:-3}

MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-1152}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-512}
export VERL_DSV41_MAX_SEQ_LEN=${VERL_DSV41_MAX_SEQ_LEN:-$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))}
SAMPLE_N=${SAMPLE_N:-8}
TRAIN_BSZ=${TRAIN_BSZ:-8}
VAL_BSZ=${VAL_BSZ:-8}
USE_KL=${USE_KL:-0}
KL_COEF=${KL_COEF:-0.001}

LOCAL_EXPERT_EXPORT=${LOCAL_EXPERT_EXPORT:-${VERL_DSV41_LOCAL_EXPERT_EXPORT:-1}}
if [ "${LOCAL_EXPERT_EXPORT}" = "1" ] && { [ "${GEN_EP}" != "${EP_SIZE}" ] || [ "${EFSDP_SIZE}" != "1" ]; }; then
    echo "LOCAL_EXPERT_EXPORT=1 pairs trainer rank i with engine rank i and streams the rank's" \
         "contiguous expert slice, so it needs GEN_EP == EP_SIZE and a single expert-dim shard" \
         "(got GEN_EP=${GEN_EP} EP_SIZE=${EP_SIZE} EFSDP_SIZE=${EFSDP_SIZE}); disabling it." >&2
    LOCAL_EXPERT_EXPORT=0
fi
export VERL_DSV41_LOCAL_EXPERT_EXPORT=${LOCAL_EXPERT_EXPORT}

ALIGN_NOBI=${VERL_DSV41_ALIGN_NOBI:-0}
if [ "${ALIGN_NOBI}" = "1" ]; then
    BATCH_INVARIANT=false
else
    BATCH_INVARIANT=true
fi

n_devices_per_node=${NPUS_PER_NODE:-16}

case "${DEVICE}" in
    gpu)
        ;;
    npu)
        export VLLM_VERSION=${VLLM_VERSION:-0.30.0}
        export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-1024}
        export ASCEND_CONNECT_TIMEOUT=${ASCEND_CONNECT_TIMEOUT:-10000}
        export ASCEND_TRANSFER_TIMEOUT=${ASCEND_TRANSFER_TIMEOUT:-10000}
        export VLLM_USE_V2_MODEL_RUNNER=${VLLM_USE_V2_MODEL_RUNNER:-0}
        export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-3000}
        export OMP_PROC_BIND=${OMP_PROC_BIND:-false}
        export OMP_NUM_THREADS=${OMP_NUM_THREADS:-10}
        export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1500}
        export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
        export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
        export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
        export HCCL_ASYNC_ERROR_HANDLING=0
        export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-1200}
        ;;
    *)
        echo "Unsupported DEVICE=${DEVICE}. Expected 'gpu' or 'npu'." >&2
        exit 1
        ;;
esac

start_time=$(date +%Y%m%d)_$(date +%H%M%S)
LOG_TAG=$(basename "${MODEL_PATH}")

ACTOR_TURBO="actor_rollout_ref.actor.fsdp_config.turbo_config"
REF_TURBO="actor_rollout_ref.ref.fsdp_config.turbo_config"

FSDP_APPLY_MODULES='{model.embed:{},'\
'model.layers.\{*\}:{},'\
'model.norm:{},'\
'model.head:{}}'

HOOK_MODULES="['model.layers.{*}']"

CHUNK_LOSS_OVERRIDES=()
if [ "${CHUNK_LOSS:-0}" = "1" ]; then
    CHUNK_LOSS_OVERRIDES=(
        "+actor_rollout_ref.actor.fsdp_config.turbo_config.memory.chunk_loss=True"
        "+actor_rollout_ref.actor.fsdp_config.turbo_config.memory.chunk_loss_size=${CHUNK_LOSS_SIZE:-512}"
    )
fi

VISION_FSDP_OVERRIDES=()
if [ "${VERL_DSV41_VISION:-0}" = "1" ]; then
    VISION_FSDP_OVERRIDES=(
        "+actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.ignored_modules=['model.vision','model.aligner']"
    )
fi

VLLM_ADDITIONAL_CONFIG_ROOT="+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config"

VERL_DSV41_ENGINE_LEGACY=${VERL_DSV41_ENGINE_LEGACY:-0}
if [ "${VERL_DSV41_ENGINE_LEGACY}" = "1" ]; then
    ENGINE_LEGACY_OVERRIDES=(
        "${VLLM_ADDITIONAL_CONFIG_ROOT}.enable_engram=false"
        "${VLLM_ADDITIONAL_CONFIG_ROOT}.engram_storage=int8"
    )
else
    ENGINE_LEGACY_OVERRIDES=()
fi

VLLM_ENGRAM_DP_SHARED_MEMORY=${VLLM_ENGRAM_DP_SHARED_MEMORY:-0}
if [ "${VLLM_ENGRAM_DP_SHARED_MEMORY}" = "1" ]; then
    ENGINE_ENGRAM_OVERRIDES=(
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.engram_config.cpu_offload=true"
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.engram_config.dp_shared_memory=true"
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_distributed_timeout_seconds=7200"
    )
    ENGINE_LOAD_OVERRIDES=(
        actor_rollout_ref.rollout.load_format=safetensors
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.model_loader_extra_config.enable_multithread_load=false"
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.safetensors_load_strategy=lazy"
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.enable_ep_weight_filter=true"
    )
else
    ENGINE_ENGRAM_OVERRIDES=(
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.engram_config.cpu_offload=true"
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.engram_config.dp_shared_memory=false"
    )
    ENGINE_LOAD_OVERRIDES=(
        actor_rollout_ref.rollout.load_format=safetensors
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.model_loader_extra_config.enable_multithread_load=false"
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.safetensors_load_strategy=lazy"
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.enable_ep_weight_filter=true"
    )
fi

PIN_OVERRIDES=()
if [[ "$VERL_DSV41_OFFLOAD_PIN_MEMORY" == 1 ]]; then
    PIN_OVERRIDES+=("+actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.pin_memory=true")
else
    PIN_OVERRIDES+=("+actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.pin_memory=false")
fi
ACTOR_MODEL_DTYPE=bf16
if [[ "$DTYPE_OVERRIDES" == 1 ]]; then
    ACTOR_MODEL_DTYPE=fp32
    PIN_OVERRIDES+=(
        "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=fp32"
        "actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.param_dtype=bf16"
    )
fi

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size=${TRAIN_BSZ}
    data.val_batch_size=${VAL_BSZ}
    data.max_prompt_length=${MAX_PROMPT_LEN}
    data.max_response_length=${MAX_RESPONSE_LEN}
    data.filter_overlong_prompts=True
    data.truncation='error'
    data.shuffle=False
    data.seed=42
    +data.apply_chat_template_kwargs.enable_thinking=false
)

MODEL=(
    "actor_rollout_ref.model.path=${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=${USE_REMOVE_PADDING}
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    actor_rollout_ref.model.use_fused_kernels=False
)

if [ -z "${RECOMPUTE_PLAN:-}" ]; then
    RECOMPUTE_PLAN='["model.layers.{*}.ffn","model.layers.{*}.attn"]'
fi
export RECOMPUTE_PLAN

ACTOR=(
    actor_rollout_ref.actor.optim.lr=${LR:-5e-6}
    actor_rollout_ref.actor.optim.optimizer=${OPTIMIZER:-AdamWSwap}
    actor_rollout_ref.actor.optim.optimizer_impl=${OPTIMIZER_IMPL:-fsdp_turbo.memory.swap_optimizer}
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BSZ}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_kl_loss=$([ "${USE_KL}" = "1" ] && echo True || echo False)
    actor_rollout_ref.actor.kl_loss_coef=${KL_COEF}
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_dynamic_bsz=${USE_DYNAMIC_BSZ}
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_PPO_MAX_TOKEN_LEN}
    actor_rollout_ref.actor.strategy=fsdp_turbo_dsv41
    "${ACTOR_TURBO}.distributed.fully_shard_parallel_size=${FSDP_SIZE}"
    "${ACTOR_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "${ACTOR_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${ACTOR_TURBO}.distributed.expert_fully_shard_parallel_size=${EFSDP_SIZE}"
    "+${ACTOR_TURBO}.distributed.vocab_parallel_size=${VP_SIZE}"
    "${ACTOR_TURBO}.distributed.ulysses_parallel_size=1"
    "+${ACTOR_TURBO}.distributed.kv_allgather_parallel_size=${CP_SIZE}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.cast_forward_inputs=False"
    "${ACTOR_TURBO}.distributed.fsdp_plan.output_dtype=null"
    "${ACTOR_TURBO}.distributed.fsdp_plan.num_to_forward_prefetch=${PREFETCH_FWD:-2}"
    "${ACTOR_TURBO}.distributed.fsdp_plan.num_to_backward_prefetch=${PREFETCH_BWD:-2}"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_modules=['model.layers.{*}.ffn.experts']"
    "+${ACTOR_TURBO}.distributed.ep_plan.dispatcher=${EP_DISPATCHER:-all2all}"
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.offload_policy=True
    actor_rollout_ref.actor.fsdp_config.model_dtype=${ACTOR_MODEL_DTYPE}
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    +actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute=true
    "+actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute_plan=${RECOMPUTE_PLAN}"
    "${VISION_FSDP_OVERRIDES[@]}"
    "${CHUNK_LOSS_OVERRIDES[@]}"
)

REF=()
if [ "${USE_KL}" = "1" ]; then REF=(
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.strategy=fsdp_turbo_dsv41
    "${REF_TURBO}.distributed.fully_shard_parallel_size=${FSDP_SIZE}"
    "${REF_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "${REF_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${REF_TURBO}.distributed.expert_fully_shard_parallel_size=${EFSDP_SIZE}"
    "+${REF_TURBO}.distributed.vocab_parallel_size=${VP_SIZE}"
    "${REF_TURBO}.distributed.ulysses_parallel_size=1"
    "+${REF_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${REF_TURBO}.distributed.fsdp_plan.cast_forward_inputs=False"
    "${REF_TURBO}.distributed.fsdp_plan.output_dtype=null"
    "+${REF_TURBO}.distributed.ep_plan.apply_modules=['model.layers.{*}.ffn.experts']"
    "+${REF_TURBO}.distributed.ep_plan.dispatcher=all2all"
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.fsdp_config.use_torch_compile=False
    actor_rollout_ref.ref.fsdp_config.offload_policy=True
    actor_rollout_ref.ref.fsdp_config.model_dtype=${MODEL_DTYPE:-bf16}
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    "${VISION_FSDP_OVERRIDES[@]/actor\./ref.}"
); fi

ROLLOUT=(
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP}
    actor_rollout_ref.rollout.data_parallel_size=${GEN_DP}
    actor_rollout_ref.rollout.expert_parallel_size=${GEN_EP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.kv_cache_memory_bytes=4294967296
    actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))
    actor_rollout_ref.rollout.n=${SAMPLE_N}
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens=$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))
    actor_rollout_ref.rollout.free_cache_engine=${FREE_CACHE_ENGINE:-True}
    actor_rollout_ref.rollout.enforce_eager=False
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[1,2,4,8,16,24,32]
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    actor_rollout_ref.rollout.enable_prefix_caching=False
    actor_rollout_ref.rollout.load_format=auto
    actor_rollout_ref.rollout.agent.default_agent_loop=deepseek_v41_vl_single_turn
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512
    "${VLLM_ADDITIONAL_CONFIG_ROOT}.mc2_comm_alg="
    "${VLLM_ADDITIONAL_CONFIG_ROOT}.enable_fused_mc2=${ENABLE_FUSED_MC2:-0}"
    "${ENGINE_LEGACY_OVERRIDES[@]}"
    "${ENGINE_ENGRAM_OVERRIDES[@]}"
    "${ENGINE_LOAD_OVERRIDES[@]}"
    "${PIN_OVERRIDES[@]}"
    "${VLLM_ADDITIONAL_CONFIG_ROOT}.ascend_compilation_config.enable_npugraph_ex=false"
    "${VLLM_ADDITIONAL_CONFIG_ROOT}.ascend_compilation_config.enable_static_kernel=false"
    "${VLLM_ADDITIONAL_CONFIG_ROOT}.rl_config.enabled=true"
    "${VLLM_ADDITIONAL_CONFIG_ROOT}.rl_config.enable_batch_invariant=${BATCH_INVARIANT}"
)

TRAINER=(
    trainer.critic_warmup=0
    trainer.logger=['console']
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node=${n_devices_per_node}
    trainer.nnodes=${NNODES}
    trainer.balance_batch=${BALANCE_BATCH:-False}
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.resume_mode=disable
    trainer.test_freq=-1
    trainer.total_epochs=1000
    trainer.default_local_dir="${CKPTS_DIR}"
    trainer.v1.trainer_mode=${TRAINER_MODE}
)

unset HCCL_HOST_SOCKET_PORT_RANGE
unset HCCL_NPU_SOCKET_PORT_RANGE
PROFILE=()
if [ "${UPDATE_PROFILE:-false}" = "true" ]; then
    PROFILE=(
        global_profiler.tool=npu
        "global_profiler.steps=[${PROFILE_STEP:-6}]"
        "global_profiler.save_path=${MY_PROFILING_PATH}"
        actor_rollout_ref.actor.profiler.enable=True
        actor_rollout_ref.rollout.profiler.enable=False
        actor_rollout_ref.actor.profiler.all_ranks=False
        "actor_rollout_ref.actor.profiler.ranks=[${PROFILE_RANKS:-0}]"
        actor_rollout_ref.actor.profiler.tool_config.npu.discrete=True
        "actor_rollout_ref.actor.profiler.tool_config.npu.contents=['npu','cpu']"
        actor_rollout_ref.actor.profiler.tool_config.npu.level=level1
        actor_rollout_ref.actor.profiler.tool_config.npu.analysis=False
    )
fi

python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${PROFILE[@]}" \
    "$@"
