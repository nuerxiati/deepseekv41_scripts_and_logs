#!/usr/bin/env bash
set -xeuo pipefail

########################### user-adjustable ###########################
DEVICE=${DEVICE:-$(python3 -c 'import torch_npu' 2>/dev/null && echo npu || echo gpu)}
INFER_BACKEND=${INFER_BACKEND:-vllm}
PROJECT_NAME=${PROJECT_NAME:-GRPO-DeepSeekV41}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-GRPO-DSV41-countbenchqa-longrun}

NPUS_PER_NODE=${NPUS_PER_NODE:-}
NNODES=${NNODES:-1}

# vLLM rollout (mirrors scripts/run_vllm2.sh): TP=8 with expert parallel. vllm-ascend's
# Engram validation requires TP in {1,2,4,8} and PP=PCP=DCP=1.
GEN_TP=${GEN_TP:-8}
# Engine data parallel size (vLLM --data-parallel-size). >1 keeps the replicas in ONE
# logical engine, so expert parallel spans TP x DP (vLLM convention, asserted below).
GEN_DP=${GEN_DP:-1}
GEN_EP=${GEN_EP:-8}
# FSDPTurbo topology (mirrors FSDPTurbo/examples/deepseek_v41/config2.yaml).
FSDP_SIZE=${FSDP_SIZE:-16}
TP_SIZE=${TP_SIZE:-1}
EP_SIZE=${EP_SIZE:-8}
EFSDP_SIZE=${EFSDP_SIZE:-1}
# [1102 CP] KV-AllGather 上下文并行大小：1=关闭（默认，行为不变），2=序列两段切分。
# 注意：>1 时数据侧必须把稠密序列长度补齐到 cp_size*max(compress_ratio) 的倍数，
# 由环境变量 MY_ENV_DSV41_CP_PAD_MULTIPLE 控制（见 my_scripts/1102_run_dsv41_cp_validate_v1.sh）。
CP_SIZE=${CP_SIZE:-1}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.6}
TRAINER_MODE=${TRAINER_MODE:-sync}
USE_REMOVE_PADDING=${USE_REMOVE_PADDING:-False}
USE_DYNAMIC_BSZ=${USE_DYNAMIC_BSZ:-False}
ACTOR_PPO_MAX_TOKEN_LEN=${ACTOR_PPO_MAX_TOKEN_LEN:-16384}
export VERL_DSV41_MEM_SNAPSHOT_STEP=${VERL_DSV41_MEM_SNAPSHOT_STEP:-3}

# 默认用 SFT 热启动权重；top64-bf16 原始权重会 never-EOS（F-31）勿直接 RL
MODEL_PATH=${MODEL_PATH:-"/mnt/share/m00899630/weights/DeepSeek-V4.1-Flash-top32-bf16-noengram"}
# Released V4.1 checkpoints ship no chat template; this directory carries the same
# tokenizer files plus the single-turn template (see scripts/make_dsv41_rl_tokenizer.py).
# tokenizer.json is byte-identical to the checkpoint's, which matters more now: the Engram
# token map is built from it and must agree with the engine's.
TOKENIZER_PATH=${TOKENIZER_PATH:-"/mnt/share/m00899630/dsv41/rl_tokenizer"}
TRAIN_FILE=${TRAIN_FILE:-"/mnt/share/m00899630/dsv41/rl_data/countbenchqa_lite_train.parquet"}
TEST_FILE=${TEST_FILE:-"/mnt/share/m00899630/dsv41/rl_data/countbenchqa_lite_val.parquet"}
CKPTS_DIR=${CKPTS_DIR:-"/mnt/share/m00899630/dsv41/ckpts/${PROJECT_NAME}/${EXPERIMENT_NAME}"}
WORKING_DIR=${WORKING_DIR:-"/mnt/share/n00999851/dsk_v41/components_v3/verl"}
RUNTIME_ENV=${RUNTIME_ENV:-"${WORKING_DIR}/verl/trainer/runtime_env.yaml"}

MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-1152}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-512}
# Sizes the RoPE tables and the per-layer attention scratch caches in the training model;
# must cover prompt+response (the checkpoint's own max_position_embeddings is 1M).
export VERL_DSV41_MAX_SEQ_LEN=${VERL_DSV41_MAX_SEQ_LEN:-$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))}
SAMPLE_N=${SAMPLE_N:-8}
TRAIN_BSZ=${TRAIN_BSZ:-8}
VAL_BSZ=${VAL_BSZ:-8}
# [1030 longrun] KL 关闭：GRPO/DAPO 做法，同时跳过 ref worker（省一份 engram/优化器内存）。
USE_KL=${USE_KL:-0}
KL_COEF=${KL_COEF:-0.001}

# Weight sync: stream only this rank's routed experts instead of all-gathering the packed
# expert tensor on every rank (see wiki/worklog_dsv41_rl.md G13). Colocate pairs trainer
# rank i with engine rank i and both sides shard the expert dimension contiguously by rank,
# so the other ranks' experts are dropped before the transfer. Measured 86.7s -> 6.3s on
# the 4-layer 32-expert checkpoint; on 40 layers x 64 experts the gap is far larger (the
# payload is ~185 GB bf16 and the parameters are CPU-offloaded).
LOCAL_EXPERT_EXPORT=${LOCAL_EXPERT_EXPORT:-${VERL_DSV41_LOCAL_EXPERT_EXPORT:-1}}
if [ "${LOCAL_EXPERT_EXPORT}" = "1" ] && { [ "${GEN_EP}" != "${EP_SIZE}" ] || [ "${EFSDP_SIZE}" != "1" ]; }; then
    echo "LOCAL_EXPERT_EXPORT=1 pairs trainer rank i with engine rank i and streams the rank's" \
         "contiguous expert slice, so it needs GEN_EP == EP_SIZE and a single expert-dim shard" \
         "(got GEN_EP=${GEN_EP} EP_SIZE=${EP_SIZE} EFSDP_SIZE=${EFSDP_SIZE}); disabling it." >&2
    LOCAL_EXPERT_EXPORT=0
fi
export VERL_DSV41_LOCAL_EXPERT_EXPORT=${LOCAL_EXPERT_EXPORT}

# Train-vs-inference consistency A/B (wiki/work_log/pearson_0999/): the engine's batch-invariant
# kernels below are NOT what the offline harness measured against (the historical `engine_real4`
# dump was taken with `dump_engine_stages.py`'s default, i.e. batch invariance OFF), yet every
# production run has had it ON -- and production shows ~2.4x the harness's logprob mismatch.
# Set VERL_DSV41_ALIGN_NOBI=1 to run the engine with `rl_config.enable_batch_invariant=false`.
ALIGN_NOBI=${VERL_DSV41_ALIGN_NOBI:-0}
if [ "${ALIGN_NOBI}" = "1" ]; then
    BATCH_INVARIANT=false
else
    BATCH_INVARIANT=true
fi
########################### end user-adjustable ###########################

########################### derived defaults ###########################
n_devices_per_node=${NPUS_PER_NODE:-16}

case "${DEVICE}" in
    gpu)
        ;;
    npu)
        # vllm-ascend's `vllm_version_is()` branches read this env var first, then fall
        # back to `vllm.__version__`. Value follows the installed engine pairing:
        #   * vllm-ascend main + vLLM v0.30.0 (current)          -> 0.30.0
        #   * the old `sp_feature` fork + vLLM v0.27.x (09-27 runs) -> 0.27.1
        export VLLM_VERSION=${VLLM_VERSION:-0.30.0}
        # EP MoE dispatch/combine (mc2) partitions its comm window from HCCL_BUFFSIZE.
        # 四机 EP32：过小→561002 tiling；过大+脏 HBM→CreateChannels ret[9]。空卡默认 1024。
        export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-1024}
        export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-AIV}
        export ASCEND_CONNECT_TIMEOUT=${ASCEND_CONNECT_TIMEOUT:-10000}
        export ASCEND_TRANSFER_TIMEOUT=${ASCEND_TRANSFER_TIMEOUT:-10000}
        export VLLM_USE_V2_MODEL_RUNNER=${VLLM_USE_V2_MODEL_RUNNER:-0}
        export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}
        export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-3000}
        # Do NOT copy run_vllm2.sh's PYTORCH_NPU_ALLOC_CONF=expandable_segments:True here:
        # in colocated mode vLLM's sleep-mode memory pool rejects expandable segments
        # ("Expandable segments are not compatible with memory pool"), and verl manages the
        # setting itself (set_expandable_segments) around weight syncs.
        export OMP_PROC_BIND=${OMP_PROC_BIND:-false}
        export OMP_NUM_THREADS=${OMP_NUM_THREADS:-10}
        export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1500}
        # Leave the HCCL socket ranges unset. The rebased verl runtime env sets both
        # to "auto", and it drops any value already present in this shell, so Ray
        # workers would otherwise keep the default device port 16666 and collide
        # with vLLM during update_weights.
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

# [1030 rebase] 依赖包路径（vllm/vllm-ascend/FSDPTurbo/verl）由启动脚本
# my_scripts/1030_ray_dsv41_env.sh 统一导出；原 /workspace-verl 路径在本机不存在，删除。

start_time=$(date +%Y%m%d)_$(date +%H%M%S)
# Tag the log with the checkpoint it ran against (layer counts differ between runs).
LOG_TAG=$(basename "${MODEL_PATH}")
mkdir -p logs

########################### shared turbo config values ###########################
ACTOR_TURBO="actor_rollout_ref.actor.fsdp_config.turbo_config"
REF_TURBO="actor_rollout_ref.ref.fsdp_config.turbo_config"  # [2026-10-14] KL run needs the ref worker on the same turbo topology

# Module names as seen by FSDPTurbo: the adapter wraps the backbone as `model`
# (DeepseekV41ForCausalLMAdapter.model = Transformer -> embed / layers.{N} / norm / head).
# Vision is disabled for text-only RL, so no `model.vision.*` entries. FSDPTurbo's
# pre_fsdp_hook materializes the host-offload Engram tables and adds their modules to
# ignored_modules, so `model.layers.{*}` may cover them without FSDP touching the tables.
FSDP_APPLY_MODULES='{model.embed:{},'\
'model.layers.\{*\}:{},'\
'model.norm:{},'\
'model.head:{}}'

HOOK_MODULES="['model.layers.{*}']"

# [2026-10-19 countbenchqa VL] The vision tower/aligner params are frozen by
# the engine (VERL_DSV41_VISION_FREEZE=1) and kept out of FSDP: they are small
# (~0.6 GB), replicated per rank, and never receive gradients. Leaving them in
# the root FSDP group would shard/unshard them on every forward for no gain.
# [codex 1119] LM-head chunked loss: avoids materialising [tokens, vocab] FP32 logits.
# Off by default; experiments set CHUNK_LOSS=1.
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

# ray_start.sh 的「融合算子」框。显式写成某个后端后，该算子失败不再自动回退。
ACTOR_FUSED_OPS=()
REF_FUSED_OPS=()
_fuse_op() {
    ACTOR_FUSED_OPS+=("+${ACTOR_TURBO}.ops.$1=$2")
    REF_FUSED_OPS+=("+${REF_TURBO}.ops.$1=$2")
}
# 不把 MHC 钉成 ascendc：CANN 9.2.2 无 premix 时由注册表落到 Triton（r5 单机已验证）。
# 若后续切共享盘 CANN 9.3 且要强制 ascendc，再打开下面两段。
# if [ "${MY_ENV_FUSED_SINKHORN:-0}" = "1" ]; then
#     _fuse_op mhc_pre_sinkhorn_premix ascendc
# fi
# if [ "${MY_ENV_FUSED_MHC_POST:-0}" = "1" ]; then
#     _fuse_op mhc_post ascendc
# fi
if [ "${MY_ENV_TRAIN_FUSED_CLIPPED_SWIGLU:-0}" = "1" ]; then
    _fuse_op clipped_swiglu ascendc
fi
if [ "${MY_ENV_TRAIN_FUSED_RMS_NORM:-0}" = "1" ]; then
    _fuse_op rms_norm ascendc
fi
if [ "${MY_ENV_TRAIN_SPARSE_FLASH_ATTN:-0}" = "1" ]; then
    _fuse_op sparse_flash_mla ascendc
fi
if [ "${MY_ENV_TRAIN_FUSED_COMPRESSOR:-0}" = "1" ]; then
    _fuse_op compressor ascendc
fi
if [ "${MY_ENV_TRAIN_FUSED_LIGHTNING_INDEXER:-0}" = "1" ]; then
    # shell_v3 跑 A5。910B / 910C / Atlas A3 要换成非量化的那一对，两组不能同时写。
    _fuse_op quant_lightning_indexer_v2 ascendc
    _fuse_op quant_sparse_lightning_indexer ascendc
fi
# CP>1 由 fsdp_turbo_dsv41 引擎改走打包 TND（halo KV），融合算子保持上面的选择。
# 不要在这里改成 eager：那是 BSND KV-AllGather 的慢路径。

# vLLM engine args that the V4.1 Ascend path needs (see scripts/run_vllm2.sh).
# Set as individual overrides: hydra cannot parse a JSON blob containing `{}`.
VLLM_ADDITIONAL_CONFIG_ROOT="+actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config"

# additional_config keys that only the legacy vllm-ascend fork accepts (see ROLLOUT below).
VERL_DSV41_ENGINE_LEGACY=${VERL_DSV41_ENGINE_LEGACY:-0}
if [ "${VERL_DSV41_ENGINE_LEGACY}" = "1" ]; then
    ENGINE_LEGACY_OVERRIDES=(
        "${VLLM_ADDITIONAL_CONFIG_ROOT}.enable_engram=false"
        "${VLLM_ADDITIONAL_CONFIG_ROOT}.engram_storage=int8"
    )
else
    ENGINE_LEGACY_OVERRIDES=()
fi

# Engram host table shared between co-located DP replicas (vLLM EngramConfig.dp_shared_memory,
# the recipe verified in wiki/worklog_dsv41_direct_shard_load.md section 8). Requested here and
# resolved against the launch topology by vllm-ascend: it stays off unless the node-local DP
# group holds more than one replica (single-node DP2 -> one shared host table), and on a
# two-node DP2 layout (one local replica per node) the request resolves to the plain
# TP-sharded table, which is exactly what the per-node 8 chips need.
VLLM_ENGRAM_DP_SHARED_MEMORY=${VLLM_ENGRAM_DP_SHARED_MEMORY:-0}
if [ "${VLLM_ENGRAM_DP_SHARED_MEMORY}" = "1" ]; then
    ENGINE_ENGRAM_OVERRIDES=(
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.engram_config.cpu_offload=true"
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.engram_config.dp_shared_memory=true"
        # One DP rank streams the shared Engram table (~114GB) while the others
        # wait on a gloo all_gather. The 30 min default expires before that copy
        # finishes on this filesystem.
        "+actor_rollout_ref.rollout.engine_kwargs.vllm.cpu_distributed_timeout_seconds=7200"
    )
    # dp_shared_memory 要求引擎真的从 checkpoint 读权重（vLLM 校验 load_format 属于
    # auto/safetensors/pt；verl 的默认 "dummy" 会让 engram 表留空——vllm-ascend 的
    # model.py 对 dummy 直接跳过 checkpoint 读取）。等价于 §八 已验配方（默认 auto 读盘）。
    # 顺带用 §八 的多线程 + 懒加载参数加速这次额外的读盘（~114GB）。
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

# FSDPTurbo 侧 offload 策略的 pin_memory 默认 True：每个参数 init 都会做 pinned 申请
# (torch _fsdp_param.py:397 padded_sharded_param.pin_memory())，在本驱动上 207001 高发（E29/task44）。
# 与 VERL_DSV41_OFFLOAD_PIN_MEMORY=0（M16，verl 侧策略）联动关掉，语义不变（pageable）。
PIN_OVERRIDES=()
if [ "${VERL_DSV41_OFFLOAD_PIN_MEMORY:-1}" = "0" ]; then
    PIN_OVERRIDES=(
        "+actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.pin_memory=false"
    )
fi
# 激活 SWAP 默认 pin_memory=True，96G 机上 aclrtMallocHostWithCfg 207001。
# 与 AdamWSwap 的 MY_ENV_DSV41_SWAP_HOST_PINNED=0 对齐，改走 pageable。
if [ "${MY_ENV_DSV41_SWAP_BLOCK_INPUT:-0}" = "1" ]; then
    PIN_OVERRIDES+=(
        "+actor_rollout_ref.actor.fsdp_config.turbo_config.memory.swap_plan.pin_memory=false"
    )
fi

########################### parameter arrays ###########################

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
    # data.return_raw_chat=True
    # algorithm.rollout_correction.bypass_mode=True
    # [1030 longrun] V4.1 单轮模板关闭 thinking（键不在默认配置中，用 + 追加）
    +data.apply_chat_template_kwargs.enable_thinking=false
)

MODEL=(
    actor_rollout_ref.model.path=${MODEL_PATH}
    # actor_rollout_ref.model.tokenizer_path=${TOKENIZER_PATH}
    # The reference model consumes padded [batch, seq] + attention_mask; the packed
    # (remove-padding) path would require per-sequence position handling it does not have.
    actor_rollout_ref.model.use_remove_padding=${USE_REMOVE_PADDING}
    # V4.1 recompute is disabled inside the FSDPTurbo adapter.
    actor_rollout_ref.model.enable_gradient_checkpointing=False
    # 新版 verl 把 model.use_fused_kernels 默认改成 True，forward 会带上
    # return_dict / shift_labels / temperature。V4.1 adapter 只产出 logits，
    # 没有 fused log_prob。v2 这条路径是关的，关掉后 update_actor 才和 v2 可比。
    actor_rollout_ref.model.use_fused_kernels=False
)

if [ -z "${RECOMPUTE_PLAN:-}" ]; then
    RECOMPUTE_PLAN='["model.layers.{*}.ffn","model.layers.{*}.attn"]'
fi
export RECOMPUTE_PLAN

# EP dispatcher extras（chunkmoe / moonep）。互斥，一次只能选一个 dispatcher。
EP_DISPATCHER=${EP_DISPATCHER:-all2all}
EP_PLAN_EXTRA_OVERRIDES=()
REF_EP_PLAN_EXTRA_OVERRIDES=()
case "${EP_DISPATCHER}" in
    chunkmoe)
        # moe_num_chunks 优先于 moe_chunk_size；默认切 2 段做烟雾验证。
        MOE_NUM_CHUNKS=${MOE_NUM_CHUNKS:-2}
        MOE_CHUNK_SIZE=${MOE_CHUNK_SIZE:-0}
        CHUNK_MOE_RECOMPUTE=${CHUNK_MOE_RECOMPUTE:-False}
        EP_PLAN_EXTRA_OVERRIDES=(
            "+${ACTOR_TURBO}.distributed.ep_plan.moe_num_chunks=${MOE_NUM_CHUNKS}"
            "+${ACTOR_TURBO}.distributed.ep_plan.moe_chunk_size=${MOE_CHUNK_SIZE}"
            "+${ACTOR_TURBO}.distributed.ep_plan.chunk_moe_recompute=${CHUNK_MOE_RECOMPUTE}"
        )
        REF_EP_PLAN_EXTRA_OVERRIDES=(
            "+${REF_TURBO}.distributed.ep_plan.moe_num_chunks=${MOE_NUM_CHUNKS}"
            "+${REF_TURBO}.distributed.ep_plan.moe_chunk_size=${MOE_CHUNK_SIZE}"
            "+${REF_TURBO}.distributed.ep_plan.chunk_moe_recompute=${CHUNK_MOE_RECOMPUTE}"
        )
        ;;
    moonep)
        # 静态容量：动态 bsz 下每卡最多 ACTOR_PPO_MAX_TOKEN_LEN tokens；短序列会 pad。
        # top_k 也可从 text_config.num_experts_per_tok 推导，这里显式钉死避免遗漏。
        MOONEP_TOKENS_PER_RANK=${MOONEP_TOKENS_PER_RANK:-${ACTOR_PPO_MAX_TOKEN_LEN}}
        MOONEP_TOP_K=${MOONEP_TOP_K:-6}
        EP_PLAN_EXTRA_OVERRIDES=(
            "+${ACTOR_TURBO}.distributed.ep_plan.apply_efsdp_modules=[]"
            "+${ACTOR_TURBO}.distributed.ep_plan.moonep_config.tokens_per_rank=${MOONEP_TOKENS_PER_RANK}"
            "+${ACTOR_TURBO}.distributed.ep_plan.moonep_config.top_k=${MOONEP_TOP_K}"
            "+${ACTOR_TURBO}.data.batch_size=1"
            "+${ACTOR_TURBO}.data.max_seq_length=${MOONEP_TOKENS_PER_RANK}"
        )
        REF_EP_PLAN_EXTRA_OVERRIDES=(
            "+${REF_TURBO}.distributed.ep_plan.apply_efsdp_modules=[]"
            "+${REF_TURBO}.distributed.ep_plan.moonep_config.tokens_per_rank=${MOONEP_TOKENS_PER_RANK}"
            "+${REF_TURBO}.distributed.ep_plan.moonep_config.top_k=${MOONEP_TOP_K}"
            "+${REF_TURBO}.data.batch_size=1"
            "+${REF_TURBO}.data.max_seq_length=${MOONEP_TOKENS_PER_RANK}"
        )
        ;;
esac
echo "EP_DISPATCHER=${EP_DISPATCHER} extras=${EP_PLAN_EXTRA_OVERRIDES[*]:-none}"

# Optional precision overrides (task1). Set DTYPE_OVERRIDES=1 in ray_start.sh.
DTYPE_OVERRIDES_ARR=()
if [ "${DTYPE_OVERRIDES:-0}" = "1" ]; then
    DTYPE_OVERRIDES_ARR=(
        actor_rollout_ref.actor.fsdp_config.model_dtype=fp32
        actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.reduce_dtype=fp32
        actor_rollout_ref.actor.fsdp_config.turbo_config.distributed.fsdp_plan.param_dtype=bf16
    )
fi

ACTOR=(
    # lr 由环境变量 LR 控制（默认 5e-6：原 1e-6 步长过小、clipfrac 恒 0，见 worklog task6）
    actor_rollout_ref.actor.optim.lr=${LR:-5e-6}
    actor_rollout_ref.actor.optim.optimizer=${OPTIMIZER:-AdamWSwap}
    actor_rollout_ref.actor.optim.optimizer_impl=${OPTIMIZER_IMPL:-fsdp_turbo.memory.swap_optimizer}
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_BSZ}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    # KL 由环境变量 USE_KL 控制（默认 1=开，low_var_kl/coef 0.001 作稳定锚；0=关并跳过 ref worker）
    actor_rollout_ref.actor.use_kl_loss=$([ "${USE_KL}" = "1" ] && echo True || echo False)
    actor_rollout_ref.actor.kl_loss_coef=${KL_COEF}
    actor_rollout_ref.actor.entropy_coeff=0
    actor_rollout_ref.actor.use_dynamic_bsz=${USE_DYNAMIC_BSZ}
    # actor_rollout_ref.actor.ppo_epochs=1
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_PPO_MAX_TOKEN_LEN}
    actor_rollout_ref.actor.strategy=fsdp_turbo_dsv41
    "${ACTOR_TURBO}.distributed.fully_shard_parallel_size=${FSDP_SIZE}"
    "${ACTOR_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "${ACTOR_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${ACTOR_TURBO}.distributed.expert_fully_shard_parallel_size=${EFSDP_SIZE}"
    "${ACTOR_TURBO}.distributed.ulysses_parallel_size=1"
    # + 前缀：kv_allgather_parallel_size 不在 Hydra struct 里，必须用 + 追加（实测）
    "+${ACTOR_TURBO}.distributed.kv_allgather_parallel_size=${CP_SIZE}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${ACTOR_TURBO}.distributed.fsdp_plan.cast_forward_inputs=False"
    "${ACTOR_TURBO}.distributed.fsdp_plan.output_dtype=null"
    "${ACTOR_TURBO}.distributed.fsdp_plan.num_to_forward_prefetch=${PREFETCH_FWD:-2}"
    "${ACTOR_TURBO}.distributed.fsdp_plan.num_to_backward_prefetch=${PREFETCH_BWD:-2}"
    # "+${ACTOR_TURBO}.distributed.ep_plan.fixed_router=True"
    "+${ACTOR_TURBO}.distributed.ep_plan.apply_modules=['model.layers.{*}.ffn.experts']"
    # EP dispatcher: all2all (default) | chunkmoe | moonep | mc2 | ...
    # chunkmoe / moonep 互斥，用 EP_DISPATCHER 切换。MoonEP 还需 npu_patch（见 ray_start.sh）。
    "+${ACTOR_TURBO}.distributed.ep_plan.dispatcher=${EP_DISPATCHER:-all2all}"
    "${EP_PLAN_EXTRA_OVERRIDES[@]}"
    actor_rollout_ref.actor.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.actor.fsdp_config.entropy_checkpointing=True
    actor_rollout_ref.actor.entropy_from_logits_with_chunking=True
    actor_rollout_ref.actor.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.use_torch_compile=False
    actor_rollout_ref.actor.fsdp_config.offload_policy=${OFFLOAD_POLICY:-True}
    actor_rollout_ref.actor.fsdp_config.param_offload=${PARAM_OFFLOAD:-True} #3
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OPTIMIZER_OFFLOAD:-True}
    # [1030 longrun] ffn 激活重算（W3 长跑已验证）；attn 重算是 rebase 后新上游能力
    # （FSDPTurbo 1dae0be：V4.1-Flash A/B 实测峰值 -11.3%、步时 +2.4%），补上后 update
    # 峰值再降约 4 GiB，抵消 colocate 下 rollout 引擎 sleep 残差（step4 LM head 处 OOM）。
    +actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute=${RECOMPUTE_ENABLE:-true}
    # RECOMPUTE_PLAN override (default ffn+attn; use ["model.layers.{*}"] for full-layer recompute)
    "+actor_rollout_ref.actor.fsdp_config.turbo_config.memory.recompute_plan=${RECOMPUTE_PLAN}"
    "${VISION_FSDP_OVERRIDES[@]}"
    "${CHUNK_LOSS_OVERRIDES[@]}"
    "${ACTOR_FUSED_OPS[@]}"
    "${DTYPE_OVERRIDES_ARR[@]}"
)

REF=()
if [ "${USE_KL}" = "1" ]; then REF=(
    # [2026-10-14 KL run] mirror of run_deepseek_v41_grpo_fsdp_turbo_npu.sh's REF block:
    # the ref worker rebuilds the engram-bearing model, so it needs the same 1-D EP mesh.
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.ref.strategy=fsdp_turbo_dsv41
    "${REF_TURBO}.distributed.fully_shard_parallel_size=${FSDP_SIZE}"
    "${REF_TURBO}.distributed.tensor_parallel_size=${TP_SIZE}"
    "${REF_TURBO}.distributed.expert_parallel_size=${EP_SIZE}"
    "${REF_TURBO}.distributed.expert_fully_shard_parallel_size=${EFSDP_SIZE}"
    "${REF_TURBO}.distributed.ulysses_parallel_size=1"
    "+${REF_TURBO}.distributed.fsdp_plan.apply_modules=${FSDP_APPLY_MODULES}"
    "+${REF_TURBO}.distributed.fsdp_plan.hook_modules=${HOOK_MODULES}"
    "+${REF_TURBO}.distributed.fsdp_plan.cast_forward_inputs=False"
    "${REF_TURBO}.distributed.fsdp_plan.output_dtype=null"
    "+${REF_TURBO}.distributed.ep_plan.apply_modules=['model.layers.{*}.ffn.experts']"
    "+${REF_TURBO}.distributed.ep_plan.dispatcher=${EP_DISPATCHER:-all2all}"
    "${REF_EP_PLAN_EXTRA_OVERRIDES[@]}"
    actor_rollout_ref.ref.fsdp_config.reshard_after_forward=True
    actor_rollout_ref.ref.entropy_from_logits_with_chunking=True
    actor_rollout_ref.ref.use_torch_compile=False
    actor_rollout_ref.ref.fsdp_config.use_torch_compile=False
    actor_rollout_ref.ref.fsdp_config.offload_policy=True
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    "${VISION_FSDP_OVERRIDES[@]/actor\./ref.}"
    "${REF_FUSED_OPS[@]}"
); fi

ROLLOUT=(
    actor_rollout_ref.rollout.name=${INFER_BACKEND}
    # actor_rollout_ref.rollout.ignore_eos=True
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP}
    actor_rollout_ref.rollout.data_parallel_size=${GEN_DP}
    actor_rollout_ref.rollout.expert_parallel_size=${GEN_EP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.max_model_len=$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))
    actor_rollout_ref.rollout.n=${SAMPLE_N}
    actor_rollout_ref.rollout.enable_chunked_prefill=True
    actor_rollout_ref.rollout.max_num_batched_tokens=$((MAX_PROMPT_LEN + MAX_RESPONSE_LEN))
    # [1203] 训推一致
    actor_rollout_ref.rollout.max_num_seqs=${MAX_NUM_SEQS:-128}
    # actor_rollout_ref.rollout.logprobs_mode=raw_logprobs
    # actor_rollout_ref.rollout.seed=42
    # actor_rollout_ref.rollout.temperature=1.0
    # actor_rollout_ref.rollout.top_p=1.0
    # actor_rollout_ref.rollout.top_k=-1
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.block_size=128
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.async_scheduling=true
    # +actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.multistream_overlap_shared_expert=true
    #
    actor_rollout_ref.rollout.free_cache_engine=${FREE_CACHE_ENGINE:-True}
    # C02-A07: colocate_async keeps the engine resident; CAMEM sleep mode is
    # incompatible with this host driver (aclrtMapMem 207001 during embedding).
    +actor_rollout_ref.rollout.enable_sleep_mode=${ENABLE_SLEEP_MODE:-True}
    actor_rollout_ref.rollout.enforce_eager=False
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_capture_sizes=[1,2,4,8,16,24,32,64,128]
    +actor_rollout_ref.rollout.engine_kwargs.vllm.compilation_config.cudagraph_mode=FULL_DECODE_ONLY
    actor_rollout_ref.rollout.enable_prefix_caching=False
    # [1030 longrun] VL 模型必须从 checkpoint 真实加载（dummy 会丢视觉/engram 语义）
    actor_rollout_ref.rollout.load_format=auto
    # [1030 longrun] countbenchqa 的 <image> 单轮 agent loop
    actor_rollout_ref.rollout.agent.default_agent_loop=deepseek_v41_vl_single_turn
    # Keep the transfer bucket small: the export materializes each fused expert tensor
    # on every rank while the rollout engine already holds its share of the card.
    actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes=512
    "${VLLM_ADDITIONAL_CONFIG_ROOT}.mc2_comm_alg="
    # `enable_engram` / `engram_storage` were additional_config keys of the vllm-ascend
    # `sp_feature` fork (paired with vLLM 0.27.x). The upstream line now validates with
    # `extra="forbid"` and carries no such keys -- Engram lives in the model config and in
    # vLLM's EngramConfig there -- so only pass them for the legacy pairing.
    # Engram itself is NOT disabled here: the checkpoint declares engram_layer_ids, and
    # vllm-ascend's _validate_engram_config then supplies EngramConfig() itself, with
    # cpu_offload defaulting to VLLM_PLE_CPU_OFFLOAD=1 (tables in registered host memory,
    # read through UVA). The trainer mirrors that (frozen host tables), see the impl.
    "${ENGINE_LEGACY_OVERRIDES[@]}"
    "${ENGINE_ENGRAM_OVERRIDES[@]}"
    "${ENGINE_LOAD_OVERRIDES[@]}"
    "${PIN_OVERRIDES[@]}"
    "${VLLM_ADDITIONAL_CONFIG_ROOT}.ascend_compilation_config.enable_npugraph_ex=false"
    "${VLLM_ADDITIONAL_CONFIG_ROOT}.ascend_compilation_config.enable_static_kernel=false"
    # RL weight updates need weight_nz_mode=0 (FRACTAL_NZ breaks synced-weight precision);
    # rl_config.enabled sets that (and disables expandable segments) on the Ascend side.
    "${VLLM_ADDITIONAL_CONFIG_ROOT}.rl_config.enabled=true"
    # Train/inference consistency: the rollout logprobs are produced by token-by-token
    # decode against a paged KV cache in a dynamically composed batch, while the trainer
    # recomputes them in one padded forward. Batch-invariant kernels remove the engine's
    # own batch-composition dependence (see wiki/work_log/pearson_0999/).
    "${VLLM_ADDITIONAL_CONFIG_ROOT}.rl_config.enable_batch_invariant=${BATCH_INVARIANT}"
)


# 只在 UPDATE_PROFILE=true 时采集 actor 的 update。level1，只要 npu/cpu，
# 不采 stack、shape、memory，避免把 profiling 目录撑大。数据落在本次任务目录。
PROFILE=()
if [ "${UPDATE_PROFILE:-false}" = "true" ]; then
    PROFILE=(
        global_profiler.tool=npu
        "global_profiler.steps=[${PROFILE_STEP:-2}]"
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
    trainer.test_freq=-1
    # [1030 longrun] 长跑按步数停止（默认 500 step），epoch 上限给足
    trainer.total_epochs=1000
    # # [1030 longrun] 失败组同步重采样，避免组内全失败/全同导致优势全 0
    # trainer.v1.sampler.sync_refill_failed_groups=${SYNC_REFILL:-False}
    trainer.default_local_dir="${CKPTS_DIR}"
    trainer.v1.trainer_mode=${TRAINER_MODE}
)

########################### launch ###########################
# 四机 EP 需要稳定端口段；若上层未设再给默认，不要 unset 掉 ray_start 的配置。
export HCCL_HOST_SOCKET_PORT_RANGE=${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60150}
export HCCL_NPU_SOCKET_PORT_RANGE=${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61150}
python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${REF[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${PROFILE[@]}" \
    "$@"
