# DeepSeek V4.1 单机 8 卡训练

在独立的 Ascend 训练容器中，从脚本仓库根目录运行。入口是 `shell_v5/ray_start.sh`，模型和 PPO 参数在同目录的 `run_deepseek_v41_top32_grpo_fsdp_turbo_npu.sh`。默认跑 20 步同步 GRPO，使用 AdamWSwap、EP 8、EFSDP 1、推理 TP 1 和 DP 8，每批 8 条提示，每条采样 8 次。默认关闭定期保存和验证集评估。

## 1. 准备组件

使用已安装匹配版本 PyTorch、torch_npu、CANN、Ray、verl 和 vLLM 的环境。参考组合为 PyTorch 2.13.0、torch_npu 2.13.0.post2、CANN 9.3.0.P036、vLLM 0.34.0、Transformers 5.19.0。准备好 A5 对应的 fla_npu 和插件自定义算子。Ray 对象存储为 50 GB，容器需要相应的共享内存。

```bash
mkdir -p components_v5
git clone -b rebase_1229 https://github.com/nuerxiati/verl.git components_v5/verl
git clone -b rebase_1229 https://gitcode.com/NurxatAbilmit/FSDPTurbo.git components_v5/FSDPTurbo
git clone -b rebase_1229 https://github.com/nuerxiati/vllm.git components_v5/vllm
git clone -b rebase_1229 https://github.com/nuerxiati/vllm-ascend.git components_v5/vllm-ascend
export COMPONENTS_ROOT="$PWD/components_v5"
```

克隆只提供源码。请在同一环境编译安装 vLLM 和 vllm-ascend 的扩展，确保 `import vllm_ascend.vllm_ascend_C` 成功。已有编译好的源码目录可直接设置 `COMPONENTS_ROOT`。入口会优先使用该目录下的四个仓库及可选的 `runtime_034`。开启新功能前请更新组件，脚本会检查单分片预取、梯度中转和 FP32 审计的代码是否存在。

## 2. 填写本机环境

以下空值在本机填写。文件和目录填写容器内的绝对路径，模型目录包含 config.json、分词器和完整权重，训练和验证数据使用与当前多模态处理器匹配的 Parquet 文件。可用 `ip -o -4 addr show` 查看训练网卡及其 IPv4 地址。

```bash
export MODEL_PATH=""
export TRAIN_FILE=""
export TEST_FILE=""
export LOG_PATH=""
export RAY_HEAD=""
export NIC=""
# 已加载 CANN 环境可留空。需要显式加载时填写 set_env.sh 完整路径。
export CANN_ENV=""
# 需要额外的 SHMEM 动态库时填写库目录。
export SHMEM_LIB=""
```

首次运行先执行 `CHECK_ONLY=1 bash shell_v5/ray_start.sh`。该模式检查必填项、路径和 Hydra 参数，在日志目录写入 config.yaml，不会启动 Ray 或执行训练。它不会验证网络连通性、模型内容或 NPU 算子。实际训练前确认网卡、HCCL、8 张设备及可用内存。入口会启动本次 Ray 并在退出时停止，容器中请勿同时运行其他 Ray 作业。

## 3. 选择一种模式运行

每行是一次独立实验。可先在命令开头加 `CHECK_ONLY=1` 检查对应配置。

```bash
# BF16 基线，关闭参数锁页、单分片提前拷贝和梯度中转
SUB_EXP_NAME=bf16 bash shell_v5/ray_start.sh

# BF16，开启参数锁页、单分片预取及梯度中转
SUB_EXP_NAME=bf16_pin VERL_DSV41_OFFLOAD_PIN_MEMORY=1 bash shell_v5/ray_start.sh

# FP32 主参数，关闭参数锁页
SUB_EXP_NAME=fp32 DTYPE_OVERRIDES=1 bash shell_v5/ray_start.sh

# FP32 主参数，开启参数锁页、单分片预取及梯度中转
SUB_EXP_NAME=fp32_pin DTYPE_OVERRIDES=1 VERL_DSV41_OFFLOAD_PIN_MEMORY=1 bash shell_v5/ray_start.sh
```

|变量|默认值|含义|
|---|---|---|
|STEPS、SUB_EXP_NAME|20、v5|训练步数与日志标识|
|TRAINER_MODE|sync|可改为 colocate_async|
|EP_SIZE、EFSDP_SIZE|8、1|单机两者乘积应为 8|
|ENABLE_FUSED_MC2、MEGAMOE_AUDIT|0、0|推理 MegaMoE 设为 2，审计设为 1 记录调用|
|EP_DISPATCHER|all2all|训练 MegaMoE 设为 mega_moe，同时关闭动态批量、对齐到 1536|
|FIXED_LENGTH|0|设为 1 让 all2all 也用相同的固定长度做对照|
|DTYPE_OVERRIDES|0|设为 1 使用 FP32 主参数、梯度归约及 AdamWSwap 浮点状态。前向和推理副本仍使用 BF16，路由校正偏置保留 FP32|
|VERL_DSV41_OFFLOAD_PIN_MEMORY|0|设为 1 锁页 CPU 参数分片，同时默认开启下面两个开关|
|FSDP_TURBO_SINGLETON_PREFETCH|跟随锁页开关|EFSDP 为 1 时在 unshard 阶段提前拷贝专家参数，可单独设为 0 或 1|
|FSDP_TURBO_GRAD_D2H_STAGING|跟随锁页开关|用可复用锁页槽将梯度送回普通 CPU 内存，可单独设为 0 或 1|
|FSDP_TURBO_GRAD_D2H_STAGING_SLOTS|4|每个训练进程的槽数|
|FSDP_TURBO_GRAD_D2H_STAGING_SLOT_MB|256|每槽容量，单位 MiB，默认总计每进程 1 GiB|
|PREFETCH_FWD、PREFETCH_BWD|2、2|前向、反向预取深度|
|UPDATE_PROFILE、PROFILE_STEP、PROFILE_RANKS|false、6、0|设为 true 时在指定步采集指定 rank，多个 rank 用逗号分隔|

优先在 `ray_start.sh` 顶部集中设置实验开关。MegaMoE 需要匹配的 CANN 和算子，配置检查只能确认参数解析成功。

AdamWSwap 在 NPU 上分批执行更新。FP32 模式关闭参数延迟回写，在更新前后检查 CPU 可训练分片、实际梯度和一阶、二阶矩，并检查融合更新输入。冻结的 Engram 表不在审计范围内，组步数计数器使用 NPU INT64。锁页内存不足时先检查参数和 Engram 的占用，减少中转槽数只能降低中转池占用。

## 4. 核对运行结果

每次在 LOG_PATH 下创建独立目录。查看 experiment_meta.txt、训练日志和 done 标记。仅在训练命令成功退出后写入 done。FP32 的逐 rank 审计保存在 cpu_fp32_rank*.jsonl。对比性能时排除预热步和采集步，并对照实际回复长度。

- `[singleton-h2d]` 中的 `pinned=True separate_stream=True` 表示源分片已锁页且使用独立拷贝流。
- `[grad-d2h-staging] enabled` 表示中转池初始化成功，`copy queued pinned=True` 表示真实梯度已提交。
- 若出现 `pinned staging pre-allocation failed`，梯度回传已回退到同步路径。
- `CPU_FP32_AUDIT` 记录更新前后的分片和状态检查。每个 rank 每步应有两条记录。

日志中可能包含本机配置及数据路径，对外分享前请脱敏。
