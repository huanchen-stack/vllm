# Tail-W4：这个 vLLM fork 相对上游改了什么

- 分支：`tailw4-release`；上游基点：`6bdabbad5b`（`git diff 6bdabbad5b HEAD` 看全部改动）。
- 整体结构和两个 fork 怎么配合，见入口仓库 [`docs/CHANGES.md`](https://github.com/huanchen-stack/tailw4-release/blob/main/docs/CHANGES.md)。这里只讲本 fork。
- 本 fork 是**推理端**：执行 BF16→INT4 切换。什么时候切由 verl 端算好的策略文件决定。
- **全部默认关闭**：不设下面第 4 节的环境变量时，行为和上游 vLLM 一样。双精度必须配合 LoRA 使用（INT4 是挂在 LoRA 层旁边的）。
- 规模：核心新文件约 4.2K 行，改动上游文件约 1.4K 行，工具约 3.3K 行，测试约 6.7K 行（另有约 12K 行测试数据）。
- `docs/design/` 下有每个组件的设计文档（C1–C9 编号），比本文件详细；其中 `model_support.md` 有部分内容已过时（提到已删除的 Gemma-4 / Nemotron），以本文件为准。

---

## 1. 新增模块

### A. 双精度常驻：BF16 和 INT4 两份 base 权重同时在显存里
`vllm/model_executor/dual_precision/`：`loader.py`、`binding.py`、`policy_layers.py`、`validation.py`、`__init__.py`

- 启动时额外加载一份 INT4 checkpoint（用克隆的 config 走正常加载器），按模块名和 BF16 的 LoRA 层配对，只保留配上的层，作为子模块挂在模型上（所以 sleep/wake 会一起卸载和恢复）。
- 每个 LoRA 层的 base GEMM 统一走自定义算子 `torch.ops.vllm.dual_precision_base_linear`，算子里按当前激活的精度选权重。两种精度共用一张 Dynamo 图。
- 启动时一定会做一次 INT4 和 BF16 的余弦相似度检查，低于 0.5 拒绝启动（verl 用 dummy 权重启动时推迟到第一次权重同步之后）。
- 接受 GPTQ、AutoRound、compressed-tensors INT4、ModelOpt NVFP4；拒绝 AWQ、FP8。
- 入口：`attach_dual_precision`、`bind_dual_precision`、`mark_lifecycle_event`、`check_dual_precision_model_runner`（拒绝不支持的配置：V2 runner、spec decode、DP>1 等）。

### B. 策略表（不依赖 torch）
`vllm/v1/core/sched/precision_policy.py`

- 解析策略字符串：`fixed_threshold:<t>`、`fixed_frontier:<K>`（固定切点；BF16 基线用 `fixed_frontier:100000000` 即永不切）、`uniform_w4`，或一个 JSON 文件路径（查找表）。
- 查找表：(当前最长回答的 frontier，按 250 token 一格；prompt 长度档；还在跑的请求数) → 应该在哪个 frontier 切。
- 不依赖 torch，是因为调度器、worker 和 verl 端的 CPU 工具共用这一份定义。
- 入口：`PolicySpec.parse`、`load_precision_policy`、`PolicyDecider.observe`、`PolicyStore.load/reload`（重读时检查 revision）。

### C. 调度器里的切换状态机
`vllm/v1/core/sched/precision_switch.py`

- `RolloutPrecisionSwitcher` 把请求按 rollout 分组（一轮 = `initial_rollout_batch` 个新请求）。每次 `schedule()` 更新最长回答、prompt 中位数、在跑请求数，查表决定当前是 `"bf16"` 还是 `"int4"`。
- **单向**：切到 INT4 后一直到这一轮结束。放在调度器而不是 worker，是因为要看整轮历史并且要锁定，否则 prefill 和请求结束交错时会来回切。
- 切换那一刻往 `VLLM_DUAL_PRECISION_ONLINE_OBSERVATIONS` 指定的 JSONL 写一条 `switch_cohort` 记录（哪些请求还活着、各自已生成多少 token），verl 端的在线更新靠它学习。
- 每到 rollout 边界重读一次策略文件（开了 `RELOAD_POLICY_EACH_ROLLOUT` 时）。
- 入口：`from_settings`、`on_new_request` / `on_request_output` / `on_request_finished`、`tick`。

### D. 两种精度各自的 CUDA graph
`vllm/v1/cudagraph_dispatcher.py`（改）、`vllm/forward_context.py`（`BatchDescriptor.base_precision`）、`gpu_model_runner.py` 里的调用点

- 精度成为 graph 键的一部分。每个带 LoRA 的 batch size（不超过策略里的 `capture_max_batch`）都额外捕获一张 INT4 graph。
- 运行时按调度器给的精度选 graph；没捕获过的组合退回 eager 并告警一次。
- 原因：INT4 只在尾部用，而尾部都是小 batch，没有 graph 的话加速会被 kernel launch 开销吃掉。

### E. 单 adapter 的 LoRA 快速路径
`vllm/lora/ops/torch_ops/rollout_lora_ops.py`（新）、`vllm/lora/punica_wrapper/punica_gpu.py`、`vllm/lora/layers/base_linear.py` 等（改）

- RL rollout 里所有请求用同一个 adapter。把 Punica 的 shrink/expand 换成两次普通 GEMM（`rollout_lora_matmul`），把 QKV、gate-up、Qwen3.5 `in_proj` 这些合并的层打包成一次 GEMM；跳过 Punica 每步的元数据准备（里面有一次 GPU→CPU 同步）。
- `base_forward_override` 是 A 模块用来接管 base GEMM 的钩子。
- 可选双 stream：LoRA 先放到辅助 stream 上。
- 开关：`ROLLOUT_QLORA`（verl 端配置 `lora_fast_path`），消融时关掉。

### F. 切换时重新 prefill（消融用，默认关）
在 `scheduler.py` 和 `request.py` 里。切换时把所有还活着的请求抢占，用 INT4 重算 KV。实验结论是不如直接复用 BF16 的 KV，所以默认关闭；代码还在、有测试。

### G. 小件
- `compressed_tensors_wNa16.py`：`VLLM_MARLIN_INPUT_PADDING`，把 K 补到 128 的倍数以便用 Marlin。原本给 Nemotron 用（已删除），代码保留在开关后面。
- `vllm/v1/sample/prompt_logprob_extra.py`：`VLLM_PROMPT_LOGPROB_EXTRA_TOKEN_IDS`，强制把指定 token（如 EOS）加进 prompt logprobs，研究用。
- `kernel_warmup.py`：FlashInfer autotune 对两种精度各跑一次。

---

## 2. 改动的上游文件

| 文件 | 改了什么 |
|---|---|
| `vllm/v1/core/sched/scheduler.py` | 设了策略时创建切换器；在加请求、更新输出、释放请求处挂钩子；`schedule()` 里调 `tick()` 并把精度放进 `SchedulerOutput`；re-prefill 触发和配置检查 |
| `vllm/v1/core/sched/output.py` | `SchedulerOutput` 加 `dual_precision_base_precision`、`num_unfinished_requests` |
| `vllm/v1/request.py` | 累计输出 token 数、re-prefill 状态等字段 |
| `vllm/forward_context.py` | `BatchDescriptor.base_precision` |
| `vllm/v1/cudagraph_dispatcher.py` | INT4 graph 键、按精度 dispatch、eager 回退 |
| `vllm/v1/worker/gpu_model_runner.py` | 加载 LoRA 后挂 INT4 shadow；每次 forward 前按精度绑定；graph 捕获和显存估算时临时切换后恢复 BF16；权重重载记为生命周期事件 |
| `vllm/v1/worker/gpu_worker.py` | 初始化时检查配置；sleep / wake / 更新权重时记生命周期事件 |
| `vllm/model_executor/warmup/kernel_warmup.py` | 两种精度各 autotune 一次 |
| `vllm/lora/layers/base_linear.py`、`punica_gpu.py`、`{column,row,replicated}_parallel_linear.py`、`utils.py`、`ops/torch_ops/__init__.py` | LoRA 快速路径、base GEMM 钩子、双 stream 顺序 |
| `.../compressed_tensors_wNa16.py` | Marlin K 补齐 |
| `vllm/envs.py` | 下面第 4 节的开关 |
| `pyproject.toml`、`.gitignore` | `gpu_smoke` pytest 标记 |

---

## 3. 一轮 rollout 里发生什么

**调度器决定，model runner 执行。**

1. verl 把配置翻译成下表的环境变量，启动 vLLM server 时注入。
2. 加载模型：BF16 + LoRA，然后挂 INT4 shadow，做余弦检查。
3. 捕获 CUDA graph：BF16 一套，小 batch 再加 INT4 一套。
4. 调度器创建切换器，加载策略。
5. 一轮 rollout 开始（第一个新请求到达）：如果开了每轮重读，就重读 `policy.json`。
6. 每次 `schedule()`：最长回答每跨过一个 250 token 格子就查一次表；到了表给出的切点、且在跑请求数不超过上限，就切到 INT4。
7. worker 按精度绑定权重、选 graph、执行；LoRA 走快速路径。
8. 切换那一刻写一条 `switch_cohort` 记录。
9. INT4 保持到这一轮结束；下一轮第一个请求到来时重新从 BF16 开始。
10. 两轮之间 verl 端的 watcher 读记录、重算策略、覆盖 `policy.json`（revision+1）。**策略只通过文件传给 vLLM，没有 RPC。**
11. 权重同步只更新 LoRA；INT4 shadow 不变，verl 在 `process_weights_after_loading` 期间把它藏起来（Marlin 重排不能重复做）。

---

## 4. 新增的环境变量（都在 `vllm/envs.py`）

| 变量 | 默认 | 含义 |
|---|---|---|
| `VLLM_DUAL_PRECISION_ROLLOUT` | 0 | 打开双精度常驻 |
| `VLLM_DUAL_PRECISION_INT4_MODEL` | "" | INT4 checkpoint 路径 |
| `VLLM_DUAL_PRECISION_BF16_LAYERS` | `none` | 哪些层始终保持 BF16 |
| `VLLM_DUAL_PRECISION_INT4_MODULES` | `all` | `all` 或 `mlp_only` |
| `VLLM_DUAL_PRECISION_VALIDATE_SHADOW` | 0 | 加载时逐层余弦检查 |
| `VLLM_DUAL_PRECISION_VALIDATE_LIFECYCLE` | 0 | sleep / wake / 加载权重后重新检查 |
| `VLLM_DUAL_PRECISION_POLICY` | "" | 策略字符串或 JSON 路径；空 = 不切换 |
| `VLLM_DUAL_PRECISION_ONLINE_OBSERVATIONS` | "" | switch 记录 JSONL 路径 |
| `VLLM_DUAL_PRECISION_RELOAD_POLICY_EACH_ROLLOUT` | 0 | 每轮 rollout 边界重读策略文件 |
| `VLLM_DUAL_PRECISION_REQUIRE_POLICY_ADVANCE` | 0 | 重读时 revision 没前进就报错 |
| `VLLM_DUAL_PRECISION_REPREFILL` | 0 | re-prefill 消融 |
| `ROLLOUT_QLORA` | 0 | LoRA 快速路径 |
| `VLLM_ROLLOUT_LORA_FUSE_PACKED` | 1 | 合并层打包成一次 GEMM |
| `VLLM_ROLLOUT_LORA_PACKED_KERNEL` | `torch` | `torch` 或 `punica`（后者仅消融） |
| `VLLM_LORA_DUAL_STREAM_ORDER` | `lora_first` | 双 stream 顺序（配合上游的 `VLLM_LORA_ENABLE_DUAL_STREAM=1`） |
| `VLLM_LORA_AUX_STREAM_PRIORITY` | 0 | 辅助 stream 优先级（消融） |
| `VLLM_MARLIN_INPUT_PADDING` | 0 | Marlin K 补齐 |
| `VLLM_PROMPT_LOGPROB_EXTRA_TOKEN_IDS` | "" | 强制加进 prompt logprobs 的 token |

---

## 5. `tools/`（都是离线工具，不在 rollout 循环里）

| 工具 | 用途 | 主流程用不用 |
|---|---|---|
| `precision_scheduler/tpot_heatmap.py`（+ `heatmap_plots.py`、`sync_prefill.py`、`synthetic_kv_connector.py`） | 测 BF16 / INT4 在不同 batch × 上下文长度下的单 token 解码时间，输出 `heatmap.json`。用合成 KV 跳过 prefill，所有请求同时开始解码 | **用**（校准第一步；每个模型 × 每种 GPU 测一次） |
| `rollout_lora/make_zero_lora.py` | 生成全零 LoRA adapter | **用**（测速时用） |
| `rollout_lora/kernel_ablation.py`、`run_kernel_ablation.sh` | LoRA kernel 各阶段消融：punica → torch → 合并 → 双 stream | 可选（补证据） |
| `precision_scheduler/models/prepare_phi4mini.py` | 检查 BF16 / INT4 checkpoint 配对，生成零 LoRA | 可选（接入新模型） |
| `precision_policy/replay_policy_log.py` | 用历史日志回放决策 | 可选（审计） |
| `precision_policy/extract_switch_golden.py`、`trim_policy.py` | 生成测试用的 golden 数据 | 仅开发 |

---

## 6. 测试

- **CPU**（直接 pytest）：策略表、切换器（含 golden 回放）、re-prefill、CUDA graph 键、双精度加载 / 绑定 / 生命周期（用 fake）、Marlin 补齐、prompt logprob、heatmap 工具。
- **需要 CUDA、不需要真模型**：`tests/lora/test_rollout_lora_fastpath.py`（含"不触发 GPU→CPU 同步"检查）。
- **GPU 冒烟**（`@pytest.mark.gpu_smoke`，单卡，需要真 checkpoint）：`tests/model_executor/dual_precision/*_gpu.py`、`tests/v1/core/test_precision_{switch,reprefill}_gpu.py`、`tests/v1/cudagraph/test_precision_cudagraphs_gpu.py`、`tools/precision_scheduler/test_tpot_heatmap_gpu.py`。
