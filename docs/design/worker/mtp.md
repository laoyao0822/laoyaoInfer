# MTP 与投机解码通用设计

> **这篇文档讲什么**：`laoyaoInfer` 跨控制面（C++）与执行面（Python GPU Worker）的通用 MTP / 投机解码（Speculative Decoding）框架，涵盖异步多步重叠（`max_in_flight_steps >= 2`）、资源上界预留与事后按实结账、统一 `Q = 1 + K` 静态 Full CUDA Graph 与 PD 分离协同。  
> **核心设计**：落位 [coredesign.md](../../../coredesign.md) 第 24 条——**控制面按最坏上界备齐余量、事后按实结账；Worker 在已分配物理页内 GPU 全权自治**。算法无关的调度/内存/协议底座全部收敛在此文档，特定 Draft 算法（如 Kimi K3.1 Pro DSpark）按独立 `Speculator` 插件扩展（见 [DSpark 专有设计](dspark.md)）。

## 总体权责与双步重叠闭环

```mermaid
flowchart LR
    SCH["C++ Scheduler / InFlightSteps\n按 confirmed + inflight*(1+K) 推上界\n不等待上步回包直接排下一步"] --> KVM["C++ KVManager\n按乐观上界备齐物理页与可选快照槽\n满池 best-effort 跳过可选槽"]
    KVM --> ENG["C++ Engine / Planners\nCudaGraph: padded_bs*(1+K)\nKvDelta: 仅增量下发新页与 ckpt_pos"]
    ENG -->|"ExecutionPlan (零新增 wire 字段)"| GPU["Python Worker (GPU 自治)\n维护权威 gpu_seq_len / draft_tokens\nTarget Verify(Q=1+K) -> Reject -> Draft"]
    GPU -->|"StepResult: 真实 confirmed_end + output_tokens"| SETTLE["C++ 按实结账\n仅发布 <= confirmed_end 前缀\n收回未用余量 · 正常部分接受不排空"]
    SETTLE --> SCH
```

- **不变量（零越界、零块表回滚）**：对任意在途 Decode 步 $s$，GPU 侧真实写入终点恒满足 $\text{gpu\_seq\_len}_{\text{after } s} \le \text{scheduled}_s.\text{end}$；所有物理页与状态槽均在控制面提前备妥，多领的尾页留在块表供后续步覆写并在请求退出时统一归还。
- **零侵入关闭路径**：未配置 `--speculative-model-path`（`num_speculative_tokens == 0`）时，全部控制面公式退化为 `decode_step_tokens = 1`、Worker 不加载 `spec_decode/` 模块，零额外开销。

## 控制面契约（C++）

### 1. 启动配置与 Fail-Fast 校验（`config/` & `runtime/`）

- `EngineArgs` 新增 `speculative_model_path`（默认空=关闭）与 `num_speculative_tokens`（记为 `K`，默认 `0`=关闭；单步最大验证宽度 `Q = 1 + K`）。
- 校验规则：
  - `speculative_model_path` 非空时 `num_speculative_tokens > 0`；
  - `model_path` 非空且 `num_speculative_tokens > 0` 时 `speculative_model_path` 非空；
  - `scheduler.max_batch_tokens >= 1 + num_speculative_tokens`（确保至少可放入 1 条完整 Decode 验证请求）。
- `InstanceRuntime` 将 `num_speculative_tokens` 装配进 `Scheduler`、`CudaGraphPlannerConfig`、`EpMetaPlanner` 与各 `CacheGroup`；`IpcWorkerChannel` 向 Worker 透传 `--speculative-model-path`、`--num-speculative-tokens` 及 `--role`。

### 2. 有界重叠调度与 Draining 区分（`scheduler/`）

- **防 `O(steps)` 无限漂移的 Decode 续排起点（`InFlightSteps`）**：
  - **Prefill**：仍按确定性分块游标 `max(tracking.submitted_end, confirmed_kv_tokens)` 衔接；
  - **Decode**：每步在途验证最多推进 `Q = 1 + K` 个 token，因此续排起点取 **`confirmed_kv_tokens + in_flight_decode_count * (1 + K)`**。每步 `StepResult` 回包立即收回未用余量，任意长序列的超额预留恒被锁死在 $\le \text{max\_in\_flight\_steps} \times (1 + K)$（如双步 `K=7` 最多 16 token），且归纳保证每步 $\text{gpu\_seq\_len} \le \text{scheduled}.\text{end}$。
- **候选上限与禁止 Decode 半截截断**：
  - `Scheduler::build_step_plan()` 为 Decode 候选设置 `[begin, min(max_end, begin + 1 + K))`，其中 `max_end = confirmed_kv_tokens + (max_new_tokens - generated_tokens.size())`（恒等于 `prompt_size + max_new_tokens - 1`）；
  - `SchedulingPolicy` 尊重候选宽度（解除纯 Decode 角色硬编码 `1`），且 Decode 候选**原子扣减**——剩余 `remaining_tokens < (limit - begin)` 时留待下步，不做半截截短，防止 KV 页少分配。
- **Draining 语义区分（`InFlightSteps::complete`）**：
  - `Prefill` 部分确认（`confirmed_end < scheduled.end`）或任意失败（`failed`）自动置 `draining = true`；
  - `Decode` 正常部分接受（`confirmed_end < scheduled.end`）**不触发 `draining`**，因为第 `N+1` 步在 GPU 上自动从第 `N` 步真实 `gpu_seq_len` 续算；仅 EOS / Length / Failure 终态经 `Scheduler::apply_result()` 显式 `mark_draining()` 过滤掉已多发的一步。
- **EOS 中途截断与 KV 确认一致性（`Scheduler::confirm_kv`）**：
  - 若某步接受多个 token 但中途命中 EOS（例如 `confirmed_end = 258` 而截断后 `inputs.size() = 256`），仅向 `KVManager::confirm()` 传入截至 EOS 的 `inputs`，且仅在 `is_terminal && inputs.size() == confirmed_end` 时允许 LinearState 走终态工作槽原地发布，避免将已推进到 `258` 的工作槽误发为 `256`。

### 3. 缓存组按上界备槽与按实发布（`kv_manager/`）

所有组件差异收敛在 `csrc/kv_manager/components/`，`KVManager` 门面接口零变动：

| 缓存组 | 备槽规则（`prepare`） | 发布与裁剪规则（`confirm`） |
| --- | --- | --- |
| **Full（Target MLA/GQA）** | 按乐观上界 `target_tokens` 补齐缺失页（零改动）；末步贴近 `max_end` 时超出 `max_end` 的 padding query 由 Worker 写入 HBM 预留 `0` 号 padding 槽 | 仅发布 `< confirmed_tokens / page_size` 的完整页 |
| **SWA（如 Draft 滑窗 KV）** | 通过 `extra_query_tokens`（Decode/Hybrid 设为 `K`，Prefill 为 `0`）按 `target_tokens + extra_query_tokens` 备页，为 Draft query 提供 scratch 槽位 | 严格按 `confirmed_tokens` 发布满页与滑窗裁剪，绝不发布 scratch 页 |
| **LinearState（如 Target KDA）** | 必选准入恒按 1 份 `working_slot`；`K > 0` Decode 下用剩余余量 best-effort 预配至多 1 个持久 `pending_decode_ckpt {target_pos, slot}`（见 [LinearState 前缀快照](../kv_manager/linear-state-snapshot.md)） | 仅当 `confirmed_tokens >= target_pos` 时发布快照并清空 pending；提前退出随 `take_all_pages()` 回收 |

### 4. 执行形态规划与零扩协议复用（`engine/` & `kv_transfer/`）

- **`CudaGraphPlanner`**：配置新增 `decode_tokens_per_req = 1 + K`；纯 Decode 判定放宽为 `1 <= (req.end - req.begin) <= decode_tokens_per_req`（请求末步受 `max_end` 截短仍命中 Full Graph），输出 `GraphStepMeta{Full, padded_bs * (1 + K), padded_bs}`。
- **`EpMetaPlanner`**：Full Graph 路径直接消费 `graph_meta->padded_tokens`；Eager Decode 路径按 `requests.size() * decode_tokens_per_req` 计算 `local_tokens`，与 Worker 统一 `Q = 1 + K` 前向对齐。
- **`KvDeltaPlanner`**：`LinearStateDelta` 的 `checkpoint_offset` 语义统一为绝对位置 `checkpoint_pos`（`u64` 复用原 wire 槽位），`GroupCursor` 增加 `synced_ckpt_pos` 去重。
- **零改动直接复用**：
  - `wire_codec.cpp`：IPC 二进制帧零新增字段（`WorkerOutput` 已支持 `confirmed_end` 与变长 `output_tokens`）；
  - `ActiveRequest` / `StepResultCollector` / `InstanceMonitor`：已支持多 token 确认、EOS 截断、`confirmed_end <= scheduled_end` 校验与 `laoyao_engine_mtp_accepted_tokens_total` 指标；
  - `kv_transfer/`：Draft 若持有独立 KV 缓存，直接注册为标准 `CacheGroup`（如 `SWA`）纳入 `WorkerSpec` 与 `KVPoolBuilder`，PD 分离的导出/拉取/NIXL RDMA 搬运零改动自动覆盖，且 `export_request()` 天然只导出 `<= valid_tokens` 的真实页、跳过 scratch 尾页。

## Worker 侧通用执行架构（Python）

### 模块分层（高内聚、解耦特定算法）

```text
python/laoyao_infer/spec_decode/
├── __init__.py
├── base.py               # Speculator 抽象接口与 SpecVerifyResult / DraftOutput 契约
├── config.py             # Draft 模型配置解析（按 architectures 路由到具体实现）
├── dspark_model.py       # DSpark 专有模型（见 dspark.md）
├── dspark_backend.py     # DSpark Draft SWA 后端（见 dspark.md）
└── dspark_runner.py      # DSpark Speculator 实现（见 dspark.md）
```

### GPU 权威槽位状态（`RequestSlots`）

在原有 `last_sampled_token [max_reqs + 1]` 基础上，启用 MTP 时按稳定 `req_slot` 新增 GPU 权威状态（0 号槽为 padding 哨兵，退场 `free_requests()` 自动归零）：

| 张量 | 形状 / 类型 | 语义 |
| --- | --- | --- |
| `gpu_seq_len` | `[max_reqs + 1] int32` | 请求已确认的真实 KV 长度（Prefill 末步置为 `prompt_len`；PD 首步 Decode 置为 `prompt_len`；每步 Decode 原地 `+= commit_len`） |
| `max_seq_len` | `[max_reqs + 1] int32` | 请求允许写入的 KV 绝对上限 `prompt_len + max_new_tokens - 1`（用于末步截断与 padding 槽防越界） |
| `draft_tokens` | `[max_reqs + 1, K] int32` | 上一步 Draft 生成的待验证候选 token |
| `num_draft_tokens` | `[max_reqs + 1] int32` | 当前有效候选数（常规步为 `K`；PD 首步 Decode 或 Prefill 后未预生成草稿时为 `0`） |
| `draft_logits` | `[max_reqs + 1, K, V_draft] bf16` | 可选（由具体 `Speculator` 按需持有），用于非 Greedy 采样（Temperature / Top-K / Top-P）的精确拒绝采样概率分布 |

### 统一 `Q = 1 + K` 验证与拒绝采样主流程

无论单步内各请求是常规满草稿（`num_draft_tokens == K`）、PD 首步无草稿（`num_draft_tokens == 0`），还是贴近 `max_seq_len` 的最后一步，Target Decode 均走**统一固定形状 `Q = 1 + K`**（100% 命中静态 Full CUDA Graph，无按 `num_draft_tokens` 拆图）：

1. **GPU 原地拼装 Verify 输入（零 H2D 同步）**：
   - 第 `0` 位取 `last_sampled_token[slot]`，第 `1..K` 位取 `draft_tokens[slot, :K]`；
   - `positions[b, j] = gpu_seq_len[slot] + j`；
   - 对 `positions[b, j] >= max_seq_len[slot]` 或 `j > num_draft_tokens[slot]` 的位置，Target KV 写入映射到 HBM 预留的 `0` 号 padding 槽，避免越界污染真实页。
2. **Target Verify Forward（`CudaGraphRunner`）**：
   - `CudaGraphRunner` 将静态输入/输出缓冲按 `max_cg_bs * (1 + K)` 分配，支持可选辅助隐态输出槽位（如 `aux_hidden_states` 供 EAGLE / DSpark 消费），捕获与回放复用同一套 3 钩子协议（[CUDA Graph 设计](cuda-graph.md)）。
   - 输出 `[B, Q, H]` 隐态并经 `lm_head` 产出 `[B, Q, V]` Target Logits。
3. **拒绝采样与全档采样支持（仅 `output_rank` 执行 + 1 次跨 TP 广播）**：
   - **Greedy**：直接比对 `argmax(target_logits[:, j]) == draft_tokens[:, j]`，求首个不匹配位置 `accepted ∈ [0, num_draft_tokens]`，取 `bonus = argmax(target_logits[:, accepted])`，总提交数 `commit_len = min(accepted + 1, max_seq_len - gpu_seq_len)`；
   - **非 Greedy（Temperature / Top-K / Top-P）**：先对 Target / Draft Logits 按请求级 `(temperature, top_k, top_p)` 施加掩码（`laoyao_ops.top_k_top_p_mask_logits`），再调用 `laoyao_ops.dspark_rejection_sample(mode="logits")` 以无状态 `(seed, gpu_seq_len + j)` 完成严格无偏拒绝采样与残差分布重采样，产出 `accepted_tokens` 与 `commit_len`（同样截断至 `max_seq_len - gpu_seq_len`）；
   - **PD 首步（`num_draft_tokens == 0`）**：自然在 `j = 0` 处接受 `0` 个草稿、采出 `1` 个 `bonus` token（`commit_len = 1`），无需单独 Eager 分支；
   - `TP > 1` 时做 1 次紧凑 GPU `tp_broadcast` 将 `(commit_len [B], accepted_tokens [B, Q], bonus_token [B])` 同步到全部 TP 卡。
4. **状态提交 ∥ Draft 生成**：
   - 各卡调用 `Speculator.post_verify_and_draft(...)`：推进/提交 Target 状态（如 KDA 副流异步 commit）、更新 `last_sampled_token = bonus_token`、`gpu_seq_len += commit_len`，并行产出下一步 `draft_tokens [B, K]` 与 `num_draft_tokens = K`。
5. **单次小包 D2H 回包（仅 `output_rank`）**：
   - 拷回 `confirmed_end = gpu_seq_len` 与各请求本步 `output_tokens`（长度为 `commit_len`，即 `accepted_drafts + [bonus]`），组装 `WorkerOutput` 发回 C++ `Engine`。

### `Speculator` 插件接口（`spec_decode/base.py`）

为保持 `ModelRunner` 与具体投机算法解耦，`Speculator` 收敛为 6 个核心方法：

| 方法 | 职责 |
| --- | --- |
| `attention_backends()` | 返回 Draft 自有的 `AttentionBackend` 列表（无 KV 的纯投影 MTP 头可返回空列表；DSpark 返回 `[DraftSwaAttnBackend]`），统一接入 `KVPoolStore` 显存预算与 `KVTransfer` |
| `capture_cuda_graphs(capture_sizes, graph_pool)` | 在 `InitKV` 后、发 `InitAck` 前与 Target 共享 `graph_pool` 完成 Draft 侧 Full CUDA Graph 降序捕获 |
| `on_prefill_step(batch, hidden_states, aux_hidden, sampled_tokens)` | Prefill chunk 完成后同步更新 Draft 上下文缓存（如 DSpark 写 Context-KV）；纯 P 角色跳过 Draft 采样 |
| `prepare_verify_inputs(batch, slots)` | 由 GPU 权威状态组装 Target Verify 的 `Q = 1 + K` 输入与掩码 |
| `post_verify_and_draft(batch, slots, verify_out, graph_bs)` | 消费拒绝采样结果，协调 Target 状态提交与 Draft 前向/采样（命中 Full Graph 时直接重放 Draft Graph） |
| `free_requests(freed_slots)` / `close()` | 释放请求槽关联缓冲；停机时先销毁 Draft Graph 再释放池资源 |

返回 [DSpark 专有设计](dspark.md) · [CUDA Graph 设计](cuda-graph.md) · [Plan 翻译与同步执行](plan-execution.md) · [StepPlan 与在途步追踪](../scheduler/step-plan.md)
