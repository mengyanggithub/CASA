# CASA 代码改动账本

每次 Codex 修改代码，都必须在这里新增或更新一条 CCL 记录。实验账本只引用 CCL id，不在 `memory/experiment_ledger.md` 中塞完整代码细节。

## CCL-000：E000 stale rollout queue implementation

```text
status: accepted
linked_experiment: CASA-v1_E000
branch: null
commit: null
review_file: code_reviews/codex_patch_reviews/CCL-000.md
```

### 目的

按 `references/E000_stale_impl.md` 实现 M2PO-style stale rollout FIFO 队列，用于先形成 CASA-v1 的 stale baseline anchor。

### 改动范围

- 在 `DataProto` 中新增 stale queue 用的 token tensor `int64 -> int32 -> int64` 转换 helper；
- 在 `RayPPOTrainer` 中新增 `stale_data_queue`、chunked checkpoint save/load、resume fallback、入队/出队逻辑和 tau 较大时的 step 1 queue checkpoint；
- 在 trainer 中维护轻量 `rollout_version` 计数器，并在 batch `meta_info` 和训练 metrics 中记录 E001/E002 需要追踪的基础字段：`staleness_tau`、`rollout_producer_step`、`rollout_version`、`behavior_logprob_key`、`current_logprob_key`、`response_mask_key` 以及 `stale/*` queue metadata；
- 新增 tau0 / tau64 / tau128 E000 launch 脚本，并显式打开 `actor_rollout_ref.rollout.calculate_log_probs=True`；
- 新增 `tests/casa/test_e000_stale_queue.py` 作为最小 dtype/FIFO sanity check。

### 明确未改

- 未修改 actor loss、advantage、reward、eval 口径或 optimizer 语义；
- 未实现 E001 diagnostic；
- 未实现 CASA projection、Huberized K3 diagnostic、strict denominator branch、CASA-k 或 multi-version。

### 本地验证

- `bash -n` 通过 3 个新增 launch 脚本；
- `python3 tests/casa/test_e000_stale_queue.py` 在当前环境通过，但因缺少 `tensordict` 依赖跳过 2 个测试；
- `python3 -m py_compile verl_sql/verl/protocol.py verl_sql/verl/trainer/ppo/ray_trainer.py` 未能作为有效验证：当前系统 Python 为 3.7.3，仓库已有 `f"{...=}"` debug f-string 语法，报错位置在既有代码。

### 主要风险

- `references/E000_stale_impl.md` 的代码路径使用 `stale_iteration > 0`，因此 tau0 脚本不会进入 FIFO stale branch；tau0 仍是 on-policy baseline；
- warmup 阶段的 `continue` 会跳过普通 training metrics / progress update，这与 recipe 一致，但需要人工 run 时确认日志步数是否符合预期；
- behavior log-prob 依赖 launch 脚本中的 `actor_rollout_ref.rollout.calculate_log_probs=True`，人工运行若覆盖该参数会破坏后续 E001/E002 诊断前提。

### Run verification update

`CASA-v1_E000_R001` 已分析，结果为 `accepted`。按人工确认的 E000 完成规则，超过 200 step 即视为跑完；该 run 到达 step 216，可作为 tau=64 stale baseline anchor。seed 缺失仍需作为后续可复现性和多 seed 对比限制记录。

## CCL-001：staleness alignment diagnostic logging, no projection

```text
status: code_changed_waiting_review
linked_experiment: CASA-v1_E001
branch: null
commit: null
review_file: code_reviews/codex_patch_reviews/CCL-001.md
```

### 目的

只增加诊断日志，不改变训练行为，用于检验 CASA 的核心 failure mode：`m_B(u_0)=d_B^{*T}u_0` / alignment 是否能解释 KL spike、ratio tail 或 validation dip。

### 实际改动范围

- 新增 `verl.trainer.ppo.casa_diagnostics`，实现 Huberized K3 potential、token mask mean、ratio tail、clip rate、Omega_B 和 `risk_log1p` 统计；
- 在 actor config 中新增 `use_casa_diagnostics=false`、`casa_drift=huberized_k3`、`casa_apply_projection=false` 和 `casa_drift_clip=5.0`；
- 在 FSDP actor update 中，当且仅当 `use_casa_diagnostics=true` 时读取 behavior `rollout_log_probs` 与 current actor forward `log_prob`；
- 用 `torch.autograd.grad` 计算 Huberized K3 drift gradient 与 lr-scaled actor loss gradient update proxy 的 alignment / `drift_pred_before`，不写入 `.grad`；
- 记录 `casa/huber_k3_drift`、`casa/drift_pred_before`、`casa/alignment`、`casa/ratio_mean`、`casa/ratio_max`、`casa/drift_clip_pos_rate`、`casa/drift_clip_neg_rate`、`casa/omega`、`casa/risk_log1p`，并额外记录 `casa/drift_norm` / `casa/update_norm`；
- 在 E000 stale launch scripts 中暴露 diagnostic flags，默认关闭；
- 新增 `tests/casa/test_casa_diagnostics.py`，检查 Huberized K3 tail gradient sign 和必需统计字段。

### 明确未改

- 未修改 reward、eval、advantage、actor loss 公式或 optimizer step；
- 未实现 CASA projection；`casa_apply_projection=true` 会直接报错；
- 未实现 E002/E003、strict denominator branch、Fisher-derived metric、CASA-k 或 multi-version；
- Megatron actor 未实现 E001 diagnostic；若开启 flag 会显式报错，避免静默缺失日志。

### 主要风险

- behavior log-prob 与 current log-prob 混淆；
- 诊断 backward 改变梯度状态；
- 日志字段命名与 eval schema 不一致；
- 为了日志不小心改变训练行为。
- `casa/drift_pred_before` 当前是 lr-scaled actor loss gradient 的 update proxy，不是 Adam/AdamW post-optimizer exact displacement；E001 只用于 diagnostic，不用于 projection 或安全约束。

---

## CCL-002：CASA-minimal projection implementation

```text
status: planned
linked_experiment: CASA-v1_E002
branch: null
commit: null
review_file: null
```

### 目的

实现 CASA-minimal projection smoke：Huberized K3 drift、post-optimizer proposed delta `u_0`、Euclidean 或 simple diagonal half-space projection、fixed 或 zero budget、strict denominator branch 和基础 projection logs。

### 预计改动范围

- optimizer step 前保存参数；
- 正常 optimizer step 得到 `theta_tmp`；
- 计算 proposed displacement `u_0 = theta_tmp - theta_old`；
- 计算 `d_B^*` 和 `m_B(u_0)=d_B^{*T}u_0`；
- 使用 strict branch：若 `m_B(u_0) <= b_B` 则 `alpha=0`；若 `H_B > eps_H` 才投影；否则 `alpha=0` 并记录 denominator skip；
- 用 `theta_old + u_star` 替换最终参数；
- 记录 `drift_pred_before`、`drift_pred_after`、`denominator_H`、`denominator_skip_rate`、`projection_alpha`、`projection_strength`。

### 主要风险

- update 符号错误；
- AdamW weight decay 与 post-optimizer projection 顺序错误；
- strict branch 被错误实现成 denominator-plus-epsilon 理论公式；
- `d_B^*` 计算污染 actor loss backward；
- projection 后 optimizer state 与参数状态不一致；
- Huberized K3 positive tail gradient sign 错误。

---

## CCL-003：CASA-default layer implementation

```text
status: planned
linked_experiment: CASA-v1_E003
branch: null
commit: null
review_file: null
```

### 目的

实现 CASA-default layer：Huberized K3 drift、sqrt-Fisher-derived diagonal metric、risk-adaptive alignment budget、post-optimizer CASA-layer、strict denominator branch 和完整诊断日志。

### 预计改动范围

- 在 CCL-002 基础上加入 sqrt-Fisher-derived diagonal metric；
- metric source 若为 score-gradient second moment，可称 diagonal Fisher estimate；
- 若使用 actor loss gradient EMA，必须称为 Fisher-like optimizer sensitivity second moment；
- 加入 risk-adaptive alignment budget；
- `Omega_B` 和 `log1p` 可作为 risk modifier / budget controller，但不得改变 drift direction；
- 检查 layer local budget coverage，并记录 `layer_budget_sum` 和 `global_budget`；
- 不实现 CASA-k 或 multi-version active-set。

### 主要风险

- metric source 命名不准确；
- layer local budget 被误写成等价 full global projection；
- risk modifier 被误用成 drift direction；
- projection logs 不足以区分 minimal / default / enhanced；
- throughput regression 过大。
