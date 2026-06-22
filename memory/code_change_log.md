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

当前没有有效 run 验证 `CCL-000`。先前登记的 `CASA-v1_E000_R001` 因用户确认跑错，已不再作为 tau=64 stale baseline anchor；E000 需要重新登记或重跑有效 baseline。原始 `verl_sql/log*` 日志 artifact 不应删除。

## CCL-001：staleness alignment diagnostic logging, no projection

```text
status: accepted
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
status: accepted
linked_experiment: CASA-v1_E002
branch: null
commit: null
review_file: code_reviews/codex_patch_reviews/CCL-002.md
```

### 目的

实现 CASA-minimal projection smoke：Huberized K3 drift、post-optimizer proposed delta `u_0`、Euclidean 或 simple diagonal half-space projection、fixed 或 zero budget、strict denominator branch 和基础 projection logs。

### 实际改动范围

- 在 FSDP actor update 中新增 `use_casa` master switch；只有 `use_casa=true` 且 `casa_apply_projection=true` 时才改变参数 update；
- 保留 E001 diagnostic-only 路径；`use_casa_diagnostics=true` 且 projection 关闭时仍只记录 Huberized K3 / alignment proxy，不改变 optimizer step；
- projection 路径使用 rollout-time `rollout_log_probs` 作为 behavior log-prob、当前 actor forward `log_prob` 作为 current log-prob，并用相同 `response_mask` 计算 Huberized K3 drift；
- drift backward 使用 `torch.autograd.grad`，立即 detach/clone 到独立 `d_B^*` buffer，不写入 `.grad`，不进入 Adam/AdamW moment update；
- 每个 minibatch 在 optimizer step 前保存 `theta_old`，正常 `_optimizer_step()` 后用真实 post-optimizer displacement `u_0 = theta_tmp - theta_old` 计算 `m_B(u_0)`；
- 使用 Euclidean CASA-minimal strict branch：若 `m_B(u_0) <= b_B` 则 `alpha=0`；若 `H_B > eps_H` 才投影；非有限输入或 denominator 不足时 `alpha=0` 并记录 skip；
- 用 `theta_old + u_star` 回写最终参数，保留 optimizer state 已经由同一次 actor loss gradient 更新后的状态；
- 记录 `casa/drift_pred_before`、`casa/drift_pred_after`、`casa/denominator_H`、`casa/denominator_skip_rate`、`casa/projection_alpha`、`casa/projection_rate`、`casa/projection_strength`、`casa/update_norm`、`casa/drift_norm` 和 `casa/alignment`；
- 在 actor config 和 tau0/tau64/tau128 launch scripts 中暴露 E002 flags，默认全部保持 baseline-safe：`use_casa=false`、`casa_apply_projection=false`；
- 新增 E002 专用手动训练入口 `run_qwen2_5_math_7b_grpo_gsm8k_math500_casa_minimal_tau64.sh`，默认设置 `USE_CASA=true`、`CASA_APPLY_PROJECTION=true`、`CASA_MODE=minimal`、`CASA_BUDGET=0.0`，并委托已审查的 tau64 脚本；
- 新增 `tests/casa/test_casa_projection.py`，覆盖 projection off baseline invariance、alpha=0 no-op、约束违反时 before/after/budget sanity、NaN/Inf skip 和 risk detached。

### 明确未改

- 未修改 reward、advantage、eval、数据 pipeline、prompt template、response mask 构造或 rollout correction 语义；
- 未实现 E003 default layer、sqrt-Fisher-derived metric、risk-adaptive budget、CASA-layer、Omega/log1p budget controller、CASA-k、multi-version 或 active-set QP；
- Megatron actor 仍不支持 CASA diagnostics/projection，开启时显式报错，避免静默缺失日志。

### 本地验证

- `python3 verl_sql/tests/casa/test_casa_projection.py` 通过；
- `python3 verl_sql/tests/casa/test_casa_diagnostics.py` 通过；
- `python3 -m py_compile verl_sql/verl/trainer/ppo/casa_diagnostics.py verl_sql/verl/workers/actor/dp_actor.py verl_sql/verl/workers/actor/megatron_actor.py verl_sql/verl/workers/config/actor.py` 通过；
- `bash -n` 通过 3 个 stale launch scripts 和 E002 CASA-minimal wrapper；
- 未启动训练。

### 主要风险

- E002 使用 full-minibatch Euclidean projection，不是 E003 default layer；如果后续论文主方法需要 layer-wise/Fisher-derived metric，必须通过 CCL-003 单独实现和审查；
- projection path 需要额外 drift backward，人工 run 必须记录 throughput / wall-clock regression；
- 如果人工运行时没有保留 `actor_rollout_ref.rollout.calculate_log_probs=True`，projection 会 fail fast，不能产生有效 E002 run；
- baseline 行为依赖 `use_casa=false` 默认保持不变；人工 run 若设置 `USE_CASA=true` 且 `CASA_APPLY_PROJECTION=true`，才进入 projection。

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

---

## CCL-004：manual run launch-script provenance tracking

```text
status: accepted
linked_experiment: CASA-v1_E000
branch: null
commit: null
review_file: code_reviews/codex_patch_reviews/CCL-004.md
```

### 目的

记录实验 / run ID 与人工训练启动脚本的关系，避免 raw log、wandb run、checkpoint 能对应到 run，但缺少实际 launch script provenance。

### 实际改动范围

- 新增 `experiments/launch_scripts.yaml`，记录 CASA-v1 各实验的 canonical launch scripts 和已分析 run 的实际 launch script；
- 扩展 `.agents/skills/casa-manual-run-packager/scripts/package_manual_run.py`，支持 `--launch-script`、`--launch-script-map` 和 `--no-update-launch-script-map`；
- 当提供 `--launch-script` 时，packager 会在 `metrics.json`、`artifact_paths.md`、`notes.md` 中记录脚本路径，并默认更新 `experiments/launch_scripts.yaml`；
- 更新 `.agents/skills/casa-manual-run-packager/SKILL.md`、`evals/metrics_schema.md` 和 `results/manual_runs/README.md`，把 launch script 作为 manual run provenance 字段；
- 回填 `CASA-v1_E000_R002` 与 `CASA-v1_E002_R002` 的 `metrics.json` / `artifact_paths.md` / registry run entry。

### 明确未改

- 未修改训练代码、optimizer、loss、reward、eval、数据切分、behavior policy log-prob 语义或 CASA projection 逻辑；
- 未复制、删除或移动 raw log、wandb、checkpoint artifact；
- 未启动训练。

### 本地验证

- `python3 .agents/skills/casa-manual-run-packager/scripts/package_manual_run.py --help` 通过，新参数可见；
- `python3 .agents/skills/casa-manual-run-packager/scripts/package_manual_run.py ... --launch-script ... --dry-run` 通过，dry-run 预览包含 `launch_script` 和 `launch_script_map`；
- `compile(open(package_manual_run.py).read(), ..., "exec")` 通过；`python3 -m py_compile` 因当前环境尝试写只读 `__pycache__` 失败，非语法错误；
- `experiments/registry.yaml`、`experiments/launch_scripts.yaml` 可被 `yaml.safe_load` 解析；
- `results/manual_runs/CASA-v1_E000_R002/metrics.json`、`results/manual_runs/CASA-v1_E002_R002/metrics.json`、`memory/next_queue.json` 可被 `json.load` 解析。

### 主要风险

- 人工 run 如果忘记传 `--launch-script`，历史映射仍会缺失；packager 已在 notes 里保留 TODO，并支持后续补录；
- `canonical_scripts` 按脚本名中的 `tauN` 自动推断 key；复杂 wrapper 或额外 override 仍需要在 run notes 中说明；
- launch script map 记录的是路径引用，不冻结脚本内容；需要完全复现实验时仍应结合 commit / artifact / notes。

---

## CCL-005：E002 control / budget ablation launch wrappers

```text
status: accepted
linked_experiment: CASA-v1_E002
branch: null
commit: null
review_file: code_reviews/codex_patch_reviews/CCL-005.md
```

### 目的

为 E002_R003 / E002_R004 提供可直接人工运行的 tau=16 launch wrappers，先验证 E002_R002 的失败是否来自 projection 本身，再测试 nonzero budget 是否能避免 zero-budget collapse。

### 实际改动范围

- 新增 `run_qwen2_5_math_7b_grpo_gsm8k_math500_e002_projection_off_tau16.sh`：显式设置 `USE_CASA=false`、`CASA_APPLY_PROJECTION=false`、`USE_CASA_DIAGNOSTICS=false`，作为同代码路径的 projection-off control；
- 新增 `run_qwen2_5_math_7b_grpo_gsm8k_math500_casa_minimal_budget005_tau16.sh`：设置 `USE_CASA=true`、`CASA_APPLY_PROJECTION=true`、`CASA_BUDGET=0.05`，作为 first nonzero-budget CASA-minimal ablation；
- 修正 tau16 stale launch script 顶部注释中的 tau typo；
- 更新 `experiments/launch_scripts.yaml` 和 `experiments/registry.yaml`，登记 CCL-005 和两个 planned launch wrappers。

### 明确未改

- 未修改 actor loss、optimizer、reward、eval、数据切分、behavior log-prob 语义或 CASA projection 数学；
- 未启动训练；
- 未进入 E003/default/enhanced/system 层。

### 本地验证

- `bash -n` 通过两个新增 wrappers 和 tau16 stale script；
- `experiments/registry.yaml`、`experiments/launch_scripts.yaml` 可被 `yaml.safe_load` 解析；
- `git diff --check` 通过本次变更文件。

### 主要风险

- R003 只验证 projection-off control；如果它也 collapse，说明问题可能来自同 commit / launch /环境，而不是 projection budget；
- R004 的 `0.05` 是根据 E002_R002 早期 healthy window 的 `drift_pred_before` p90 近似选择，不保证一次命中；
- 两个脚本都仍是 single-seed tau=16，不足以形成 paper-level accepted 结论。

---

## CCL-006：E001 tau64 diagnostic-only launch wrapper

```text
status: accepted
linked_experiment: CASA-v1_E001
branch: null
commit: null
review_file: code_reviews/codex_patch_reviews/CCL-006.md
```

### 目的

提供一个可手动运行的 E001-style kill-test 入口：在 tau=64 下只启用 Huberized K3 stale-drift alignment diagnostics，不启用 CASA projection，不改变 actor update，用于判断 `m_B(u_0)` / alignment 是否能解释高 staleness 下的 KL spike、ratio tail 或 validation dip。

### 实际改动范围

- 新增 `run_qwen2_5_math_7b_grpo_gsm8k_math500_e001_diagnostic_tau64.sh`；
- wrapper 显式设置 `USE_CASA=false`、`USE_CASA_DIAGNOSTICS=true`、`CASA_APPLY_PROJECTION=false`、`CALCULATE_LOG_PROBS=True`；
- wrapper 委托已存在的 `run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau64.sh`，保留 tau=64 stale queue、GSM8K/MATH-500、GRPO 和现有 batch / eval 口径；
- 更新 `experiments/launch_scripts.yaml` 和 `experiments/registry.yaml`，登记该 diagnostic-only script 与 `CCL-006`。

### 明确未改

- 未修改训练代码、actor loss、optimizer、reward、eval、数据切分、behavior log-prob 语义或 CASA projection 数学；
- 未启用 `use_casa` 或 `casa_apply_projection`；
- 未启动训练；
- 未进入 E003/default/enhanced/system 层。

### 本地验证

- `bash -n` 通过新增 wrapper；
- `experiments/registry.yaml` 和 `experiments/launch_scripts.yaml` 可被 `yaml.safe_load` 解析。

### 主要风险

- diagnostic-only 路径仍会增加额外指标计算成本；人工 run 需要记录 throughput / wall-clock；
- 单 seed tau=64 只能作为 kill-test / premise check，不能作为 accepted 结论；
- 如果 tau=64 baseline 本身没有明显 instability，E001 可能只能得到 `inconclusive`，不应据此继续写 projection 代码。

---

## CCL-007：E000/E001 high-staleness revalidation launch wrappers

```text
status: accepted
linked_experiment: CASA-v1_E000 / CASA-v1_E001
branch: null
commit: null
review_file: code_reviews/codex_patch_reviews/CCL-007.md
```

### 目的

在用户明确说明资源不缺后，补齐可手动执行的 revalidation 入口：

- E000 纯 baseline：tau=64、tau=128；
- E001 diagnostic-only：tau=16、tau=64、tau=128。

目标是先建立高 staleness baseline，再判断 `m_B(u_0)` / alignment 是否能预测 KL spike、ratio tail、response clip 或 validation dip。该改动只补 launch wrappers，不启动训练，不重新启用 CASA-v1 projection。

### 实际改动范围

- 新增 `run_qwen2_5_math_7b_grpo_gsm8k_math500_e000_baseline_tau64.sh`；
- 新增 `run_qwen2_5_math_7b_grpo_gsm8k_math500_e000_baseline_tau128.sh`；
- 新增 `run_qwen2_5_math_7b_grpo_gsm8k_math500_e001_diagnostic_tau16.sh`；
- 加固 `run_qwen2_5_math_7b_grpo_gsm8k_math500_e001_diagnostic_tau64.sh` 的关键开关，防止继承外部环境误开 projection 或关闭 diagnostics；
- 新增 `run_qwen2_5_math_7b_grpo_gsm8k_math500_e001_diagnostic_tau128.sh`；
- 更新 `experiments/launch_scripts.yaml`，登记 E000 revalidation 和 E001 diagnostic canonical entries；
- 更新 `experiments/registry.yaml`，登记 `CCL-007`。
- 更新 `memory/next_queue.json` 和 `memory/decisions.md`，记录 D012：资源恢复后只准备手动 revalidation，不启动训练、不进入 projection/default layer。

### 明确未改

- 未修改训练 Python、actor loss、optimizer、reward、eval、数据切分、behavior log-prob 语义或 CASA projection 数学；
- E000 wrappers 设置 `USE_CASA=false`、`USE_CASA_DIAGNOSTICS=false`、`CASA_APPLY_PROJECTION=false`；
- E001 wrappers 设置 `USE_CASA=false`、`USE_CASA_DIAGNOSTICS=true`、`CASA_APPLY_PROJECTION=false`；
- 上述关键开关、canonical diagnostic 参数、model/data/project/experiment/checkpoint 路径、采样参数、batch size、学习率、eval/save cadence 和 logger 均强制覆盖外部环境变量，避免人工 shell 中残留 `USE_CASA=true`、`CASA_APPLY_PROJECTION=true`、非 canonical `CASA_DRIFT` / `CASA_DRIFT_CLIP`、旧 `EXP_NAME`、旧 `CKPTS_DIR`、旧 batch/temperature/LR 设置导致跑错；
- 未进入 E003/default/enhanced/system 层；
- 未启动训练。

### 本地验证

- `bash -n` 通过全部新增 wrappers；
- `experiments/registry.yaml` 和 `experiments/launch_scripts.yaml` 可被 `yaml.safe_load` 解析；
- `git diff --check` 通过。

### 主要风险

- tau128 base script 原始默认 `DATA_DIR` 与 tau16/tau64 不一致，wrapper 已显式覆盖为 `/mnt/bn/sophon-exp-hl/exp/yangmeng/data`，人工运行如覆盖 `DATA_DIR` 需保持 train/eval 数据一致；
- diagnostic-only 路径有额外计算成本，应和纯 baseline 分开比较 throughput / wall-clock；
- 即使资源充足，也不要在 E001 premise 过关前继续写 E003/default projection。
