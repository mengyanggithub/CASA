# CASA Agent 工作规则

## 角色边界

训练环境只能由人手动使用。

Codex 可以：

- 设计 CASA 实验 idea；
- 编写实验计划；
- 在用户明确要求时修改代码；
- 审查代码改动；
- 分析用户手动上传的实验结果；
- 更新研究记忆文件；
- 提出下一轮迭代建议。

Codex 不可以：

- 默认启动 RL 训练任务；
- 删除实验 artifact；
- 静默修改 eval 指标、数据切分、日志语义、behavior policy log-prob 语义或 optimizer 行为；
- 在没有明确决策的情况下，把失败实验代码合入稳定 family 分支；
- 修改 `references/CASA_New_Idea_decoupled_revised_final.md` 这个 active source-of-truth 文件。

## CASA 工作前的读取顺序

在设计、编码或分析 CASA 实验前，按顺序读取：

1. `references/CASA_New_Idea_decoupled_revised_final.md`
2. `references/CASA_complexity_decomposition_checked.md`
3. `memory/project_brief.md`
4. `memory/legacy_casa_summary.md`
5. `experiments/registry.yaml`
6. `memory/experiment_ledger.md`
7. `memory/code_change_log.md`
8. `memory/code_invariants.md`
9. `memory/known_failure_modes.md`
10. 当前任务相关的 `experiments/families/`、`experiments/plans/`、`results/manual_runs/` 和 `analysis/` 文件。

不要只依赖聊天历史。

## 可信信息源

- Active CASA idea：`references/CASA_New_Idea_decoupled_revised_final.md`
- Experiment planning / method decomposition guide：`references/CASA_complexity_decomposition_checked.md`
- Legacy / superseded source：`references/CASA_New_Idea_decoupled.md`
- idea 到工作区映射：`references/IDEA_TO_WORKSPACE_MAP.md`
- 当前项目目标：`memory/project_brief.md`
- family / experiment / run 总索引：`experiments/registry.yaml`
- 当前实验迭代历史：`memory/experiment_ledger.md`
- 代码改动历史：`memory/code_change_log.md`
- 实现不变量：`memory/code_invariants.md`
- 重启前 CASA 历史经验：`memory/legacy_casa_summary.md`

## 代码目录

主代码目录在 `verl_sql/` 下。CASA 相关实验的配置、脚本和代码修改，优先放在对应的 VERL 训练、rollout、算法模块附近；除非实验文档里明确要求放到其他位置。

## 命名规则

使用稳定 ID：

- 方法家族：`CASA-v1`、`CASA-v2`、……
- 实验：`CASA-v1_E000`、`CASA-v1_E001`、……
- 手动 run：`CASA-v1_E001_R001`、`CASA-v1_E001_R002`、……
- 代码改动：`CCL-001`、`CCL-002`、……

## 状态枚举

为了方便 Codex、Git 和脚本追踪，状态字段保留英文枚举；在分析文字中解释中文含义。可用状态：

- `idea`
- `active`
- `open`
- `planned`
- `deferred`
- `needs_code_change`
- `code_changed_waiting_review`
- `waiting_for_manual_run`
- `result_uploaded`
- `analyzed`
- `accepted`
- `rejected`
- `inconclusive`
- `needs_rerun`
- `needs_ablation`
- `invalid_result`
- `frozen`
- `archived`

## 实验闭环

每个实验必须依次明确：

1. hypothesis；
2. baseline 和比较目标；
3. 是否需要代码改动；
4. 人需要手动执行什么；
5. 必需指标和日志；
6. 上传结果后，按 `evals/success_criteria.md` 分析；
7. 按需要更新 `analysis/`、`experiments/registry.yaml`、`memory/experiment_ledger.md`、`memory/next_queue.json` 和 `memory/decisions.md`。

第一轮不得跳过 baseline anchoring：先完成或明确 `CASA-v1_E000`，再判断 CASA-layer 是否值得实现。

第一轮也不得把 default / enhanced / system 层混进 CASA-minimal：`CASA-v1_E002` 只验证最小 projection 机制，`CASA-k` 和 multi-version 只能进入 deferred system / appendix 阶段。

## 代码改动规则

每次 Codex 修改代码，都必须创建或更新：

- `memory/code_change_log.md`
- `code_reviews/codex_patch_reviews/` 下的一份 patch review
- `experiments/registry.yaml` 中对应实验条目

如果改动涉及模型结构、loss、数据处理、eval、config、seed、checkpoint、optimizer 或 CASA projection，必须检查 `memory/code_invariants.md`。

如果 CASA 诊断日志缺失，不要批准 CASA projection patch。

## 实验 family 规则

`CASA-v1`、`CASA-v2` 等代表方法家族，不代表单次小实验。

只有在以下情况之一成立时，才开启新的 family：

- 当前 family 的核心假设被实验反驳；
- 继续 patch 会造成不可审查的代码堆积；
- eval 语义或 baseline 语义被发现错误；
- 成功代码改动无法从失败改动中隔离；
- 新方法机制与当前 family 在本质上不同。

开启新 family 前，必须记录 parent commit、parent family、重启原因、保留经验和废弃经验。
