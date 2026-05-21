# E000 — Stale Rollout 机制实施细节（M2PO-style staleness）

本文档对应 commit `124af4a3 "M2PO style staleness"` 的全部内容，目的是让一个**干净的 verl 仓库**（不含本仓库未推送 commit）按本文步骤照搬即可完整复现 stale rollout 训练能力。

> 范围限定：本文 **只复现 stale 数据队列机制本身**，不包含 CASA-V1 / CASA-V2 / CASA-off-policy 等后续工作。CASA 是建立在本机制之上的额外风险控制层。

---

## 0. 机制说明（先建立心智模型）

**设定**：原始 GRPO 训练循环的每个 step 都是严格 on-policy（rollout 由当前权重生成 → 立刻用于训练）。

**目标**：复用最近 `τ` 步前生成的 rollout 来训练当前策略，模拟 RLHF 系统中 rollout / trainer 异步带来的 staleness，验证算法在 off-policy 偏差下的稳定性。

**实现思路**：在主训练循环里维护一个 FIFO 队列 `stale_data_queue`。

- 每个 step 拿到新 batch 后，**先把它压入队列尾**；
- 若队列长度 `> τ`，**弹出最早的 batch** 用于本 step 训练；否则 `continue` 跳过本 step（仅 rollout 不更新）。

副产物：

1. 队列里堆 `τ` 个 batch 显存/内存压力大 ⇒ 入队前把 6 个 token 张量从 int64 转成 int32，出队时转回 int64。
2. checkpoint 必须能保存 / 恢复整个队列，否则 resume 后队列丢失会导致 staleness 失配。

τ 取值约定（命令行参数 `data.stale_iteration`）：
- `τ = 0`：on-policy baseline（队列长度永远是 1，入队后就立刻弹出）
- `τ = 64`、`τ = 128`：典型 stale 设置

---

## 1. 修改清单总览

干净仓库需修改 / 新建以下文件：

| 文件 | 操作 | 说明 |
|---|---|---|
| `verl/protocol.py` | 修改 | 在 `DataProto` 类里新增 2 个 staticmethod（int32 ↔ int64） |
| `verl/trainer/ppo/ray_trainer.py` | 修改 | 在 `RayPPOTrainer` 中新增队列、save/load 方法、入队/出队逻辑、step 1 强制 ckpt |
| `examples/data_preprocess/math500.py` | 新建 | MATH-500 数据集预处理（评估用，可选） |
| `examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau0.sh` | 新建 | τ=0 launch 脚本 |
| `examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau64.sh` | 新建 | τ=64 launch 脚本 |
| `examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau128.sh` | 新建 | τ=128 launch 脚本 |

**不需要修改 yaml 配置**：`data.stale_iteration` 通过 launch 脚本里 `+data.stale_iteration=...`（OmegaConf 的"新增字段"语法）注入，代码中以 `self.config.data.get('stale_iteration', 0)` 安全读取。

---

## 2. `verl/protocol.py` 修改

### 2.1 锚点定位

在 `DataProto` 类的 `repeat()` 方法和 `to_tensordict()` 方法之间插入 2 个 staticmethod。

定位锚点（已存在的代码片段）：

```python
        return type(self)(
            batch=repeated_batch,
            non_tensor_batch=repeated_non_tensor_batch,
            meta_info=self.meta_info,
        )

    def to_tensordict(self) -> TensorDict:
```

### 2.2 新增代码

在 `meta_info=self.meta_info,` `)` 之后、`def to_tensordict` 之前插入：

```python
    @staticmethod
    def convert_keys_to_int32(dataP):
        """Convert specified tensor keys from int64 to int32 to save memory in stale data queue.

        Args:
            dataP (DataProto): Input DataProto object

        Returns:
            DataProto: Modified DataProto with int32 tensors
        """
        keys = [
            "attention_mask",
            "input_ids",
            "position_ids",
            "prompts",
            "response_mask",
            "responses"
        ]
        for k in keys:
            if k in dataP.batch and isinstance(dataP.batch[k], torch.Tensor) and dataP.batch[k].dtype == torch.int64:
                dataP.batch[k] = dataP.batch[k].to(torch.int32)
        return dataP

    @staticmethod
    def convert_keys_to_int64(dataP):
        """Convert specified tensor keys from int32 back to int64 for training.

        Args:
            dataP (DataProto): Input DataProto object

        Returns:
            DataProto: Modified DataProto with int64 tensors
        """
        keys = [
            "attention_mask",
            "input_ids",
            "position_ids",
            "prompts",
            "response_mask",
            "responses"
        ]
        for k in keys:
            if k in dataP.batch and isinstance(dataP.batch[k], torch.Tensor) and dataP.batch[k].dtype == torch.int32:
                dataP.batch[k] = dataP.batch[k].to(torch.int64)
        return dataP
```

### 2.3 注意事项

- `torch` 已在 `protocol.py` 顶部导入，无需额外 import。
- 6 个 key 的清单是**整个机制的硬约束**：必须与训练时实际使用的 token 张量集合一致。如果你的 rollout pipeline 还有其它 int64 张量（例如 `loss_mask`、`old_log_probs_token_ids` 等），需要同步加入清单，否则它们会以 int64 占用队列内存。
- 函数采用 **in-place 修改 + 返回同一对象**，调用方可以写 `batch = DataProto.convert_keys_to_int32(batch)`。

---

## 3. `verl/trainer/ppo/ray_trainer.py` 修改

共 5 处插入。给出每一处的锚点和插入内容。

### 3.1 [插入点 A] `__init__` 末尾初始化队列

**锚点**（`RayPPOTrainer.__init__` 最后一行）：

```python
        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)
```

在该行**之后**追加：

```python

        # Initialize stale data queue for off-policy training
        self.stale_data_queue = []
```

### 3.2 [插入点 B] 新增 save/load 队列的两个方法

**锚点**（`_save_checkpoint` 方法定义之前最近的 `)`）：

```python
        self.async_rollout_manager = AgentLoopManager(
            config=self.config,
            worker_group=self.actor_rollout_wg,
            rm_resource_pool=rm_resource_pool,
        )

    def _save_checkpoint(self):
```

在 `rm_resource_pool=rm_resource_pool,` `)` 闭合之后、`def _save_checkpoint` 之前插入：

```python

    def _save_stale_data_queue(self, stale_data_queue, local_global_step_folder, prefix="staledata", chunk_size=10):
        """Save stale data queue to disk in chunks.

        Args:
            stale_data_queue (list): List of DataProto batches
            local_global_step_folder (str): Checkpoint folder path
            prefix (str): Subdirectory name for stale data
            chunk_size (int): Number of batches per file

        Returns:
            str: Path to stale data directory
        """
        stale_dir = os.path.join(local_global_step_folder, prefix)
        os.makedirs(stale_dir, exist_ok=True)

        for i in range(0, len(stale_data_queue), chunk_size):
            chunk = stale_data_queue[i:i+chunk_size]
            fname = f"stale_{i//chunk_size:05d}.pt"
            fpath = os.path.join(stale_dir, fname)
            print(f'Saving stale data to {fpath}...')
            torch.save(chunk, fpath)
        return stale_dir

    def _load_stale_data_queue(self, local_global_step_folder, prefix="staledata"):
        """Load stale data queue from disk.

        Args:
            local_global_step_folder (str): Checkpoint folder path
            prefix (str): Subdirectory name for stale data

        Returns:
            list: Loaded stale data queue
        """
        stale_dir = os.path.join(local_global_step_folder, prefix)
        if not os.path.isdir(stale_dir):
            raise FileNotFoundError(f"{stale_dir} not found")

        files = [f for f in os.listdir(stale_dir) if f.startswith("stale_") and f.endswith(".pt")]
        files = sorted(files)
        print(f'Loading stale data from {files}...')

        full_list = []
        for fname in files:
            print(f'Loading stale data from {fname}...')
            fpath = os.path.join(stale_dir, fname)
            chunk = torch.load(fpath, weights_only=False)
            full_list.extend(chunk)
        return full_list
```

设计说明：

- `chunk_size=10` 按 10 个 batch 一组存为 `stale_00000.pt / stale_00001.pt / ...`。τ=64 ⇒ 7 个文件。这样做的原因是单文件 torch.save 对 `τ × train_batch_size × seq_len` 的张量集有时会因 pickle 协议或 NFS 写入问题失败，分片更稳。
- 加载时按文件名升序排序保证 FIFO 顺序不被打乱。

### 3.3 [插入点 C] `_save_checkpoint` 中插入保存逻辑

**锚点**（`_save_checkpoint` 方法开头）：

```python
    def _save_checkpoint(self):
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )

        print(f"local_global_step_folder: {local_global_step_folder}")
```

在 `local_global_step_folder = ...` `)` 闭合之后、`print(f"local_global_step_folder: ...")` 之前插入：

```python

        # Save stale data queue if stale iteration is enabled
        if self.config.data.get('stale_iteration', 0) > 0:
            self._save_stale_data_queue(self.stale_data_queue, local_global_step_folder)
```

### 3.4 [插入点 D] `_load_checkpoint` 中插入加载逻辑

**锚点**（actor / critic 加载之后、dataloader 加载之前）：

```python
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
```

在 critic 加载的 `)` 闭合之后、`# load dataloader,` 注释之前插入：

```python

        # Load stale data queue if stale iteration is enabled
        if self.config.data.get('stale_iteration', 0) > 0:
            stale_data_queue_local_dir = os.path.join(global_step_folder, 'staledata')
            if os.path.exists(stale_data_queue_local_dir):
                print(f'Loading stale data from {stale_data_queue_local_dir}...')
                self.stale_data_queue = self._load_stale_data_queue(global_step_folder)
                print(f'Loaded stale data queue: {len(self.stale_data_queue)}')
            else:
                # Fallback to old format (single file)
                stale_data_queue_local_path = os.path.join(global_step_folder, 'stale_data_queue.pt')
                print(f'Warning: No stale data queue found at {stale_data_queue_local_dir}, try loading from {stale_data_queue_local_path}...')
                if os.path.exists(stale_data_queue_local_path):
                    self.stale_data_queue = torch.load(stale_data_queue_local_path, weights_only=False)
                    print(f'Loaded stale data queue: {len(self.stale_data_queue)}')
                else:
                    print(f'Warning: No stale data queue found at {stale_data_queue_local_path}, set stale data queue = []')
                    self.stale_data_queue = []
```

**fallback 分支说明**：早期版本（开发阶段）把整个队列存成单个 `stale_data_queue.pt`。生产 ckpt 用的是 chunked `staledata/` 目录格式。fallback 仅为兼容旧 ckpt，干净仓库可以保留这段代码（便宜、不引入风险），也可以删掉只保留 `staledata/` 路径。

### 3.5 [插入点 E] `fit()` 主循环中插入入队 / 出队逻辑

**锚点**（`fit()` 中 reward 计算之前的 batch 准备段）：

```python
                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()

                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
```

在 `batch.meta_info["global_token_num"] = ...` 行之后、`with marked_timer("reward", ...)` 之前插入：

```python

                    # Stale data queue mechanism for off-policy training
                    if self.config.data.get('stale_iteration', 0) > 0:
                        print('Append to stale data queue, convert to int32 to save memory...')
                        batch = DataProto.convert_keys_to_int32(batch)  # convert to int32 to save memory
                        self.stale_data_queue.append(batch)
                        if len(self.stale_data_queue) > self.config.data.get('stale_iteration', 0):
                            batch = self.stale_data_queue.pop(0)
                            print('Fetch stale data from queue, convert to int64 for training...')
                            batch = DataProto.convert_keys_to_int64(batch)  # convert to int64 for training
                            print(f'stale_data_queue size: {len(self.stale_data_queue)}')
                        else:
                            print(f'stale_data_queue size {len(self.stale_data_queue)} <= {self.config.data.get("stale_iteration", 0)}, continue')
                            if len(self.stale_data_queue) % 20 == 0 and self.config.trainer.save_freq > 0:
                                print(f'save stale data at {len(self.stale_data_queue)}')
                                self._save_checkpoint()
                            continue
```

**关键语义**（务必理解）：

1. `> stale_iteration` 而非 `>= stale_iteration`：意味着队列中**始终保留 τ 个 batch**，弹出的是第 `τ+1` 个最早 batch。τ=0 时 `len > 0` ⇒ 入队后立刻弹出，等价 on-policy。
2. `continue` 跳过该 step 的所有训练（reward 计算、advantage、optimizer step 全跳），仅记录入队事件。这意味着**前 τ 步只 rollout 不更新**，是 stale warmup 阶段。
3. 每凑够 20 个 batch 就触发一次 `_save_checkpoint`：**这是为了避免 warmup 阶段（τ 很大时可能要跑几十步才开始训练）一旦 OOM 或抢占就丢掉队列**。`% 20 == 0` 是基于经验取的步长。
4. `DataProto` 必须在 `ray_trainer.py` 顶部已 import；如果没有，需要加 `from verl.protocol import DataProto`（绝大多数情况下已经导入，先 grep 确认）。

### 3.6 [插入点 F] step 1 强制存 ckpt（保护 stale queue 初始内容）

**锚点**（`fit()` 主循环里既有的 save_checkpoint 块之后）：

```python
                if self.config.trainer.save_freq > 0 and (
                    is_last_step or self.global_steps % self.config.trainer.save_freq == 0 or esi_close_to_expiration
                ):
                    if esi_close_to_expiration:
                        print("Force saving checkpoint: ESI instance expiration approaching.")
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()

                with marked_timer("stop_profile", timing_raw):
```

在已有 `self._save_checkpoint()` 调用块之后、`with marked_timer("stop_profile", ...)` 之前插入：

```python

                # If stale is set, save the ckpt at step 1 to save the stale data queue
                if self.config.data.get('stale_iteration', 0) > 10 and self.global_steps == 1 and self.config.trainer.save_freq > 0:
                    print("start save checkpoint for stale data...")
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        self._save_checkpoint()
```

**为什么阈值是 `> 10` 而不是 `> 0`**：τ 很小时（例如 τ=0/4），warmup 阶段几个 step 就过了，没必要为了保护队列在 step 1 多存一次 ckpt。τ 较大（>10）时第一次"正常"的 step 1 触发的 ckpt 保护价值更高。

---

## 4. Launch 脚本

### 4.1 `examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau0.sh`

```bash
#!/usr/bin/env bash
set -x

# GRPO + Stale experiment: tau=0 (on-policy baseline)

TAU=0

MODEL_PATH=${MODEL_PATH:-/mnt/bn/sophon-exp-hl/exp/yangmeng/models/Qwen2.5-Math-7B}
DATA_DIR=${DATA_DIR:-/mnt/bn/sophon-exp-hl/exp/yangmeng/RL-code/verl_sql/data}

train_files="['${DATA_DIR}/gsm8k/train.parquet']"
val_files="['${DATA_DIR}/math500/test.parquet']"

# Training hyperparameters
n_resp_per_prompt=${N_RESP_PER_PROMPT:-8}
temperature=${TEMPERATURE:-1.0}
top_p=${TOP_P:-1.0}
top_k=${TOP_K:--1}

max_prompt_length=${MAX_PROMPT_LENGTH:-1024}
max_response_length=${MAX_RESPONSE_LENGTH:-2048}

n_gpus=${N_GPUS:-8}
lr=${LR:-5e-7}
train_batch_size=${TRAIN_BATCH_SIZE:-1024}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-256}
ppo_micro_batch_size=${PPO_MICRO_BATCH_SIZE:-16}

total_epochs=${TOTAL_EPOCHS:-30}
test_freq=${TEST_FREQ:-5}
save_freq=${SAVE_FREQ:-10}

project_name=${PROJECT_NAME:-verl_grpo_stale_gsm8k_math500}
exp_name=${EXP_NAME:-qwen2_5_math_7b_stale_tau${TAU}}
ckpts_dir=${CKPTS_DIR:-checkpoints/${project_name}/${exp_name}}

LOGGER=${LOGGER:-'["console","wandb"]'}

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="$train_files" \
    data.val_files="$val_files" \
    data.train_batch_size=${train_batch_size} \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.truncation='left' \
    +data.stale_iteration=${TAU} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.actor.optim.lr=${lr} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=${ppo_micro_batch_size} \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=${ppo_micro_batch_size} \
    actor_rollout_ref.rollout.tensor_model_parallel_size=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k=${top_k} \
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=${ppo_micro_batch_size} \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    reward_model.reward_manager=dapo \
    trainer.critic_warmup=0 \
    trainer.logger=${LOGGER} \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${exp_name} \
    trainer.default_local_dir=${ckpts_dir} \
    trainer.n_gpus_per_node=${n_gpus} \
    trainer.nnodes=1 \
    trainer.save_freq=${save_freq} \
    trainer.test_freq=${test_freq} \
    trainer.total_epochs=${total_epochs} \
    $@
```

### 4.2 `examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau64.sh`

与 4.1 完全相同，仅修改两处：

- `TAU=0` → `TAU=64`
- `total_epochs=${TOTAL_EPOCHS:-30}` → `total_epochs=${TOTAL_EPOCHS:-40}`（τ=64 需要更多 epoch 走完 warmup + 训练）
- 注释 `# GRPO + Stale experiment: tau=0 (on-policy baseline)` → `# GRPO + Stale experiment: tau=64`
- 命令行参数仍使用 `+data.stale_iteration=${TAU}`

### 4.3 `examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau128.sh`

与 4.1 同，差异：

- `TAU=0` → `TAU=128`
- `total_epochs=${TOTAL_EPOCHS:-30}` → `total_epochs=${TOTAL_EPOCHS:-10}`
- 注释相应修改
- 命令行 `+data.stale_iteration=${TAU}` → `data.stale_iteration=${TAU}`（**注意：tau128 脚本里没有前导 `+`**）

> **`+data.stale_iteration` vs `data.stale_iteration` 的区别**：OmegaConf 的 `+key=val` 语法表示"如果 key 不存在则新增"，`key=val` 表示"覆盖既有 key"。由于代码中用的是 `self.config.data.get('stale_iteration', 0)`，且默认 `data.yaml` 里没有 `stale_iteration` 字段，**正确语法是 `+data.stale_iteration=${TAU}`**。tau128 脚本里写成 `data.stale_iteration` 是历史遗留——只在 yaml 已有该字段时才不报错。**复现时建议三个脚本统一使用 `+data.stale_iteration=${TAU}`**。

---

## 5. （可选）`examples/data_preprocess/math500.py`

如果还没有 MATH-500 验证集，需要新建该文件。它只是数据预处理脚本，**与 stale 机制无依赖关系**。完整内容见原 commit；此处省略以保持文档聚焦。

运行方式：

```bash
python3 examples/data_preprocess/math500.py --local_save_dir <data_dir>/math500
```

---

## 6. 验证步骤（实施完成后必跑）

### 6.1 静态验证（5 分钟）

```bash
# 1. 检查 protocol.py 的两个新方法存在
grep -n "convert_keys_to_int32\|convert_keys_to_int64" verl/protocol.py
# 期望：4 行（每个方法的 def 行 + 调用提示）

# 2. 检查 ray_trainer.py 的所有 stale 相关代码
grep -n "stale_data_queue\|stale_iteration\|_save_stale_data_queue\|_load_stale_data_queue\|staledata" \
    verl/trainer/ppo/ray_trainer.py
# 期望：约 20+ 行匹配

# 3. 语法检查
python -c "from verl.protocol import DataProto; print(DataProto.convert_keys_to_int32, DataProto.convert_keys_to_int64)"
python -c "from verl.trainer.ppo.ray_trainer import RayPPOTrainer; print(hasattr(RayPPOTrainer, '_save_stale_data_queue'))"
```

### 6.2 单元级验证（最小化跑通）

写一个最小测试确认队列入队 / 出队 + dtype 转换正确：

```python
import torch
from verl.protocol import DataProto
from tensordict import TensorDict

# 构造一个最小 batch
b = TensorDict({
    "input_ids": torch.zeros(2, 8, dtype=torch.int64),
    "attention_mask": torch.ones(2, 8, dtype=torch.int64),
    "responses": torch.zeros(2, 4, dtype=torch.int64),
}, batch_size=[2])
dp = DataProto(batch=b)

# int32 转换
dp32 = DataProto.convert_keys_to_int32(dp)
assert dp32.batch["input_ids"].dtype == torch.int32
assert dp32.batch["attention_mask"].dtype == torch.int32
assert dp32.batch["responses"].dtype == torch.int32
print("int32 OK")

# int64 转换
dp64 = DataProto.convert_keys_to_int64(dp32)
assert dp64.batch["input_ids"].dtype == torch.int64
print("int64 OK")
```

### 6.3 端到端验证（τ=0，最快）

```bash
bash examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau0.sh \
     SAVE_FREQ=5 TOTAL_EPOCHS=1
```

成功标准（在日志中应观察到）：

1. 每个 step 出现 `Append to stale data queue, convert to int32 to save memory...` 和 `Fetch stale data from queue, convert to int64 for training...`（τ=0 时入队即出队）。
2. 第一次 save_checkpoint 时输出 `Saving stale data to .../staledata/stale_00000.pt...`。
3. ckpt 目录结构：
   ```
   checkpoints/<project>/<exp>/global_step_5/
       ├── actor/
       ├── data.pt
       └── staledata/
           └── stale_00000.pt
   ```
4. resume 测试：`kill` 后重新启动同一脚本 → 日志出现 `Loading stale data from .../staledata...` 和 `Loaded stale data queue: 1`。

### 6.4 τ=64 端到端验证

```bash
bash examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau64.sh
```

成功标准：

1. **前 64 个 step 必须输出 `stale_data_queue size N <= 64, continue`**（N=1..64），且**没有** reward / advantage / actor update 相关日志。
2. step 1（warmup 中段）应触发一次额外 ckpt（来自 [插入点 F] 的 step==1 强制 save 逻辑）。
3. 第 65 个 step 起开始正常训练，每个 step 同时出现入队和出队日志，`stale_data_queue size: 64` 保持稳定。
4. ckpt 目录里 `staledata/` 下应有 7 个文件（`stale_00000.pt` 到 `stale_00006.pt`），共 64 个 batch（前 6 个文件各 10 个 + 最后 1 个文件 4 个）。

---

## 7. 易错点和踩坑提示

| 现象 | 原因 | 修复 |
|---|---|---|
| `KeyError: 'stale_iteration'` | launch 脚本用了 `data.stale_iteration=` 而非 `+data.stale_iteration=`，且 yaml 里无此字段 | 加 `+` 前缀 |
| τ>0 时训练第一步就走 reward 计算 | `> stale_iteration` 写成 `>= stale_iteration` | 严格用 `>` |
| resume 后 staleness 不对（队列空了） | ckpt 缺 `staledata/` 目录，可能是首次 ckpt 触发在 warmup 完成前但 [插入点 C] 没生效 | 确认 [插入点 C] 已添加；确认 `stale_iteration` 配置项被正确读取（加 print 调试） |
| OOM in `torch.save(chunk, fpath)` | `chunk_size=10` 对超长序列还是太大 | 减小 chunk_size，或在保存前再压缩 dtype |
| `continue` 之后 metrics / wandb 步数不对 | warmup 阶段确实没产生训练 metrics，wandb 上看到的"前 τ 步无曲线"是预期行为 | 不是 bug；可在 warmup 阶段单独 log `stale_warmup/queue_size` 区分 |
| τ=0 与不加 stale_iteration 行为不一致 | `> 0` 判定 τ=0 时整个 stale 分支不执行，等价于完全跳过 stale 机制 | 这是设计；如需"τ=0 走 stale 路径但等价 on-policy" 需把判定改成 `>= 0` 并去掉 warmup 跳过 |

---

## 8. 该机制不涉及的内容（明确边界）

- **不修改** `dp_actor.py`、`megatron_actor.py`、loss 计算、advantage 估计 ⇒ stale batch 走的是和 on-policy 完全相同的 GRPO loss 路径，**没有 importance ratio 修正**。
- **不修改** rollout worker、vllm engine ⇒ rollout 仍由当前权重生成，"stale" 仅指**消费端延迟使用**。
- **不修改** ref policy 计算 ⇒ KL 仍是 ref vs current，与队列里的 batch 是哪一步生成的无关。

如需对 stale rollout 做 off-policy 偏差修正，请参考 commit `bba276c5 "CASA_v1_offpolicy"`，其在本机制之上叠加了基于 K3-KL 和 geometric importance ratio 的参数级 trust-region mask。

---

## 9. 复现 checklist

完成实施后逐项打钩：

- [ ] `verl/protocol.py` 中 `DataProto.convert_keys_to_int32` 和 `convert_keys_to_int64` 已添加
- [ ] `verl/trainer/ppo/ray_trainer.py` 6 个插入点（A/B/C/D/E/F）全部就位
- [ ] 3 个 launch 脚本（tau0 / tau64 / tau128）已创建并 `chmod +x`
- [ ] 静态验证 6.1 全部通过
- [ ] τ=0 跑通（6.3）
- [ ] τ=64 跑通且 warmup 行为符合预期（6.4）
- [ ] τ=64 中途 kill 再 resume，队列正确恢复
