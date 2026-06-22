# CASA-v1 Codebase Entrypoints

Date: 2026-05-21

Scope: codebase map only. No training code was modified and no training was run.

Primary code root:

```text
verl_sql/
```

CASA-v1 implementation order remains:

```text
E000 -> E001 -> E002 -> E003
```

Do not skip baseline anchoring. Do not put CASA-k, multi-version, or enhanced/system components into E002/E003.

---

## 0. Current Findings

The active `verl_sql/` codebase does not currently contain the E000 stale queue implementation.

Checked strings:

```text
stale_iteration
stale_data_queue
staledata
convert_keys_to_int32
convert_keys_to_int64
```

No matches were found under `verl_sql/verl` or `verl_sql/examples`.

`references/E000_stale_impl.md` is therefore a stale-mechanism implementation recipe for the next code patch, not code already present in `verl_sql/`.

Important consequence: `CASA-v1_E000` cannot produce a tau=64 stale baseline until the stale queue code and launch/config path are implemented or another already-valid stale baseline artifact is provided by the user.

---

## 1. Train Entrypoint

Primary train entrypoint:

```text
verl_sql/verl/trainer/main_ppo.py
```

Relevant anchors:

```text
verl_sql/verl/trainer/main_ppo.py:35
  @hydra.main(config_path="config", config_name="ppo_trainer", version_base=None)

verl_sql/verl/trainer/main_ppo.py:46
  run_ppo(config)

verl_sql/verl/trainer/main_ppo.py:94
  TaskRunner Ray actor

verl_sql/verl/trainer/main_ppo.py:294-317
  create train/val datasets, instantiate RayPPOTrainer, init workers, trainer.fit()
```

The normal GRPO/PPO launch scripts call:

```text
python3 -m verl.trainer.main_ppo
```

Example:

```text
verl_sql/examples/grpo_trainer/run_qwen2-7b_math.sh:12
```

Megatron examples use the same module with a different Hydra config:

```text
verl_sql/examples/ppo_trainer/run_qwen2-7b_math_gsm8k_megatron.sh:13
  python3 -m verl.trainer.main_ppo --config-path=./config --config-name='ppo_megatron_trainer'
```

Primary training loop:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py:921
  RayPPOTrainer.fit()
```

Main flow inside `fit()`:

```text
batch_dict -> DataProto
_get_gen_batch()
actor_rollout_wg.generate_sequences()
batch.repeat(...)
batch.union(gen_batch_output)
compute_response_mask()
_balance_batch()
reward / old_log_prob / ref / values / advantage
critic update
actor update
validation / checkpoint / logger.log()
```

Relevant anchors:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py:985
  DataProto.from_single_dict(batch_dict)

verl_sql/verl/trainer/ppo/ray_trainer.py:992-1005
  build generation batch and generate sequences

verl_sql/verl/trainer/ppo/ray_trainer.py:1031-1035
  merge rollout output and compute response_mask

verl_sql/verl/trainer/ppo/ray_trainer.py:1041-1045
  balance batch and compute global_token_num

verl_sql/verl/trainer/ppo/ray_trainer.py:1047-1124
  reward, old_log_probs, ref_log_prob, values, advantages

verl_sql/verl/trainer/ppo/ray_trainer.py:1136-1140
  actor update RPC

verl_sql/verl/trainer/ppo/ray_trainer.py:1215
  logger.log(data=metrics, step=self.global_steps)
```

---

## 2. Eval Entrypoint

There are two eval paths.

### Online validation during training

Primary path:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py:518
  RayPPOTrainer._validate()
```

Relevant anchors:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py:530-541
  build validation DataProto and repeat for val n

verl_sql/verl/trainer/ppo/ray_trainer.py:559-580
  validation rollout generation

verl_sql/verl/trainer/ppo/ray_trainer.py:592-599
  union validation generations and call val_reward_fn

verl_sql/verl/trainer/ppo/ray_trainer.py:633-651
  process validation metrics into val-core / val-aux keys
```

This is what `trainer.test_freq` uses.

### Offline evaluation

Primary module:

```text
verl_sql/verl/trainer/main_eval.py
```

Relevant anchors:

```text
verl_sql/verl/trainer/main_eval.py:40
  @hydra.main(config_path="config", config_name="evaluation", version_base=None)

verl_sql/verl/trainer/main_eval.py:42-47
  read parquet and configured response/reward columns

verl_sql/verl/trainer/main_eval.py:56-77
  load custom reward function and aggregate test_score/<data_source>
```

Config:

```text
verl_sql/verl/trainer/config/evaluation.yaml
```

---

## 3. Config Definition Locations

Hydra top-level PPO config:

```text
verl_sql/verl/trainer/config/ppo_trainer.yaml
```

Relevant anchors:

```text
verl_sql/verl/trainer/config/ppo_trainer.yaml:8-35
  Hydra defaults compose actor, data, ref, rollout, model, critic, reward_model

verl_sql/verl/trainer/config/ppo_trainer.yaml:62-115
  algorithm config

verl_sql/verl/trainer/config/ppo_trainer.yaml:116-207
  trainer config, logger, save/test freq, device, resume
```

Actor YAML and dataclass:

```text
verl_sql/verl/trainer/config/actor/actor.yaml
verl_sql/verl/trainer/config/actor/dp_actor.yaml
verl_sql/verl/workers/config/actor.py
```

Relevant anchors:

```text
verl_sql/verl/trainer/config/actor/actor.yaml:44-79
  policy loss, clip, entropy, TIS settings

verl_sql/verl/trainer/config/actor/actor.yaml:117-134
  actor optimizer config

verl_sql/verl/workers/config/actor.py:54-123
  ActorConfig dataclass fields
```

Rollout YAML and dataclass:

```text
verl_sql/verl/trainer/config/rollout/rollout.yaml
verl_sql/verl/workers/config/rollout.py
```

Relevant anchors:

```text
verl_sql/verl/trainer/config/rollout/rollout.yaml:4-25
  rollout engine, mode, sampling, prompt/response length

verl_sql/verl/trainer/config/rollout/rollout.yaml:77-89
  rollout-side log_prob microbatch config

verl_sql/verl/trainer/config/rollout/rollout.yaml:192-194
  calculate_log_probs flag; required if rollout behavior log-probs must be kept

verl_sql/verl/workers/config/rollout.py:94-179
  RolloutConfig dataclass fields, including calculate_log_probs
```

Algorithm dataclass:

```text
verl_sql/verl/trainer/config/algorithm.py
```

Data YAML:

```text
verl_sql/verl/trainer/config/data/legacy_data.yaml
```

E000 stale queue config should follow `references/E000_stale_impl.md` and use:

```text
+data.stale_iteration=<tau>
```

because the current `data/legacy_data.yaml` does not define `stale_iteration`.

For later CASA flags, the cleanest location is actor-side config because E001-E003 diagnostics/projection operate inside actor update:

```text
actor_rollout_ref.actor.casa.*
```

If implemented as typed config, add a dataclass field in:

```text
verl_sql/verl/workers/config/actor.py
```

and YAML defaults in:

```text
verl_sql/verl/trainer/config/actor/actor.yaml
```

---

## 4. Rollout Batch / Data Batch Schema

Transport object:

```text
verl_sql/verl/protocol.py:329
  DataProto
```

`DataProto` contains:

```text
batch: TensorDict
non_tensor_batch: dict
meta_info: dict
```

Relevant constructors and operations:

```text
verl_sql/verl/protocol.py:487
  DataProto.from_single_dict()

verl_sql/verl/protocol.py:503
  DataProto.from_dict()

verl_sql/verl/protocol.py:687
  pop()

verl_sql/verl/protocol.py:747
  union()

verl_sql/verl/protocol.py:913
  repeat()
```

Dataset/collate source:

```text
verl_sql/verl/utils/dataset/rl_dataset.py
```

Relevant anchors:

```text
verl_sql/verl/utils/dataset/rl_dataset.py:37-65
  collate_fn stacks tensors and converts non-tensors to numpy object arrays

verl_sql/verl/utils/dataset/rl_dataset.py:250-399
  RLHFDataset.__getitem__ builds input_ids, attention_mask, position_ids,
  raw_prompt_ids, data_source/reward_model/extra_info/index/tool fields
```

Before rollout, trainer removes prompt tensors into a generation batch:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py:501-516
  _get_gen_batch() pops input_ids, attention_mask, position_ids
```

Rollout output tensor keys for vLLM/SGLang:

```text
prompts
responses
input_ids
attention_mask
position_ids
rollout_log_probs  # only if actor_rollout_ref.rollout.calculate_log_probs=True
```

vLLM anchor:

```text
verl_sql/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py:391-405
```

SGLang anchor:

```text
verl_sql/verl/workers/rollout/sglang_rollout/sglang_rollout.py:776-789
```

Trainer then adds:

```text
response_mask
old_log_probs
entropys temporarily, then removed
ref_log_prob if reference policy is enabled
values if critic is enabled
token_level_scores
token_level_rewards
advantages / returns
```

Relevant anchors:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py:1031-1035
  response_mask

verl_sql/verl/trainer/ppo/ray_trainer.py:1059-1069
  old_log_probs from actor_rollout_wg.compute_log_prob()

verl_sql/verl/trainer/ppo/ray_trainer.py:1077-1084
  ref_log_prob

verl_sql/verl/trainer/ppo/ray_trainer.py:1097-1124
  token_level_scores, token_level_rewards, advantages
```

Response mask definition:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py:163-178
  response_mask = attention_mask[:, -response_length:]
```

CASA must use exactly this response mask for behavior/current log-ratio, otherwise token alignment is invalid.

---

## 5. Behavior Log-Prob Source

CASA behavior log-prob must mean:

```text
log pi_b(a_t | h_t)
```

where `pi_b` is the policy that generated the rollout batch.

The only existing source that preserves rollout-time log-probs is:

```text
batch.batch["rollout_log_probs"]
```

It is produced only when:

```text
actor_rollout_ref.rollout.calculate_log_probs=True
```

Config anchor:

```text
verl_sql/verl/trainer/config/rollout/rollout.yaml:192-194
```

vLLM source:

```text
verl_sql/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py:356-369
  extract output token logprobs

verl_sql/verl/workers/rollout/vllm_rollout/vllm_rollout_spmd.py:401-403
  batch["rollout_log_probs"] = rollout_log_probs
```

SGLang source:

```text
verl_sql/verl/workers/rollout/sglang_rollout/sglang_rollout.py:746-788
  out[1] -> rollout_log_probs -> batch["rollout_log_probs"]
```

Important boundary:

```text
batch.batch["old_log_probs"]
```

is not behavior log-prob under staleness. In the current trainer it is recomputed by the current actor at consumption time:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py:1059-1069
verl_sql/verl/workers/fsdp_workers.py:936-964
verl_sql/verl/workers/megatron_workers.py:727-739
```

So for CASA-v1:

```text
behavior_logprob = rollout_log_probs
current_logprob for diagnostics/projection = current actor forward log_prob
old_log_probs = PPO old/current-at-update reference used by current VERL loss path
```

If E000 stale queue is implemented without preserving `rollout_log_probs`, then E001/E002 cannot compute canonical CASA drift and should be blocked.

Existing debug code already compares rollout and actor log-probs:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py:1071-1075
verl_sql/verl/utils/debug/metrics.py:63-108
```

This can be used as a sanity reference, but CASA should add canonical `casa/*` fields rather than rename existing `training/rollout_probs_diff_*` fields.

---

## 6. Current Log-Prob Computation

There are two current log-prob computations to distinguish.

### Recomputed actor log-probs before advantage/loss

Trainer:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py:1059-1069
  old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
  batch = batch.union(old_log_prob)
```

FSDP worker:

```text
verl_sql/verl/workers/fsdp_workers.py:936-964
  self.actor.compute_log_prob(...)
  DataProto.from_dict(tensors={"old_log_probs": output, "entropys": entropys})
```

FSDP actor:

```text
verl_sql/verl/workers/actor/dp_actor.py:297-356
  compute_log_prob()
```

### Current log-probs used inside actor loss backward

FSDP actor:

```text
verl_sql/verl/workers/actor/dp_actor.py:430-446
  entropy, log_prob = self._forward_micro_batch(...)
  policy_loss_fn(old_log_prob=old_log_prob, log_prob=log_prob, ...)
```

Log-prob extraction:

```text
verl_sql/verl/workers/actor/dp_actor.py:86-273
  _forward_micro_batch()
  returns response-token log_probs with shape [batch, response_length]
```

Megatron actor:

```text
verl_sql/verl/workers/actor/megatron_actor.py:424-444
  log_prob = output["log_probs"][:, -response_length - 1 : -1]
  policy_loss_fn(old_log_prob=old_log_prob, log_prob=log_prob, ...)
```

For CASA E001/E002, the current log-prob used to build `D_B^*(theta)` should be computed on the same fixed batch and mask as behavior `rollout_log_probs`. It must not overwrite `rollout_log_probs`.

---

## 7. Actor Loss Backward Location

Policy loss functions:

```text
verl_sql/verl/trainer/ppo/core_algos.py
```

Default PPO loss:

```text
verl_sql/verl/trainer/ppo/core_algos.py:884-970
  compute_policy_loss_vanilla()
```

FSDP actor update:

```text
verl_sql/verl/workers/actor/dp_actor.py:359-494
  update_policy()
```

Relevant anchors:

```text
verl_sql/verl/workers/actor/dp_actor.py:407
  self.actor_optimizer.zero_grad()

verl_sql/verl/workers/actor/dp_actor.py:430-452
  current log_prob and policy loss

verl_sql/verl/workers/actor/dp_actor.py:462-470
  optional KL loss

verl_sql/verl/workers/actor/dp_actor.py:479
  loss.backward()
```

Megatron actor update:

```text
verl_sql/verl/workers/actor/megatron_actor.py:403-481
  loss_func()

verl_sql/verl/workers/actor/megatron_actor.py:575-593
  forward_backward_func(...)

verl_sql/verl/workers/actor/megatron_actor.py:607-665
  update_policy()
```

E001 diagnostic backward must not pollute actor loss gradients. If using autograd for `d_B^*`, isolate gradient computation with explicit zero/restore or use `torch.autograd.grad` without accumulating into optimizer gradients.

---

## 8. Optimizer Step Location

FSDP actor optimizer step:

```text
verl_sql/verl/workers/actor/dp_actor.py:275-294
  _optimizer_step()

verl_sql/verl/workers/actor/dp_actor.py:293
  self.actor_optimizer.step()
```

FSDP wrapper around actor update:

```text
verl_sql/verl/workers/fsdp_workers.py:843-865
  ActorRolloutRefWorker.update_actor()
```

Megatron actor optimizer step:

```text
verl_sql/verl/workers/actor/megatron_actor.py:650
  update_successful, grad_norm, num_zeros_in_grad = self.actor_optimizer.step()
```

Megatron worker wrapper:

```text
verl_sql/verl/workers/megatron_workers.py:610-650
  update_actor()
```

CASA E002/E003 post-optimizer projection must capture true parameter displacement:

```text
theta_old
normal optimizer.step()
theta_tmp
u_0 = theta_tmp - theta_old
theta = theta_old + u_star
```

Do not substitute raw gradients for `u_0`.

First implementation target should be FSDP actor unless the run plan explicitly requires Megatron. If Megatron is also required, implement and review the Megatron path separately because its optimizer and forward/backward control flow differ.

---

## 9. Logger / WandB / TensorBoard Write Location

Trainer-level logging:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py:930-937
  Tracking(...) initialization

verl_sql/verl/trainer/ppo/ray_trainer.py:1139-1140
  actor_output metrics merged into trainer metrics

verl_sql/verl/trainer/ppo/ray_trainer.py:1196-1208
  training/data/timing/throughput metrics merged

verl_sql/verl/trainer/ppo/ray_trainer.py:1215
  logger.log(data=metrics, step=self.global_steps)
```

Tracking backend:

```text
verl_sql/verl/utils/tracking.py:27-153
  Tracking class and log() dispatch

verl_sql/verl/utils/tracking.py:63-70
  wandb.init(...)

verl_sql/verl/utils/tracking.py:135-136
  tensorboard adapter init

verl_sql/verl/utils/tracking.py:246-262
  tensorboard scalar writes
```

Validation generation logging:

```text
verl_sql/verl/utils/tracking.py:308-470
  ValidationGenerationsLogger
```

CASA metrics should be returned from actor update in:

```text
DataProto(meta_info={"metrics": metrics})
```

and merged through:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py:1139-1140
```

This preserves existing logger flow and avoids direct WandB/TensorBoard calls in actor code.

---

## 10. Where Stale Logic Should Go

E000 stale queue should be implemented in the central trainer loop, not inside actor loss, rollout worker, or optimizer.

Recommended file:

```text
verl_sql/verl/trainer/ppo/ray_trainer.py
```

Required insertions from `references/E000_stale_impl.md`:

```text
RayPPOTrainer.__init__()
  initialize self.stale_data_queue after _create_dataloader()
  anchor: verl_sql/verl/trainer/ppo/ray_trainer.py:341

_save_checkpoint()
  save stale queue under global_step folder before/around normal checkpoint writes
  anchor: verl_sql/verl/trainer/ppo/ray_trainer.py:767-824

_load_checkpoint()
  restore stale queue after actor/critic load and before dataloader state load
  anchor: verl_sql/verl/trainer/ppo/ray_trainer.py:861-878

fit()
  enqueue fresh generated batch and pop old batch after global_token_num,
  before reward/old_log_prob/ref/adv/update
  anchor: verl_sql/verl/trainer/ppo/ray_trainer.py:1044-1047
```

Memory conversion helpers from E000 recipe:

```text
verl_sql/verl/protocol.py
```

Insert `DataProto.convert_keys_to_int32()` and `DataProto.convert_keys_to_int64()` near `DataProto` utility methods.

Launch/config:

```text
verl_sql/examples/grpo_trainer/
```

Add tau-specific launch scripts or one parameterized script. Use:

```text
+data.stale_iteration=${TAU}
```

Important semantic choices:

```text
tau > 0:
  first tau generated batches are queued and skipped for training
  after warmup, pop oldest batch and train on it

tau = 0:
  current code recipe with if stale_iteration > 0 would bypass stale branch.
  If tau=0 must exercise the queue path as an on-policy equivalence test,
  implementation must explicitly support that mode.
```

Behavior log-prob blocker:

E000 must decide whether to set:

```text
actor_rollout_ref.rollout.calculate_log_probs=True
```

for stale baseline runs. If not enabled, E000 may still test stale training, but E001/E002 canonical CASA drift will be blocked because behavior log-prob is absent.

---

## 11. Where CASA Diagnostic / Projection Code Should Go

### E001 diagnostic, no projection

Primary target:

```text
verl_sql/verl/workers/actor/dp_actor.py
```

Reason: E001 needs `current_logprob`, actor parameters, actor gradients or proposed update approximation, and must return metrics through actor update. The existing FSDP path already computes policy `log_prob` in `update_policy()`.

Potential support file:

```text
verl_sql/verl/trainer/ppo/casa_utils.py
```

Use this only for pure math/helpers:

```text
huberized_k3_potential
huberized_k3_weight = exp(clip(r, -c, c)) - 1
masked token reductions
ratio tail stats
safe metric packing
```

Do not put actor parameter mutation in a generic helper without a clear owner.

E001 metrics should return via:

```text
verl_sql/verl/workers/actor/dp_actor.py:update_policy()
  metrics["casa/..."] = ...

verl_sql/verl/workers/fsdp_workers.py:update_actor()
  output = DataProto(meta_info={"metrics": metrics})

verl_sql/verl/trainer/ppo/ray_trainer.py:1139-1140
  reduce and merge actor metrics
```

E001 must not:

```text
change optimizer.step()
change loss values
change reward/advantage
change eval metrics
rename existing PPO metrics
```

### E002 CASA-minimal projection

Primary target:

```text
verl_sql/verl/workers/actor/dp_actor.py
```

Place projection around the FSDP actor optimizer step:

```text
verl_sql/verl/workers/actor/dp_actor.py:491
  grad_norm = self._optimizer_step()
```

or inside a carefully refactored `_optimizer_step()` wrapper.

Required E002 semantics:

```text
save theta_old
normal optimizer.step()
theta_tmp
u_0 = theta_tmp - theta_old
compute d_B^* on same stale batch with behavior rollout_log_probs
if d_B^T u_0 <= b_B: alpha = 0
elif H_B > eps_H: project
else: alpha = 0 and log denominator skip
write theta_old + u_star
```

Required E002 logs:

```text
casa/drift_norm
casa/update_norm
casa/alignment
casa/projection_alpha
casa/projection_rate
casa/projection_strength
casa/drift_pred_before
casa/drift_pred_after
casa/huber_k3_drift
casa/ratio_mean
casa/ratio_max
casa/denominator_H
casa/denominator_skip_rate
```

Do not add sqrt-Fisher, adaptive budget, Omega, CASA-k, or multi-version in E002.

### E003 CASA-default layer MVP

Build on E002 after E002 proves projection sign and `drift_pred_after` are self-consistent.

Likely targets:

```text
verl_sql/verl/workers/actor/dp_actor.py
verl_sql/verl/trainer/ppo/casa_utils.py
verl_sql/verl/trainer/config/actor/actor.yaml
verl_sql/verl/workers/config/actor.py
```

Default-layer additions:

```text
sqrt-Fisher-derived diagonal metric
risk-adaptive alignment budget
post-optimizer CASA-layer
strict denominator branch
layer coverage / local-vs-global logs
```

If Megatron support is required, separate patch target:

```text
verl_sql/verl/workers/actor/megatron_actor.py
```

because its backward/optimizer path is `forward_backward_func()` plus Megatron distributed optimizer.

---

## 12. E000 Most Likely Code Files

E000 stale baseline implementation should modify or add:

```text
verl_sql/verl/protocol.py
  DataProto int32/int64 conversion helpers for queue memory pressure

verl_sql/verl/trainer/ppo/ray_trainer.py
  stale_data_queue lifecycle, checkpoint save/load, fit() enqueue/pop/warmup logic

verl_sql/examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau0.sh
verl_sql/examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau64.sh
verl_sql/examples/grpo_trainer/run_qwen2_5_math_7b_grpo_gsm8k_math500_stale_tau128.sh
  or one parameterized equivalent launch script
```

Optional:

```text
verl_sql/examples/data_preprocess/math500.py
```

only if MATH-500 preprocessing is missing in the user's environment.

Strong recommendation:

```text
set actor_rollout_ref.rollout.calculate_log_probs=True for E000 stale runs intended to feed E001/E002
```

otherwise the canonical CASA behavior-current drift cannot be computed later.

---

## 13. Prompt-1 E000 Blockers Before Implementation

1. Current `verl_sql/` has no stale queue code, so E000 needs a code patch unless the user supplies an existing valid stale baseline artifact.
2. No E000 CCL exists in `memory/code_change_log.md`; before modifying training code, create a new CCL entry and patch review plan. This was not done in this codebase-map-only round because the user explicitly said not to modify `memory/code_change_log.md` or `code_reviews/`.
3. Decide whether E000 must preserve `rollout_log_probs` by enabling `actor_rollout_ref.rollout.calculate_log_probs=True`. For CASA-v1 E001/E002, the answer should be yes unless there is a separate behavior-logprob source.
4. Decide tau=0 semantics: bypass stale branch as current recipe says for `stale_iteration > 0`, or force tau=0 through the queue path as an on-policy equivalence test.
5. Confirm primary backend for Prompt 1 implementation. The cleanest first target is FSDP + vLLM GRPO. Megatron support should be a separate explicit scope.
6. Confirm E000 launch script paths and data paths for GSM8K/MATH-500 in this workspace. No training should be launched by Codex.
7. `references/E000_stale_impl.md` is currently untracked in git. It is readable and used as a recipe, but implementation should confirm whether it should be tracked before relying on it as a stable reference.

