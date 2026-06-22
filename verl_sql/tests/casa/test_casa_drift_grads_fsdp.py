"""End-to-end regression test for CASA drift-gradient supply under FSDP.

This guards against the E002 silent no-op: under FSDP1 + mixed precision,
``torch.autograd.grad(drift, module.parameters())`` returns all-None because the autograd
graph leaf is the all-gathered low-precision copy, not the persistent sharded FlatParameter.
The unit tests in ``test_casa_projection.py`` use toy ``nn.Parameter`` tensors and hand-written
drift grads, so they never exercise the FSDP autograd path and cannot catch a severed gradient
supply. This test wraps a real ``nn.Module`` in FSDP exactly like production (mixed precision,
``use_orig_params=False``) and asserts that the dedicated drift backward pass produces non-None
sharded grads aligned with the post-optimizer delta, yielding a non-zero ``casa/drift_norm``.

Run directly (single process) ::

    python tests/casa/test_casa_drift_grads_fsdp.py

or under torchrun for the multi-rank sharded variant ::

    torchrun --nproc_per_node=2 tests/casa/test_casa_drift_grads_fsdp.py
"""

import functools
import os
import sys
import unittest
from importlib import util
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision, ShardingStrategy
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

MODULE_PATH = Path(__file__).resolve().parents[2] / "verl" / "trainer" / "ppo" / "casa_diagnostics.py"
SPEC = util.spec_from_file_location("casa_diagnostics", MODULE_PATH)
casa_diagnostics = util.module_from_spec(SPEC)
SPEC.loader.exec_module(casa_diagnostics)
huberized_k3_stats = casa_diagnostics.huberized_k3_stats
project_parameter_delta_euclidean = casa_diagnostics.project_parameter_delta_euclidean


class _Block(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim, bias=False)
        self.fc2 = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


class _Net(nn.Module):
    def __init__(self, dim, depth):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(dim) for _ in range(depth)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def _run_drift_grad_lifecycle(use_mixed_precision):
    """Replicate dp_actor's CASA drift-grad path and return projection metrics + diagnostics.

    Mirrors ``_compute_casa_drift_grads_fsdp`` + ``project_parameter_delta_euclidean``: a
    dedicated drift backward populates sharded ``param.grad``, snapshotted as drift grads; then a
    real loss backward + optimizer step produces the post-optimizer delta the projection consumes.
    """
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(0)

    net = _Net(32, 3).to(device)
    wrap_policy = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={_Block})
    mp = (
        MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32)
        if use_mixed_precision
        else None
    )
    fsdp = FSDP(
        net,
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        auto_wrap_policy=wrap_policy,
        use_orig_params=False,
        device_id=local_rank,
        mixed_precision=mp,
    )
    optimizer = torch.optim.AdamW(fsdp.parameters(), lr=0.05)
    params = [p for p in fsdp.parameters() if p.requires_grad]

    inputs = torch.randn(8, 32, device=device)
    behavior = torch.zeros(8, 32, device=device)
    response_mask = torch.ones(8, 32, dtype=torch.int64, device=device)
    normalizer = response_mask.sum().clamp_min(1)

    # --- dedicated drift backward (the production fix) ---
    optimizer.zero_grad(set_to_none=True)
    out = fsdp(inputs)
    drift_objective, drift_stats = huberized_k3_stats(
        log_ratio=out - behavior.detach(), response_mask=response_mask, clip=5.0, normalizer=normalizer
    )
    drift_objective.backward()
    drift_grads = [p.grad.detach().clone() if p.grad is not None else None for p in params]
    optimizer.zero_grad(set_to_none=True)

    # --- real policy step produces the post-optimizer delta ---
    old_params = [p.detach().clone() for p in params]
    out2 = fsdp(inputs)
    loss = out2.pow(2).mean()
    loss.backward()
    optimizer.step()

    def all_reduce_sum(value):
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(value, op=dist.ReduceOp.SUM)
        return value

    metrics = project_parameter_delta_euclidean(
        params=params,
        old_params=old_params,
        drift_grads=drift_grads,
        budget=0.0,
        denominator_eps=1e-12,
        enabled=True,
        all_reduce_fn=all_reduce_sum,
    )
    n_none = sum(1 for g in drift_grads if g is None)
    return metrics, drift_grads, n_none, len(params), drift_stats


class TestCasaDriftGradsFSDP(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "FSDP drift-grad test requires CUDA")
    def test_drift_grads_nonzero_under_fsdp_mixed_precision(self):
        spawned = os.environ.get("RANK") is not None
        if not spawned:
            # Bootstrap a single-process distributed group so FSDP can shard.
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", "29577")
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
            os.environ.setdefault("LOCAL_RANK", "0")
        own_pg = not (dist.is_available() and dist.is_initialized())
        if own_pg:
            dist.init_process_group("nccl")
        try:
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
            # Production-equivalent config: FSDP1 + bf16 mixed precision + use_orig_params=False.
            metrics, drift_grads, n_none, n_params, drift_stats = _run_drift_grad_lifecycle(True)

            self.assertGreater(n_params, 0, "no trainable params under FSDP")
            self.assertLess(
                n_none,
                n_params,
                "all drift grads are None -- the E002 silent no-op regression has returned: "
                "the dedicated drift backward did not populate sharded param.grad.",
            )
            self.assertEqual(
                metrics["casa/drift_grads_all_none"],
                0.0,
                "project_parameter_delta_euclidean flagged drift_grads_all_none under FSDP",
            )
            self.assertGreater(
                metrics["casa/drift_norm"],
                0.0,
                "casa/drift_norm == 0 while drift grads exist -- projection would be a silent no-op.",
            )
            self.assertGreater(metrics["casa/denominator_H"], 0.0, "denominator_H == 0 with non-None drift grads")
            self.assertGreater(abs(drift_stats["casa/huber_k3_drift"].item()), 0.0, "drift scalar is zero")
            for value in metrics.values():
                self.assertEqual(value, value, "NaN in projection metrics")  # NaN != NaN
        finally:
            if own_pg:
                dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
