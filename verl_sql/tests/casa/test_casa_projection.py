import math
import unittest
from importlib import util
from pathlib import Path

import torch

MODULE_PATH = Path(__file__).resolve().parents[2] / "verl" / "trainer" / "ppo" / "casa_diagnostics.py"
SPEC = util.spec_from_file_location("casa_diagnostics", MODULE_PATH)
casa_diagnostics = util.module_from_spec(SPEC)
SPEC.loader.exec_module(casa_diagnostics)

huberized_k3_stats = casa_diagnostics.huberized_k3_stats
project_parameter_delta_euclidean = casa_diagnostics.project_parameter_delta_euclidean


class TestCasaProjection(unittest.TestCase):
    def test_projection_off_baseline_invariance(self):
        old_param = torch.tensor([1.0, -2.0])
        param = torch.nn.Parameter(torch.tensor([1.25, -1.75]))
        before = param.detach().clone()

        metrics = project_parameter_delta_euclidean(
            params=[param],
            old_params=[old_param],
            drift_grads=[torch.tensor([1.0, 0.0])],
            enabled=False,
        )

        self.assertTrue(torch.equal(param.detach(), before))
        self.assertEqual(metrics["casa/projection_rate"], 0.0)

    def test_alpha_zero_keeps_post_optimizer_delta(self):
        old_param = torch.tensor([0.0, 0.0])
        param = torch.nn.Parameter(torch.tensor([-1.0, 0.0]))
        before = param.detach().clone()

        metrics = project_parameter_delta_euclidean(
            params=[param],
            old_params=[old_param],
            drift_grads=[torch.tensor([1.0, 0.0])],
            budget=0.0,
            enabled=True,
        )

        self.assertTrue(torch.equal(param.detach(), before))
        self.assertEqual(metrics["casa/projection_alpha"], 0.0)
        self.assertEqual(metrics["casa/drift_pred_after"], metrics["casa/drift_pred_before"])

    def test_constraint_violation_reduces_predicted_drift_to_budget(self):
        old_param = torch.tensor([0.0, 0.0])
        param = torch.nn.Parameter(torch.tensor([1.0, 0.0]))

        metrics = project_parameter_delta_euclidean(
            params=[param],
            old_params=[old_param],
            drift_grads=[torch.tensor([1.0, 0.0])],
            budget=0.25,
            denominator_eps=1e-12,
            enabled=True,
        )

        self.assertLessEqual(metrics["casa/drift_pred_after"], metrics["casa/drift_pred_before"])
        self.assertLessEqual(metrics["casa/drift_pred_after"], 0.25 + 1e-6)
        self.assertTrue(torch.allclose(param.detach(), torch.tensor([0.25, 0.0]), atol=1e-6))

    def test_nonfinite_projection_inputs_skip_without_nan_metrics(self):
        old_param = torch.tensor([0.0])
        param = torch.nn.Parameter(torch.tensor([1.0]))

        metrics = project_parameter_delta_euclidean(
            params=[param],
            old_params=[old_param],
            drift_grads=[torch.tensor([float("inf")])],
            budget=0.0,
            enabled=True,
        )

        self.assertEqual(metrics["casa/projection_rate"], 0.0)
        self.assertEqual(metrics["casa/denominator_skip_rate"], 1.0)
        self.assertTrue(torch.equal(param.detach(), torch.tensor([1.0])))
        for value in metrics.values():
            self.assertTrue(math.isfinite(value))

    def test_risk_stats_are_detached(self):
        log_ratio = torch.tensor([[0.0, 0.5, 3.0]], dtype=torch.float32, requires_grad=True)
        response_mask = torch.tensor([[1, 1, 1]], dtype=torch.int64)

        drift, stats = huberized_k3_stats(log_ratio=log_ratio, response_mask=response_mask, clip=2.0)

        self.assertTrue(drift.requires_grad)
        self.assertFalse(stats["casa/risk_log1p"].requires_grad)
        self.assertFalse(stats["casa/omega"].requires_grad)

    def test_drift_autograd_grad_does_not_write_parameter_grad(self):
        param = torch.nn.Parameter(torch.tensor([0.5]))
        response_mask = torch.tensor([[1]], dtype=torch.int64)

        drift, _ = huberized_k3_stats(log_ratio=param.view(1, 1), response_mask=response_mask, clip=2.0)
        torch.autograd.grad(drift, [param])

        self.assertIsNone(param.grad)


if __name__ == "__main__":
    unittest.main()
