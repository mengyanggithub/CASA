import unittest
from importlib import util
from pathlib import Path

import torch

MODULE_PATH = Path(__file__).resolve().parents[2] / "verl" / "trainer" / "ppo" / "casa_diagnostics.py"
SPEC = util.spec_from_file_location("casa_diagnostics", MODULE_PATH)
casa_diagnostics = util.module_from_spec(SPEC)
SPEC.loader.exec_module(casa_diagnostics)

huberized_k3_potential = casa_diagnostics.huberized_k3_potential
huberized_k3_stats = casa_diagnostics.huberized_k3_stats


class TestCasaDiagnostics(unittest.TestCase):
    def test_huberized_k3_tail_gradient_sign(self):
        clip = 2.0
        log_ratio = torch.tensor([clip + 1.0, -clip - 1.0, 0.0], requires_grad=True)
        potential = huberized_k3_potential(log_ratio, clip).sum()
        potential.backward()

        self.assertGreater(log_ratio.grad[0].item(), 0.0)
        self.assertLess(log_ratio.grad[1].item(), 0.0)
        self.assertAlmostEqual(log_ratio.grad[2].item(), 0.0, places=6)

    def test_huberized_k3_stats_mask_and_required_keys(self):
        log_ratio = torch.tensor([[0.0, 0.5, 3.0], [0.0, -3.0, 0.0]], dtype=torch.float32)
        response_mask = torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.int64)

        drift, stats = huberized_k3_stats(log_ratio=log_ratio, response_mask=response_mask, clip=2.0)

        self.assertGreaterEqual(drift.item(), 0.0)
        for key in [
            "casa/huber_k3_drift",
            "casa/ratio_mean",
            "casa/ratio_max",
            "casa/drift_clip_pos_rate",
            "casa/drift_clip_neg_rate",
            "casa/omega",
            "casa/risk_log1p",
        ]:
            self.assertIn(key, stats)


if __name__ == "__main__":
    unittest.main()
