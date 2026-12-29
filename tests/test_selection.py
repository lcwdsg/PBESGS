import unittest

import numpy as np
import torch

from pbesgs.method.config import DEFAULT_SETTINGS as SETTINGS
from pbesgs.method.config import PROGRESSIVE_SETTINGS as OLD_SETTINGS
from pbesgs.method.selection import active, hard_mask, make_mask, select_ids


class ExactKTests(unittest.TestCase):
    def test_exact_binary_budget_and_export_order(self):
        logits = torch.tensor(
            [[3.0, 1.0], [4.0, 1.0], [5.0, 3.0], [1.0, 1.0], [2.0, 0.0]], dtype=torch.float32
        )
        for k in range(1, len(logits) + 1):
            mask = hard_mask(logits, k)
            self.assertEqual(int(mask.sum()), k)
            self.assertTrue(torch.all((mask == 0) | (mask == 1)))
            ids = torch.nonzero(mask.flatten(), as_tuple=True)[0].numpy()
            np.testing.assert_array_equal(ids, select_ids(logits.numpy(), k))

    def test_threshold_ties_use_first_source_ids(self):
        logits = torch.ones((20, 2))
        np.testing.assert_array_equal(
            hard_mask(logits, 7).flatten().nonzero().flatten().numpy(), np.arange(7)
        )

    def test_close_fp32_input_margins_match_double_precision_export(self):
        logits = torch.tensor(
            [[16777216.0, 16777215.0], [1.0, 0.0], [1.0000001192092896, 0.0]], dtype=torch.float32
        )
        ids = hard_mask(logits, 1).flatten().nonzero().flatten().numpy()
        np.testing.assert_array_equal(ids, select_ids(logits.numpy(), 1))

    def test_native_surrogate_gradient_includes_unselected_nodes(self):
        torch.manual_seed(6)
        logits = torch.zeros((8, 2), requires_grad=True)
        gate = torch.nn.functional.gumbel_softmax(logits.log_softmax(-1), hard=True)[:, :1]
        weights = torch.arange(1.0, 9.0).reshape(-1, 1)
        expected = torch.autograd.grad((gate * weights).sum(), logits, retain_graph=True)[0]
        mask = make_mask(logits, 3, gate)
        actual = torch.autograd.grad((mask * weights).sum(), logits)[0]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(actual).all())
        self.assertGreater(float(actual[mask.detach().flatten() == 0].abs().sum()), 0.0)
        self.assertEqual(int(mask.detach().sum()), 3)

    def test_selection_adds_no_rng_draws(self):
        torch.manual_seed(7)
        logits = torch.zeros((9, 2), requires_grad=True)
        gate = torch.nn.functional.gumbel_softmax(logits, hard=True)[:, :1]
        before = torch.random.get_rng_state().clone()
        make_mask(logits, 3, gate)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_late_phase_boundaries(self):
        config = SETTINGS["exact_k_sampler"]
        for iteration, value in (
            (1, False),
            (4500, False),
            (4501, True),
            (6000, True),
            (6001, False),
            (10000, False),
        ):
            self.assertEqual(active(config, iteration), value)
        self.assertFalse(active(None, 4501))

    def test_only_late_sampler_setting_changes(self):
        allowed = {"protocol", "exact_k_sampler"}
        self.assertEqual(
            {k: v for k, v in OLD_SETTINGS.items() if k not in allowed},
            {k: v for k, v in SETTINGS.items() if k not in allowed},
        )

    def test_invalid_inputs_rejected(self):
        for logits, k in (
            (torch.zeros((3, 2)), 0),
            (torch.zeros((3, 2)), 4),
            (torch.zeros((3, 1)), 1),
            (torch.tensor([[float("nan"), 0.0]]), 1),
        ):
            with self.assertRaises(ValueError):
                hard_mask(logits, k)


if __name__ == "__main__":
    unittest.main()
