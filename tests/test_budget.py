import copy
import unittest

import torch

from pbesgs.method.budget import Controller, target_fraction
from pbesgs.method.config import BASE_SETTINGS as OLD_SETTINGS
from pbesgs.method.config import CONTROL
from pbesgs.method.config import PROGRESSIVE_SETTINGS as SETTINGS


class ProgressiveBudgetTests(unittest.TestCase):
    def test_schedule_and_hold(self):
        goal = 496180 / 4961797
        self.assertEqual(target_fraction(0, goal), 1.0)
        self.assertAlmostEqual(target_fraction(750, goal), (1 + goal) / 2)
        self.assertAlmostEqual(target_fraction(1500, goal), goal)
        self.assertAlmostEqual(target_fraction(6000, goal), goal)
        values = [target_fraction(i, goal) for i in range(6001)]
        self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))

    def test_only_objective_settings_changed(self):
        allowed = {"lambda_mask", "mask_loss", "budget_control", "protocol"}
        self.assertEqual(
            {k: v for k, v in OLD_SETTINGS.items() if k not in allowed},
            {k: v for k, v in SETTINGS.items() if k not in allowed},
        )

    def test_zero_ramp_targets_final_fraction_from_first_step(self):
        goal = 496180 / 4961797
        for smoke in (False, True):
            controller = Controller(dict(CONTROL, ramp_steps=0), goal, smoke=smoke)
            for step in (1, 750, 1500, 6000):
                _, observation = controller.penalty(torch.zeros((2, 2)), step)
                self.assertEqual(observation["target"], goal)

    def test_gradient_pushes_probability_towards_budget(self):
        controller = Controller(CONTROL, 0.1)
        for margin, direction in ((2.0, 1), (-5.0, -1)):
            logits = torch.tensor([[margin, 0.0], [margin, 0.0]], requires_grad=True)
            term, obs = controller.penalty(logits, 6000)
            term.backward()
            self.assertTrue(torch.isfinite(logits.grad).all())
            self.assertGreater(direction * float(logits.grad[:, 0].sum()), 0.0)
            self.assertLess(direction * float(logits.grad[:, 1].sum()), 0.0)

    def test_dual_is_detached_bounded_and_bidirectional(self):
        c = copy.deepcopy(CONTROL)
        c["dual_interval"] = 1
        c["dual_clip"] = 0.01
        controller = Controller(c, 0.1)
        for margin, expected in ((10.0, 0.01), (-10.0, -0.01)):
            _, obs = controller.penalty(torch.tensor([[margin, 0.0]], requires_grad=True), 6000)
            controller.observe(50, obs)
            self.assertAlmostEqual(controller.dual, expected)
            self.assertFalse(obs["difference"].requires_grad)

    def test_budget_gradient_can_reduce_toy_probability(self):
        logits = torch.nn.Parameter(torch.tensor([[2.0, 0.0]]).repeat(32, 1))
        optimizer = torch.optim.Adam([logits], lr=0.03)
        controller = Controller(CONTROL, 0.1)
        for i in range(1, 401):
            loss, obs = controller.penalty(logits, 4500 + i)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            controller.observe(i, obs)
        q = float(torch.softmax(logits, 1)[:, 0].mean())
        self.assertLess(abs(q - 0.1), 0.04)

    def test_constraint_does_not_consume_gate_rng(self):
        torch.manual_seed(12)
        before = torch.random.get_rng_state().clone()
        Controller(CONTROL, 0.1).penalty(torch.zeros((20, 2), requires_grad=True), 2500)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))


if __name__ == "__main__":
    unittest.main()
