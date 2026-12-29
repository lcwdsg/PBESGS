"""M1: progressive expected-cardinality constraint (no RNG consumption)."""

import copy
import math

import torch

from .config import M1_RAMP_STEPS


def target_fraction(iteration, final_fraction, ramp_steps=M1_RAMP_STEPS):
    if not 0 < final_fraction <= 1 or ramp_steps < 0 or iteration < 0:
        raise ValueError("Invalid retention schedule")
    if ramp_steps == 0:
        return final_fraction
    t = min(float(iteration) / ramp_steps, 1.0)
    return final_fraction + (1.0 - final_fraction) * 0.5 * (1.0 + math.cos(math.pi * t))


class Controller:
    def __init__(self, settings, final_fraction, smoke=False):
        self.config = copy.deepcopy(settings)
        self.final_fraction = final_fraction
        self.ramp = self.config["ramp_steps"]
        self.dual = float(self.config["dual_initial"])
        if smoke and self.ramp > 0:
            self.ramp = 1
        self.last_observation = None

    def penalty(self, logits, iteration):
        q = torch.softmax(logits, dim=1)[:, 0].mean()
        target = target_fraction(iteration, self.final_fraction, self.ramp)
        difference = q - target
        c = self.config
        term = c["weight"] * (self.dual * difference + 0.5 * c["rho"] * difference.square())
        return term, dict(
            probability=q.detach(),
            target=target,
            difference=difference.detach(),
            dual=self.dual,
            term=term.detach(),
        )

    def observe(self, iteration, observation):
        c = self.config
        if iteration % c["dual_interval"] == 0:
            difference = float(observation["difference"].item())
            self.dual = max(
                -c["dual_clip"], min(c["dual_clip"], self.dual + c["dual_rate"] * difference)
            )
        if iteration == 1 or iteration % 50 == 0:
            self.last_observation = dict(
                target_keep_fraction=observation["target"],
                budget_preupdate_probability=float(observation["probability"].item()),
                budget_preupdate_error=float(observation["difference"].item()),
                budget_dual_used=observation["dual"],
                budget_dual_next=self.dual,
                budget_loss=float(observation["term"].item()),
            )
        return self.last_observation

    def state(self, actual):
        return dict(
            config=self.config,
            final_target_fraction=self.final_fraction,
            final_mean_probability=actual,
            error=actual - self.final_fraction,
            within_two_percentage_points=abs(actual - self.final_fraction)
            <= self.config["tolerance"],
            dual=self.dual,
            hard_count_guaranteed_by="unchanged deterministic exact-K export, not this soft constraint",
        )
