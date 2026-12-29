import copy
import unittest
from types import SimpleNamespace

from pbesgs.method.config import PROFILES, settings_for_count
from pbesgs.method.recovery import initialize_compact_model, update_geometry_rates


class MethodModuleTests(unittest.TestCase):
    def test_factorial_profiles_only_change_the_selected_components(self):
        variants = {name: settings_for_count(101, name) for name in PROFILES}
        ignored = {"budget_control", "lambda_mask", "mask_loss", "exact_k_sampler", "protocol"}
        shared = lambda s: {k: v for k, v in s.items() if k not in ignored}
        for name, s in variants.items():
            self.assertEqual(shared(s), shared(variants["full"]))
            self.assertEqual(bool(s.get("budget_control")), PROFILES[name]["budget"])
            self.assertEqual(bool(s.get("exact_k_sampler")), PROFILES[name]["exact_selection"])
        s = variants["full"]
        s["budget_control"]["rho"] = 99
        self.assertEqual(settings_for_count(101)["budget_control"]["rho"], 2.0)

    def test_recovery_switches_at_the_same_500_step_boundary(self):
        original = [
            dict(name=k, lr=123.0)
            for k in ("xyz", "scaling", "rotation", "f_dc", "f_rest", "opacity")
        ]
        model = SimpleNamespace(
            optimizer=SimpleNamespace(param_groups=copy.deepcopy(original)),
            xyz_scheduler_args=lambda iteration: iteration * 0.000001,
        )
        update_geometry_rates(model, 6500, 6000)
        rates = {g["name"]: g["lr"] for g in model.optimizer.param_groups}
        self.assertEqual([rates[k] for k in ("xyz", "scaling", "rotation")], [0.0, 0.0, 0.0])
        self.assertEqual(rates["f_dc"], 123.0)
        update_geometry_rates(model, 6501, 6000)
        rates = {g["name"]: g["lr"] for g in model.optimizer.param_groups}
        self.assertEqual(rates["xyz"], 36501 * 0.000001)
        self.assertEqual(rates["scaling"], 0.005)
        self.assertEqual(rates["rotation"], 0.001)

    def test_compact_transition_rebuilds_optimizer_and_removes_mask_group(self):
        class Model:
            def __init__(self):
                self.optimizer = SimpleNamespace(param_groups=[dict(name="old")])
                self._mask_score = SimpleNamespace(
                    requires_grad_=lambda value: setattr(self, "mask_grad", value)
                )

            def training_setup(self, options):
                self.options = options
                self.optimizer = SimpleNamespace(
                    param_groups=[dict(name="mask"), dict(name="xyz"), dict(name="opacity")]
                )

        model = Model()
        old = model.optimizer
        actual = initialize_compact_model({}, None, 1.0, lambda *args: model)
        self.assertIs(actual, model)
        self.assertIsNot(model.optimizer, old)
        self.assertFalse(model.mask_grad)
        self.assertEqual([g["name"] for g in model.optimizer.param_groups], ["xyz", "opacity"])
        self.assertEqual(model.options.opacity_lr, 0.025)


if __name__ == "__main__":
    unittest.main()
