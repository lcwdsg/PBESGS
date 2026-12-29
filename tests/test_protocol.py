"""Regression checks for the public data adapter."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pbesgs.method.config import settings_for_count
from train import camera_plan


class ProtocolTests(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(settings_for_count(5834784)["target_count"], 583479)
        for r in ["0", "-0.1", "1.1"]:
            with self.assertRaises(ValueError):
                settings_for_count(5, retained_fraction=r)

    @patch("train.colmap_io.read_images_binary")
    def test_camera_order(self, read):
        read.return_value = {
            i: SimpleNamespace(name=f"{i:02}.jpg", qvec=[1, 0, 0, 0], tvec=[i, 0, 0])
            for i in reversed(range(17))
        }
        order, extent = camera_plan(Path("."), 28)
        expected = {f"{i:02}.jpg" for i in range(17) if i % 8}
        self.assertEqual(set(order[:14]), expected)
        self.assertEqual(set(order[14:]), expected)
        self.assertEqual(order, camera_plan(Path("."), 28)[0])
        self.assertAlmostEqual(extent, 7.7)
