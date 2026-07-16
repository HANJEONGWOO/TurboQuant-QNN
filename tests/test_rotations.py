from __future__ import annotations

import unittest

import torch

from turboquant_qnn.rotations import DenseRandomRotation, SignedHadamardRotation


class RotationTest(unittest.TestCase):
    def test_dense_rotation_round_trip(self) -> None:
        rotation = DenseRandomRotation(32, seed=11)
        values = torch.randn(7, 32)
        restored = rotation.inverse(rotation.forward(values))
        self.assertTrue(torch.allclose(values, restored, atol=2e-6, rtol=2e-6))

    def test_signed_wht_round_trip_and_norm(self) -> None:
        rotation = SignedHadamardRotation(128, seed=11)
        values = torch.randn(7, 128)
        transformed = rotation.forward(values)
        restored = rotation.inverse(transformed)
        self.assertTrue(torch.allclose(values, restored, atol=2e-6, rtol=2e-6))
        self.assertTrue(
            torch.allclose(
                torch.linalg.vector_norm(values, dim=-1),
                torch.linalg.vector_norm(transformed, dim=-1),
                atol=2e-6,
                rtol=2e-6,
            )
        )

    def test_wht_rejects_non_power_of_two(self) -> None:
        with self.assertRaises(ValueError):
            SignedHadamardRotation(96, seed=1)


if __name__ == "__main__":
    unittest.main()

