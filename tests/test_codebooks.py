from __future__ import annotations

import unittest

import torch

from turboquant_qnn.codebooks import lloyd_max_codebook, uniform_codebook


class CodebookTest(unittest.TestCase):
    def test_lloyd_max_matches_known_two_bit_normal_limit(self) -> None:
        actual = lloyd_max_codebook(128, 2)
        expected = torch.tensor([-0.1335, -0.0400, 0.0400, 0.1335])
        self.assertTrue(torch.allclose(actual, expected, atol=0.003, rtol=0.0))

    def test_codebooks_are_sorted_and_symmetric(self) -> None:
        for codebook in (lloyd_max_codebook(128, 4), uniform_codebook(128, 4)):
            self.assertTrue(torch.all(codebook[1:] > codebook[:-1]))
            self.assertTrue(torch.allclose(codebook, -codebook.flip(0), atol=1e-7))


if __name__ == "__main__":
    unittest.main()

