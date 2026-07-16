from __future__ import annotations

import unittest

import torch

from turboquant_qnn.packing import pack_bits, packed_width, unpack_bits


class PackingTest(unittest.TestCase):
    def test_round_trip_all_supported_widths(self) -> None:
        generator = torch.Generator(device="cpu").manual_seed(123)
        for bits in range(1, 9):
            for count in (1, 3, 7, 8, 15, 32, 128):
                with self.subTest(bits=bits, count=count):
                    values = torch.randint(0, 1 << bits, (5, count), generator=generator)
                    packed = pack_bits(values, bits)
                    restored = unpack_bits(packed, bits, count)
                    self.assertEqual(packed.shape, (5, packed_width(count, bits)))
                    self.assertTrue(torch.equal(values, restored))

    def test_rejects_out_of_range_values(self) -> None:
        with self.assertRaises(ValueError):
            pack_bits(torch.tensor([[0, 4]]), bits=2)


if __name__ == "__main__":
    unittest.main()

