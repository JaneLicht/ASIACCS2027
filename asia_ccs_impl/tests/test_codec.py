"""Regression tests for quantization, IntCRT packing/unpacking, and PolyCoef blocks."""

import unittest
from decimal import Decimal

from asia_ccs_impl.codec import (
    blocks_to_vec,
    decode_same_stage_crt,
    encode_same_stage_crt,
    pack_intcrt,
    polycoef_blocks,
    quantize,
    round_half_away_from_zero,
    unpack_intcrt,
)
from asia_ccs_impl.params import DPLMSSParams, find_ntt_prime


class TestCodec(unittest.TestCase):
    def test_rounding_half_away_from_zero(self):
        self.assertEqual(round_half_away_from_zero(Decimal("0.5"), 1), 1)
        self.assertEqual(round_half_away_from_zero(Decimal("-0.5"), 1), -1)
        self.assertEqual(round_half_away_from_zero(Decimal("2.5"), 1), 3)
        self.assertEqual(round_half_away_from_zero(Decimal("-2.5"), 1), -3)
        self.assertEqual(round_half_away_from_zero(0.25, 2), 1)
        self.assertEqual(round_half_away_from_zero(-0.25, 2), -1)

    def test_out_of_range_rejected(self):
        with self.assertRaises(ValueError):
            quantize([1.01, 0.0], u=2, delta=1.0, Q_ell=16)
        with self.assertRaises(ValueError):
            quantize([-1.0001, 0.0], u=2, delta=1.0, Q_ell=16)

    def test_tail_padding_and_exact_integer_mode(self):
        q = find_ntt_prime(24, 8)
        params = DPLMSSParams(
            n=4, t=2, m=1, u=5, k=3, N=8, q=q,
            moduli=(101, 103, 107), ell=0, delta=40.0,
        )
        s = [-40, 0, 40, -17, 29]
        a_vec, blocks = encode_same_stage_crt(s, params)
        self.assertEqual(len(a_vec), 2)  # ceil(5/3) = 2
        self.assertEqual(len(blocks), 1)
        recovered = decode_same_stage_crt(blocks_to_vec(blocks, q), params)
        self.assertEqual(recovered, s)

    def test_large_representative_above_q_half(self):
        """Ensure rep_q (non-negative [0, q)) works even when a_g >= q/2."""
        # Pick q and moduli such that M <= q and a_g > q/2
        q = find_ntt_prime(20, 4)  # < 2^20
        # Find 3 primes whose product is in (q/2, q]
        moduli = (97, 101, 103)  # product = 1,009,091
        while moduli[0] * moduli[1] * moduli[2] > q:
            q = find_ntt_prime(21, 4)
        M = moduli[0] * moduli[1] * moduli[2]
        # Force a_g >= q/2 by testing several vectors until one lands >= q/2
        found_above_half = False
        for x0 in range(-45, 46):
            a_vec = pack_intcrt([x0, 17, -23], moduli, q)
            if a_vec[0] >= q // 2:
                found_above_half = True
                rec = unpack_intcrt(a_vec, moduli, q, u=3, Q_ell=1)
                self.assertEqual(rec, [x0, 17, -23])
                break
        self.assertTrue(found_above_half)

    def test_block_regimes_L_lt_eq_gt_N(self):
        q = find_ntt_prime(32, 8)
        for u, expected_L, expected_B in [(9, 3, 1), (24, 8, 1), (31, 11, 2)]:
            params = DPLMSSParams(
                n=4, t=2, m=1, u=u, k=3, N=8, q=q,
                moduli=(101, 103, 107), ell=4, delta=1.0,
            )
            self.assertEqual(params.L, expected_L)
            self.assertEqual(params.B_blk, expected_B)
            s = [((i % 7) - 3) / 4.0 for i in range(u)]
            a_vec, blocks = encode_same_stage_crt(s, params)
            self.assertEqual(len(blocks), expected_B)
            rec = decode_same_stage_crt(blocks_to_vec(blocks, q), params)
            for orig, r in zip(s, rec):
                self.assertLessEqual(abs(orig - r), 1.0 / (2 * params.Q_ell))


if __name__ == "__main__":
    unittest.main()
