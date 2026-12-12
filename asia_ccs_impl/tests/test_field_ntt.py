"""Tests for exact Z_q arithmetic, negacyclic NTT, and serialization round-trips."""

import random
import unittest

from asia_ccs_impl.field import mat_inv_mod, mat_mul_mod, poly_mul_naive, poly_mul_ntt
from asia_ccs_impl.params import DPLMSSParams, find_ntt_prime, is_prime
from asia_ccs_impl.protocol import setup, share_gen, pseudo_share_gen
from asia_ccs_impl.serialization import (
    deserialize_participant_state,
    deserialize_pseudo_share,
    deserialize_stage_descriptor,
    serialize_participant_state,
    serialize_pseudo_share,
    serialize_stage_descriptor,
)

PAPER_Q_60 = 1152921504606830593  # 60-bit prime == 1 (mod 2*8192)


class TestFieldAndNTT(unittest.TestCase):
    def test_paper_prime_and_ntt_condition(self):
        self.assertTrue(is_prime(PAPER_Q_60))
        self.assertEqual((PAPER_Q_60 - 1) % (2 * 8192), 0)
        self.assertEqual((PAPER_Q_60 - 1) % (2 * 4096), 0)

    def test_rejects_12_base_strong_pseudoprime(self):
        # Smallest strong pseudoprime to first 12 primes (399165290221 * 798330580441)
        pseudoprime = 318665857834031151167461
        self.assertFalse(is_prime(pseudoprime))
        with self.assertRaises(ValueError):
            DPLMSSParams(
                n=4, t=2, m=1, u=6, k=3, N=2, q=pseudoprime,
                moduli=(101, 103, 107), ell=4, delta=1.0,
            )

    def test_rejects_non_byte_aligned_lambda(self):
        q = find_ntt_prime(24, 8)
        with self.assertRaises(ValueError):
            DPLMSSParams(
                n=4, t=2, m=1, u=6, k=3, N=8, q=q,
                moduli=(101, 103, 107), ell=4, delta=1.0, lambda_bits=129,
            )

    def test_ntt_vs_naive_60bit(self):
        rng = random.Random(42)
        for N in (8, 16, 64):
            a = [rng.randrange(0, PAPER_Q_60) for _ in range(N)]
            b = [rng.randrange(0, PAPER_Q_60) for _ in range(N)]
            c_naive = poly_mul_naive(a, b, PAPER_Q_60)
            c_ntt = poly_mul_ntt(a, b, PAPER_Q_60)
            self.assertEqual(c_ntt, c_naive)

    def test_matrix_inverse_60bit(self):
        rng = random.Random(123)
        n = 6
        M = [[rng.randrange(0, PAPER_Q_60) for _ in range(n)] for _ in range(n)]
        M_inv = mat_inv_mod(M, PAPER_Q_60)
        prod = mat_mul_mod(M, M_inv, PAPER_Q_60)
        expected = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
        self.assertEqual(prod, expected)

    def test_serialization_roundtrip(self):
        q = find_ntt_prime(60, 16)
        params = DPLMSSParams(
            n=4, t=3, m=2, u=9, k=3, N=16, q=q,
            moduli=(131101, 131111, 131113), ell=16, delta=1.0,
        )
        rng = random.Random(7)
        pp = setup(params, rng=rng)
        secrets_list = [[0.1 * i for i in range(9)], [-0.1 * i for i in range(9)]]
        dealer = share_gen(pp, secrets_list, rng=rng)

        for st in dealer.participant_states:
            blob, rep = serialize_participant_state(st, params)
            self.assertGreaterEqual(rep.serialized_bytes, rep.packed_payload_bytes)
            st2 = deserialize_participant_state(blob, params.n)
            self.assertEqual(st2, st)

        for desc in dealer.stage_descriptors:
            blob, _ = serialize_stage_descriptor(desc, params)
            desc2 = deserialize_stage_descriptor(blob)
            self.assertEqual(desc2, desc)

        ps = pseudo_share_gen(pp, dealer.participant_states[0], dealer.stage_descriptors[0])
        blob, _ = serialize_pseudo_share(ps, params)
        ps2 = deserialize_pseudo_share(blob)
        self.assertEqual(ps2, ps)


if __name__ == "__main__":
    unittest.main()
