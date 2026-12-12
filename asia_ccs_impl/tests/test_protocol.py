"""End-to-end protocol, security boundary, invariant, and baseline tests."""

import inspect
import itertools
import random
import unittest

from asia_ccs_impl.baselines import (
    pack_compact_base,
    shift_pseudo_share_gen,
    shift_share_gen,
    unpack_compact_base,
)
from asia_ccs_impl.field import mat_mul_mod
from asia_ccs_impl.masks import eval_stage_mask, expand_public_M2
from asia_ccs_impl.params import DPLMSSParams, find_ntt_prime
from asia_ccs_impl.protocol import (
    ParticipantState,
    StageDescriptor,
    pseudo_share_gen,
    reconstruct,
    setup,
    share_distribution,
    share_gen,
)


class TestProtocol(unittest.TestCase):
    def _small_params(self, u: int = 9, N: int = 8, use_crt: bool = True) -> DPLMSSParams:
        q = find_ntt_prime(32, N)
        if use_crt:
            return DPLMSSParams(
                n=5, t=3, m=3, u=u, k=3, N=N, q=q,
                moduli=(101, 103, 107), ell=4, delta=1.0,
            )
        return DPLMSSParams(
            n=5, t=3, m=3, u=u, k=1, N=N, q=q,
            moduli=(101,), ell=4, delta=1.0, use_crt=False,
        )

    def test_participant_interface_isolation(self):
        """Ensure pseudo_share_gen cannot receive secrets, B_i, or other participants' states."""
        sig = inspect.signature(pseudo_share_gen)
        self.assertEqual(list(sig.parameters.keys()), ["pp", "participant_state", "stage_desc"])
        part_fields = set(ParticipantState.__dataclass_fields__.keys())
        self.assertEqual(part_fields, {"participant_id", "c_j1", "c_j2", "seed_j"})
        desc_fields = set(StageDescriptor.__dataclass_fields__.keys())
        self.assertEqual(desc_fields, {"stage_id", "M_i1"})

    def test_all_t_subsets_and_algebraic_invariant(self):
        """Test all C(5,3)=10 coalitions across 3 stages and verify M1*C1 + M2*C2 + Z == B*G."""
        params = self._small_params(u=9, N=8, use_crt=True)
        rng = random.Random(2027)
        pp = setup(params, rng=rng, verify_small_rank=True)
        secrets_list = [
            [round(((i * 3 + j) % 15 - 7) / 8.0, 3) for j in range(params.u)]
            for i in range(params.m)
        ]
        dealer = share_gen(pp, secrets_list, rng=rng, keep_B_for_test=True)
        part_map = share_distribution(dealer)

        for i in range(1, params.m + 1):
            desc = dealer.stage_descriptors[i - 1]
            # Verify M_{i,1} C_1 + M_{i,2} C_2 + Z_i == B_i G (mod q)
            M1_C1 = mat_mul_mod(desc.M_i1, dealer.C1, params.q)
            M2_full = expand_public_M2(pp.seed_M, i, 1, params.L, params.q)
            M2_C2 = mat_mul_mod(M2_full, dealer.C2, params.q)
            Z_cols = [
                eval_stage_mask(
                    part_map[j].c_j1, part_map[j].c_j2, i, part_map[j].seed_j,
                    params, pp.seed_H, pp.seed_prf,
                )
                for j in range(1, params.n + 1)
            ]
            BG = mat_mul_mod(dealer.B_matrices[i - 1], pp.G, params.q)
            for r in range(params.L):
                for c in range(params.n):
                    lhs = (M1_C1[r][c] + M2_C2[r][c] + Z_cols[c][r]) % params.q
                    self.assertEqual(lhs, BG[r][c])

            # Test all C(n, t) coalitions
            all_ps = {
                j: pseudo_share_gen(pp, part_map[j], desc)
                for j in range(1, params.n + 1)
            }
            for subset in itertools.combinations(range(1, params.n + 1), params.t):
                rec = reconstruct(pp, [all_ps[j] for j in subset])
                for orig, r_val in zip(secrets_list[i - 1], rec):
                    self.assertLessEqual(abs(orig - r_val), 1.0 / (2 * params.Q_ell) + 1e-12)

    def test_multiblock_L_greater_than_N(self):
        """Test full protocol when L > N (B_blk = 2)."""
        params = self._small_params(u=31, N=8, use_crt=True)  # L = 11 > 8
        self.assertEqual(params.B_blk, 2)
        rng = random.Random(99)
        pp = setup(params, rng=rng)
        secrets_list = [
            [((i + j) % 9 - 4) / 4.0 for j in range(params.u)]
            for i in range(params.m)
        ]
        dealer = share_gen(pp, secrets_list, rng=rng)
        part_map = share_distribution(dealer)
        for i in range(1, params.m + 1):
            desc = dealer.stage_descriptors[i - 1]
            ps_list = [pseudo_share_gen(pp, part_map[j], desc) for j in (1, 3, 5)]
            rec = reconstruct(pp, ps_list)
            for orig, r_val in zip(secrets_list[i - 1], rec):
                self.assertLessEqual(abs(orig - r_val), 1.0 / (2 * params.Q_ell) + 1e-12)

    def test_no_crt_and_baselines(self):
        """Test No-CRT DP-LMSS, Public-Shift PRG baseline, and Compact Base-B packing."""
        params_nocrt = self._small_params(u=9, N=8, use_crt=False)
        rng = random.Random(314)
        pp_nc = setup(params_nocrt, rng=rng)
        secrets_list = [[(j - 4) / 4.0 for j in range(9)] for _ in range(params_nocrt.m)]
        dealer_nc = share_gen(pp_nc, secrets_list, rng=rng)
        part_nc = share_distribution(dealer_nc)
        ps_nc = [
            pseudo_share_gen(pp_nc, part_nc[j], dealer_nc.stage_descriptors[0])
            for j in (2, 4, 5)
        ]
        rec_nc = reconstruct(pp_nc, ps_nc)
        for orig, r_val in zip(secrets_list[0], rec_nc):
            self.assertLessEqual(abs(orig - r_val), 1.0 / (2 * params_nocrt.Q_ell) + 1e-12)

        # Public-shift PRG baseline with CRT
        params_crt = self._small_params(u=9, N=8, use_crt=True)
        pp_crt = setup(params_crt, rng=rng)
        shift_dealer = shift_share_gen(pp_crt, secrets_list, rng=rng)
        ps_shift = [
            shift_pseudo_share_gen(pp_crt, shift_dealer.participant_states[j], shift_dealer.stage_descriptors[0])
            for j in (0, 2, 4)
        ]
        rec_shift = reconstruct(pp_crt, ps_shift)
        for orig, r_val in zip(secrets_list[0], rec_shift):
            self.assertLessEqual(abs(orig - r_val), 1.0 / (2 * params_crt.Q_ell) + 1e-12)

        # Compact base-B packing
        packed_b = pack_compact_base(secrets_list[0], params_crt, base_B=101)
        rec_b = unpack_compact_base(packed_b, params_crt, base_B=101)
        for orig, r_val in zip(secrets_list[0], rec_b):
            self.assertLessEqual(abs(orig - r_val), 1.0 / (2 * params_crt.Q_ell) + 1e-12)


if __name__ == "__main__":
    unittest.main()
