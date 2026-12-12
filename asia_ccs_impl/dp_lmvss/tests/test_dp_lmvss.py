"""Comprehensive unit, algebraic, multi-stage, and active adversarial tests for DP-LMVSS."""

from __future__ import annotations

import math
import random
import unittest
from dataclasses import replace

from asia_ccs_impl.dp_lmvss.codec import decode_two_tier, encode_two_tier
from asia_ccs_impl.dp_lmvss.params import DEFAULT_P, DEFAULT_PSI_32, DPLMVSSParams, KEM_Q
from asia_ccs_impl.dp_lmvss.primitives import (
    bdlop_commit,
    bdlop_verify_opening,
    expand_bdlop_matrices_ntt,
    expand_kem_matrix_ntt,
    kem_decaps,
    kem_keygen,
    kem_multi_encaps,
    sample_cbd_eta,
    sample_discrete_gaussian_vec,
)
from asia_ccs_impl.dp_lmvss.protocol import (
    BDLOPCommitment,
    DealerComplaint,
    DualCodeProof,
    PseudoShare,
    StageDescriptor,
    compute_wire_sizes,
    keygen,
    pseudo_share_gen,
    raise_complaint,
    reconstruct,
    resolve_complaint,
    setup,
    stage_deal,
    verify_deal,
    verify_pseudo_share,
)
from asia_ccs_impl.dp_lmvss.ring import (
    build_rs_parity_check,
    kem_poly_mul,
    lagrange_weights_at_zero,
    poly_mul_p,
    poly_mul_schoolbook_mod,
)


class TestDPLMVSS(unittest.TestCase):
    def test_01_partial_ntt_matches_schoolbook_Rp(self) -> None:
        rng = random.Random(202701)
        a = [rng.randrange(0, DEFAULT_P) for _ in range(256)]
        b = [rng.randrange(0, DEFAULT_P) for _ in range(256)]
        got = poly_mul_p(a, b, DEFAULT_P, DEFAULT_PSI_32)
        exp = poly_mul_schoolbook_mod(a, b, DEFAULT_P)
        self.assertEqual(got, exp)

    def test_02_kem_ntt_matches_schoolbook_R3329(self) -> None:
        rng = random.Random(202702)
        a = [rng.randrange(0, KEM_Q) for _ in range(256)]
        b = [rng.randrange(0, KEM_Q) for _ in range(256)]
        got = kem_poly_mul(a, b)
        exp = poly_mul_schoolbook_mod(a, b, KEM_Q)
        self.assertEqual(got, exp)

    def test_03_rs_parity_check_and_lagrange(self) -> None:
        n, t, p = 8, 5, DEFAULT_P
        H = build_rs_parity_check(n, t, p)
        self.assertEqual(len(H), n - t)
        rng = random.Random(202703)
        coeffs = [rng.randrange(0, p) for _ in range(t)]
        shares = [sum(coeffs[d] * pow(j, d, p) for d in range(t)) % p for j in range(1, n + 1)]
        for row in H:
            self.assertEqual(sum(h * s for h, s in zip(row, shares)) % p, 0)
        subset = [2, 3, 5, 7, 8]
        w = lagrange_weights_at_zero(subset, p)
        rec = sum(wi * shares[pid - 1] for wi, pid in zip(w, subset)) % p
        self.assertEqual(rec, coeffs[0])

    def test_04_two_tier_codec_rep_p_high_half(self) -> None:
        params = DPLMVSSParams(n=5, t=3, u=192)
        # Force values near boundaries so CRT integer a_g spans both < p/2 and >= p/2
        rng = random.Random(202704)
        secret = [rng.uniform(-1.0, 1.0) for _ in range(192)]
        polys = encode_two_tier(secret, params)
        self.assertEqual(len(polys), 1)
        rec = decode_two_tier(polys, params)
        max_err = max(abs(a - b) for a, b in zip(secret, rec))
        self.assertLessEqual(max_err, 2.0 ** (-(params.ell + 1)))

    def test_05_multi_receiver_kem_exact_decaps(self) -> None:
        sid = b"\x11" * 32
        pp_hash = b"\x22" * 32
        A = expand_kem_matrix_ntt(sid, pp_hash, 3)
        pks, sks = [], []
        for j in range(8):
            pk, sk = kem_keygen(A, bytes([j]) * 32, 3, 2)
            pks.append(pk)
            sks.append(sk)
        keys = [bytes([(j * 37 + k) & 0xFF for k in range(32)]) for j in range(8)]
        u_all, vs = kem_multi_encaps(A, pks, keys, b"\x33" * 32, 3, 2)
        self.assertEqual(len(u_all), 8)
        for j in range(8):
            dec = kem_decaps(sks[j], u_all[j], vs[j], 3)
            self.assertEqual(dec, keys[j])

    def test_06_full_online_multistage_and_exhaustive_coalitions(self) -> None:
        params = DPLMVSSParams(n=5, t=3, u=192)
        pp = setup(params, sid=b"\xAA" * 32)
        kps = [keygen(pp, j, seed=bytes([j]) * 32) for j in range(1, 6)]
        pks = [kp.pk_ntt for kp in kps]

        rng = random.Random(202706)
        for stage_id in (1, 2, 3):
            secret = [rng.uniform(-1.0, 1.0) for _ in range(params.u)]
            desc = stage_deal(pp, pks, stage_id, secret, dealer_seed=bytes([10 + stage_id]) * 32)
            self.assertTrue(verify_deal(pp, desc))
            ps_list = [pseudo_share_gen(pp, kp, desc, verify_own=True) for kp in kps]
            for ps in ps_list:
                self.assertTrue(verify_pseudo_share(pp, desc, ps))

            # Check multiple coalitions including non-contiguous subsets
            for subset in ((0, 1, 2), (0, 2, 4), (1, 3, 4), (2, 3, 4)):
                rec = reconstruct(pp, desc, [ps_list[idx] for idx in subset], verify=True)
                max_err = max(abs(a - b) for a, b in zip(secret, rec))
                self.assertLessEqual(max_err, 2.0 ** (-(params.ell + 1)))

    def test_07_multiblock_B_gt_1(self) -> None:
        # u = 900, k = 3 -> L = 300 > N=256 -> B_blk = 2
        params = DPLMVSSParams(n=4, t=2, u=900)
        self.assertEqual(params.B_blk, 2)
        pp = setup(params, sid=b"\xBB" * 32)
        kps = [keygen(pp, j, seed=bytes([j]) * 32) for j in range(1, 5)]
        rng = random.Random(202707)
        secret = [rng.uniform(-1.0, 1.0) for _ in range(900)]
        desc = stage_deal(pp, [kp.pk_ntt for kp in kps], 1, secret, dealer_seed=b"\xCC" * 32)
        self.assertTrue(verify_deal(pp, desc))
        ps = [pseudo_share_gen(pp, kps[idx], desc) for idx in (1, 3)]
        rec = reconstruct(pp, desc, ps, verify=True)
        self.assertLessEqual(max(abs(a - b) for a, b in zip(secret, rec)), 2.0 ** (-17))

    def test_08_active_attack_malicious_participant_crt_bitflip(self) -> None:
        """Malicious participant flips 1 LSB of sigma_j (silent CRT corruption) -> caught with identifiable abort."""
        params = DPLMVSSParams(n=5, t=3, u=192)
        pp = setup(params, sid=b"\xDD" * 32)
        kps = [keygen(pp, j, seed=bytes([j]) * 32) for j in range(1, 6)]
        secret = [0.25] * 192
        desc = stage_deal(pp, [kp.pk_ntt for kp in kps], 1, secret, dealer_seed=b"\xEE" * 32)
        ps_list = [pseudo_share_gen(pp, kp, desc) for kp in kps[:3]]

        # Tamper 1 coefficient of P_2's sigma_polys
        bad_sigma = [list(poly) for poly in ps_list[1].sigma_polys]
        bad_sigma[0][0] = (bad_sigma[0][0] + 1) % params.p
        forged_ps = PseudoShare(
            participant_id=ps_list[1].participant_id,
            stage_id=ps_list[1].stage_id,
            sigma_polys=tuple(tuple(p) for p in bad_sigma),
            r_polys=ps_list[1].r_polys,
        )
        self.assertFalse(verify_pseudo_share(pp, desc, forged_ps))
        with self.assertRaises(ValueError) as ctx:
            reconstruct(pp, desc, [ps_list[0], forged_ps, ps_list[2]], verify=True)
        self.assertIn("P_2", str(ctx.exception))

    def test_09_active_attack_malicious_dealer_inconsistent_commitment(self) -> None:
        """Malicious dealer alters a commitment so shares no longer lie on degree < t polynomial -> verify_deal fails."""
        params = DPLMVSSParams(n=5, t=3, u=192)
        pp = setup(params, sid=b"\x12" * 32)
        kps = [keygen(pp, j, seed=bytes([j]) * 32) for j in range(1, 6)]
        secret = [-0.5] * 192
        desc = stage_deal(pp, [kp.pk_ntt for kp in kps], 1, secret, dealer_seed=b"\x34" * 32)
        self.assertTrue(verify_deal(pp, desc))

        # Corrupt commitment t2 of party 0
        bad_coms = list(desc.commitments)
        t2_0 = [list(poly) for poly in bad_coms[0].t2]
        t2_0[0][0] = (t2_0[0][0] + 1) % params.p
        bad_coms[0] = BDLOPCommitment(t1=bad_coms[0].t1, t2=tuple(tuple(p) for p in t2_0))
        bad_desc = StageDescriptor(
            stage_id=desc.stage_id,
            commitments=tuple(bad_coms),
            proof=desc.proof,
            kem_u=desc.kem_u,
            kem_v=desc.kem_v,
            dem_cts=desc.dem_cts,
        )
        self.assertFalse(verify_deal(pp, bad_desc))

    def test_10_cross_stage_and_cross_session_replay_rejected(self) -> None:
        params = DPLMVSSParams(n=4, t=2, u=192)
        pp1 = setup(params, sid=b"\x55" * 32)
        pp2 = setup(params, sid=b"\x66" * 32)
        kps1 = [keygen(pp1, j, seed=bytes([j]) * 32) for j in range(1, 5)]
        desc1 = stage_deal(pp1, [kp.pk_ntt for kp in kps1], 1, [0.1] * 192, dealer_seed=b"\x77" * 32)
        desc2 = stage_deal(pp1, [kp.pk_ntt for kp in kps1], 2, [0.2] * 192, dealer_seed=b"\x88" * 32)

        ps_stage1 = pseudo_share_gen(pp1, kps1[0], desc1)
        # Replaying stage-1 PS into stage-2 fails
        self.assertFalse(verify_pseudo_share(pp1, desc2, ps_stage1))
        # Replaying stage-1 descriptor into different session sid fails
        self.assertFalse(verify_deal(pp2, desc1))

    def test_11_wire_sizes_invariant_master_share(self) -> None:
        ws_small = compute_wire_sizes(DPLMVSSParams(n=8, t=5, u=192))
        ws_large = compute_wire_sizes(DPLMVSSParams(n=64, t=43, u=8192))
        # Master share is strictly constant (288 bytes) regardless of m, n, u!
        self.assertEqual(ws_small["master_share_bytes_per_party"], 288)
        self.assertEqual(ws_large["master_share_bytes_per_party"], 288)

    def test_12_rogue_key_and_per_receiver_isolation(self) -> None:
        """Per-receiver independent K-PKE-768 defeats 1-party rogue-key attacks (ePrint 2025/1655)."""
        params = DPLMVSSParams(n=5, t=3, u=192)
        pp = setup(params, sid=b"\x99" * 32)
        kps = [keygen(pp, j, seed=bytes([j]) * 32) for j in range(1, 6)]
        # Party 1 registers malicious constant-polynomial rogue key t_1 = (5, 25, 125)
        rogue_pk = tuple(tuple([val] * 256) for val in (5, 25, 125))
        pks = [rogue_pk] + [kp.pk_ntt for kp in kps[1:]]
        desc = stage_deal(pp, pks, 1, [0.3] * 192, dealer_seed=b"\x44" * 32)
        self.assertTrue(verify_deal(pp, desc))
        # Every receiver has an independent u_{i,j} (no shared ephemeral randomness r)
        for j in range(1, params.n):
            self.assertNotEqual(desc.kem_u[0], desc.kem_u[j])
        # Honest parties still decrypt and reconstruct cleanly
        ps_honest = [pseudo_share_gen(pp, kps[idx], desc, verify_own=True) for idx in (1, 2, 3)]
        rec = reconstruct(pp, desc, ps_honest, verify=True)
        self.assertLessEqual(max(abs(v - 0.3) for v in rec), 2.0 ** (-17))

    def test_13_vss_complaint_resolution(self) -> None:
        """Malformed dealer ciphertext triggers Complaint_j; valid broadcast resolves, invalid identifies dealer."""
        params = DPLMVSSParams(n=5, t=3, u=192)
        pp = setup(params, sid=b"\xAB" * 32)
        kps = [keygen(pp, j, seed=bytes([j]) * 32) for j in range(1, 6)]
        desc = stage_deal(pp, [kp.pk_ntt for kp in kps], 1, [0.4] * 192, dealer_seed=b"\xCD" * 32)
        true_ps_1 = pseudo_share_gen(pp, kps[0], desc, verify_own=True)

        # Dealer corrupts P_1's DEM ciphertext while keeping VerifyDeal valid
        bad_dem = list(desc.dem_cts)
        corrupted = bytearray(bad_dem[0])
        corrupted[0] ^= 0xFF
        bad_dem[0] = bytes(corrupted)
        bad_desc = StageDescriptor(
            stage_id=desc.stage_id,
            commitments=desc.commitments,
            proof=desc.proof,
            kem_u=desc.kem_u,
            kem_v=desc.kem_v,
            dem_cts=tuple(bad_dem),
        )
        self.assertTrue(verify_deal(pp, bad_desc))
        complaint = raise_complaint(pp, kps[0], bad_desc)
        self.assertIsNotNone(complaint)
        assert complaint is not None
        self.assertEqual(complaint.participant_id, 1)

        # Case A: Dealer refuses or broadcasts invalid opening -> identifiable dealer abort
        ok_bad, res_bad = resolve_complaint(pp, bad_desc, complaint, None)
        self.assertFalse(ok_bad)
        self.assertIsNone(res_bad)

        # Case B: Dealer broadcasts valid opening -> accepted and usable for reconstruction
        ok_good, res_good = resolve_complaint(pp, bad_desc, complaint, true_ps_1)
        self.assertTrue(ok_good)
        self.assertEqual(res_good, true_ps_1)

    def test_14_exact_karney_discrete_gaussian_moments(self) -> None:
        """Empirical 1st/2nd moment sanity check (mean 0, std sigma) for Karney Alg. D + CKS20 sampler.

        Note: Exact distributional TVD = 0 under ideal coins is proved analytically (not by finite-sample moments).
        """
        sigma = 5000
        samples = sample_discrete_gaussian_vec(b"karney-test-seed-2027", 4000, sigma)
        self.assertEqual(len(samples), 4000)
        mean = sum(samples) / len(samples)
        var = sum((x - mean) ** 2 for x in samples) / (len(samples) - 1)
        # 5-sigma tolerance on sample mean and sample std
        self.assertLess(abs(mean), 5.0 * sigma / math.sqrt(len(samples)))
        self.assertAlmostEqual(math.sqrt(var) / sigma, 1.0, delta=0.06)

    def test_15_malicious_dealer_out_of_range_and_z_inf_rejected(self) -> None:
        """Malicious dealer sharing out-of-range secret or exceeding B_{z,inf} is rejected."""
        params = DPLMVSSParams(n=5, t=3, u=192, k=3, ell=16, delta=1.0, use_crt=True)
        # (a) Constant term 65537 (< M_crt, but decodes to 65537/65536 > 1.0 outside S_{16,1})
        bad_poly_1 = [[0] * params.N for _ in range(params.B_blk)]
        bad_poly_1[0][0] = 65537
        with self.assertRaises(ValueError):
            decode_two_tier(bad_poly_1, params)

        # (b) Constant term >= M_crt (wrapping modulo M_crt)
        bad_poly_2 = [[0] * params.N for _ in range(params.B_blk)]
        bad_poly_2[0][0] = params.M_crt + 5
        with self.assertRaises(ValueError):
            decode_two_tier(bad_poly_2, params)

        # (c) Non-zero unused tail ring coefficient (g >= L = 64)
        bad_poly_3 = [[0] * params.N for _ in range(params.B_blk)]
        bad_poly_3[0][params.L] = 1
        with self.assertRaises(ValueError):
            decode_two_tier(bad_poly_3, params)

        # (d) VerifyDeal rejects any z_j coordinate exceeding B_{z,inf} even if ||z_j||_2 <= B_z
        pp = setup(params, sid=b"\x33" * 32)
        kps = [keygen(pp, j, seed=bytes([j]) * 32) for j in range(1, params.n + 1)]
        pks = [kp.pk_ntt for kp in kps]
        desc = stage_deal(pp, pks, 1, [0.25] * params.u, dealer_seed=b"\x44" * 32)
        self.assertTrue(verify_deal(pp, desc))
        assert desc.proof is not None
        z_mod = [[list(poly) for poly in zj] for zj in desc.proof.z_list]
        z_mod[0][0][0] = params.B_z_inf_int + 1  # exceeds B_{z,inf} while ||z_0||_2 << B_z
        bad_proof = replace(
            desc.proof,
            z_list=tuple(tuple(tuple(poly) for poly in zj) for zj in z_mod),
        )
        bad_desc = replace(desc, proof=bad_proof)
        self.assertFalse(verify_deal(pp, bad_desc))


if __name__ == "__main__":
    unittest.main()
