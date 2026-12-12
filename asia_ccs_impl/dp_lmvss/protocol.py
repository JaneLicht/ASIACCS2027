"""Core DP-LMVSS protocol: Setup, KeyGen, StageDeal, VerifyDeal, PseudoShareGen, VerifyPseudoShare, Reconstruct."""

from __future__ import annotations

import hashlib
import math
import secrets
import struct
from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple, Union

from .codec import Number, decode_two_tier, encode_two_tier
from .params import DPLMVSSParams, KEM_ZETA
from .primitives import (
    ShakeBitStream,
    bdlop_commit,
    bdlop_eval_A1,
    bdlop_eval_A2,
    bdlop_verify_opening,
    bernoulli_exp_exact,
    dem_xor,
    domain_sep,
    expand_bdlop_matrices_ntt,
    expand_kem_matrix_ntt,
    kem_decaps,
    kem_keygen,
    kem_multi_encaps,
    sample_cbd_eta,
    sample_discrete_gaussian_vec,
    sample_ternary_challenge,
    sample_uniform_mod_stream,
    shake256_bytes,
)
from .ring import (
    build_rs_parity_check,
    lagrange_weights_at_zero,
    partial_basemul_p,
    partial_intt_p_exact,
    partial_ntt_p,
    poly_add_mod,
    poly_mul_exact_int,
    poly_sub_mod,
)


@dataclass(frozen=True)
class PublicParameters:
    params: DPLMVSSParams
    sid: bytes
    pp_hash: bytes
    A_kem_ntt: Tuple[Tuple[Tuple[int, ...], ...], ...]
    A1_rem_ntt: Tuple[Tuple[Tuple[int, ...], ...], ...]
    A2_rem_ntt: Tuple[Tuple[Tuple[int, ...], ...], ...]
    H_rs: Tuple[Tuple[int, ...], ...]  # (n - t) x n parity-check matrix over Z_p


@dataclass(frozen=True)
class ParticipantKeyPair:
    participant_id: int  # 1-indexed in [1, n]
    pk_ntt: Tuple[Tuple[int, ...], ...]  # d_kem x 256 over Z_{3329}
    sk_ntt: Tuple[Tuple[int, ...], ...]  # d_kem x 256 over Z_{3329}


@dataclass(frozen=True)
class BDLOPCommitment:
    t1: Tuple[Tuple[int, ...], ...]  # kappa x 256
    t2: Tuple[Tuple[int, ...], ...]  # B_blk x 256


@dataclass(frozen=True)
class DualCodeProof:
    c: Tuple[int, ...]  # length 256 in {-1, 0, 1}, ||c||_1 = tau
    z_list: Tuple[Tuple[Tuple[int, ...], ...], ...]  # n x m_com x 256 signed ints
    attempts: int


@dataclass(frozen=True)
class StageDescriptor:
    stage_id: int
    commitments: Tuple[BDLOPCommitment, ...]  # length n
    proof: Optional[DualCodeProof]  # None iff t == n
    kem_u: Tuple[Tuple[Tuple[int, ...], ...], ...]  # n x d_kem x 256 over Z_{3329}
    kem_v: Tuple[Tuple[int, ...], ...]  # n x 256 over Z_{3329}
    dem_cts: Tuple[bytes, ...]  # length n


@dataclass(frozen=True)
class PseudoShare:
    participant_id: int
    stage_id: int
    sigma_polys: Tuple[Tuple[int, ...], ...]  # B_blk x 256 over Z_p
    r_polys: Tuple[Tuple[int, ...], ...]  # m_com x 256 in [-eta_com, eta_com]


@dataclass(frozen=True)
class DealerComplaint:
    """Authenticated VSS complaint raised by P_j when decrypted opening fails BDLOP VerifyPS."""

    participant_id: int
    stage_id: int
    com_hash: bytes


# ---------------------------------------------------------------------------
# Bit-Packing Helpers for DEM Plaintext & Fiat-Shamir Transcript Hashing
# ---------------------------------------------------------------------------


def _pack_bits(values: Sequence[int], bits_per_val: int) -> bytes:
    """LSB-first bit-packer (matches C++ implementation identically)."""
    total_bits = len(values) * bits_per_val
    out = bytearray((total_bits + 7) // 8)
    bit_pos = 0
    mask = (1 << bits_per_val) - 1
    for v in values:
        val = v & mask
        rem = bits_per_val
        while rem > 0:
            byte_idx = bit_pos >> 3
            bit_off = bit_pos & 7
            take = min(rem, 8 - bit_off)
            out[byte_idx] |= (val & ((1 << take) - 1)) << bit_off
            val >>= take
            bit_pos += take
            rem -= take
    return bytes(out)


def _unpack_bits(data: bytes, count: int, bits_per_val: int) -> List[int]:
    out: List[int] = []
    bit_pos = 0
    for _ in range(count):
        val = 0
        filled = 0
        rem = bits_per_val
        while rem > 0:
            byte_idx = bit_pos >> 3
            bit_off = bit_pos & 7
            take = min(rem, 8 - bit_off)
            chunk = (data[byte_idx] >> bit_off) & ((1 << take) - 1)
            val |= chunk << filled
            filled += take
            bit_pos += take
            rem -= take
        out.append(val)
    return out


def pack_opening_plaintext(
    sigma_polys: Sequence[Sequence[int]],
    r_polys: Sequence[Sequence[int]],
    params: DPLMVSSParams,
) -> bytes:
    """Bit-pack (sigma_polys in [0, p), r_polys in [-eta_com, eta_com]) into exact bytes."""
    sigma_flat = [int(c) % params.p for poly in sigma_polys for c in poly]
    r_flat = [int(c) + params.eta_com for poly in r_polys for c in poly]
    # r in [-2, 2] -> shifted [0, 4] fits in 3 bits; sigma fits in b_p=52 bits
    return _pack_bits(sigma_flat, params.b_p) + _pack_bits(r_flat, 3)


def unpack_opening_plaintext(
    data: bytes, params: DPLMVSSParams
) -> Tuple[List[List[int]], List[List[int]]]:
    n_sigma = params.B_blk * params.N
    n_r = params.m_com * params.N
    sigma_bytes = (n_sigma * params.b_p + 7) // 8
    r_bytes = (n_r * 3 + 7) // 8
    if len(data) != sigma_bytes + r_bytes:
        raise ValueError("Invalid plaintext byte length")
    sigma_flat = _unpack_bits(data[:sigma_bytes], n_sigma, params.b_p)
    r_flat = [v - params.eta_com for v in _unpack_bits(data[sigma_bytes:], n_r, 3)]
    sigma_polys = [sigma_flat[b * params.N : (b + 1) * params.N] for b in range(params.B_blk)]
    r_polys = [r_flat[m * params.N : (m + 1) * params.N] for m in range(params.m_com)]
    return sigma_polys, r_polys


def _hash_commitments(commitments: Sequence[BDLOPCommitment]) -> bytes:
    h = hashlib.shake_256()
    for com in commitments:
        for poly in com.t1:
            for v in poly:
                h.update(struct.pack("<Q", v))
        for poly in com.t2:
            for v in poly:
                h.update(struct.pack("<Q", v))
    return h.digest(32)


def _derive_dual_check_scalars(
    pp: PublicParameters,
    stage_id: int,
    com_hash: bytes,
) -> List[List[List[int]]]:
    """Derive s_chk independent random combinations h[q][beta][j] = sum_r rho[q][beta][r] * H[r][j] mod p."""
    params = pp.params
    n = params.n
    n_minus_t = n - params.t
    B = params.B_blk
    p = params.p
    s_chk = params.dual_checks

    seed = domain_sep(pp.sid, pp.pp_hash, b"dual_rho", stage_id) + com_hash
    rho_flat = sample_uniform_mod_stream(seed, s_chk * B * n_minus_t, p)

    h_scalars: List[List[List[int]]] = []
    idx = 0
    for _q in range(s_chk):
        q_mat: List[List[int]] = []
        for _b in range(B):
            rho_vec = rho_flat[idx : idx + n_minus_t]
            idx += n_minus_t
            row = [0] * n
            for r in range(n_minus_t):
                rv = rho_vec[r]
                H_r = pp.H_rs[r]
                for j in range(n):
                    row[j] = (row[j] + rv * H_r[j]) % p
            q_mat.append(row)
        h_scalars.append(q_mat)
    return h_scalars


def _hash_dual_scalars(h_scalars: Sequence[Sequence[Sequence[int]]]) -> bytes:
    """Hash derived dual-check scalars to explicitly bind dual_rho into sigma_chal."""
    h = hashlib.shake_256()
    for q_mat in h_scalars:
        for row in q_mat:
            for v in row:
                h.update(struct.pack("<Q", v))
    return h.digest(32)


def _derive_challenge(
    pp: PublicParameters,
    stage_id: int,
    com_hash: bytes,
    rho_hash: bytes,
    w1_list: Sequence[Sequence[Sequence[int]]],
    w_lin_list: Sequence[Sequence[int]],
) -> List[int]:
    h = hashlib.shake_256()
    h.update(domain_sep(pp.sid, pp.pp_hash, b"sigma_chal", stage_id))
    h.update(com_hash)
    h.update(rho_hash)
    for w1_j in w1_list:
        for poly in w1_j:
            for v in poly:
                h.update(struct.pack("<Q", v))
    for w_q in w_lin_list:
        for v in w_q:
            h.update(struct.pack("<Q", v))
    chal_seed = h.digest(32)
    return sample_ternary_challenge(chal_seed, pp.params.N, pp.params.tau_chal)


def _compute_pp_hash(params: DPLMVSSParams, sid: bytes) -> bytes:
    """DP-LMVSS-PP-v2: big-endian uint64 fields, except binary64 delta."""
    if not 0 <= params.ell < 64 or not math.isfinite(params.delta) or params.delta < 0:
        raise ValueError("Invalid grid parameters")
    h = hashlib.shake_256(b"DP-LMVSS-PP-v2")
    h.update(struct.pack(">Q", len(sid)))
    h.update(sid)
    h.update(struct.pack(">8Qd", params.n, params.t, params.u, params.k, params.N,
                         params.p, params.psi_32, params.ell, params.delta or 0.0))
    for value in (
        params.max_quant_int, int(params.use_crt), params.seed_bytes,
        params.q_kem, params.d_kem, params.eta_kem, KEM_ZETA,
        params.kappa, params.d_hide, params.eta_com,
        params.tau_chal, params.dual_checks, params.alpha_rej,
        len(params.crt_moduli), *params.crt_moduli,
    ):
        h.update(struct.pack(">Q", value))
    return h.digest(32)


# ---------------------------------------------------------------------------
# Protocol Algorithms
# ---------------------------------------------------------------------------


def setup(params: DPLMVSSParams, sid: Optional[bytes] = None) -> PublicParameters:
    """Initialize public parameters and expand MLWE-KEM, BDLOP, and RS parity-check matrices."""
    if sid is None:
        sid = secrets.token_bytes(params.seed_bytes)
    if len(sid) < params.seed_bytes:
        raise ValueError(f"sid must be at least {params.seed_bytes} bytes")
    pp_hash = _compute_pp_hash(params, sid)
    A_kem = expand_kem_matrix_ntt(sid, pp_hash, params.d_kem)
    A1_rem, A2_rem = expand_bdlop_matrices_ntt(sid, pp_hash, params)
    H_rs = build_rs_parity_check(params.n, params.t, params.p)

    return PublicParameters(
        params=params,
        sid=sid,
        pp_hash=pp_hash,
        A_kem_ntt=tuple(tuple(tuple(p) for p in row) for row in A_kem),
        A1_rem_ntt=tuple(tuple(tuple(p) for p in row) for row in A1_rem),
        A2_rem_ntt=tuple(tuple(tuple(p) for p in row) for row in A2_rem),
        H_rs=tuple(tuple(row) for row in H_rs),
    )


def keygen(
    pp: PublicParameters,
    participant_id: int,
    seed: Optional[bytes] = None,
) -> ParticipantKeyPair:
    """Independent participant key generation (zero private dealer-to-party channel required)."""
    if not (1 <= participant_id <= pp.params.n):
        raise ValueError(f"participant_id must be in [1, {pp.params.n}]")
    if seed is None:
        seed = secrets.token_bytes(pp.params.seed_bytes)
    sk_seed = domain_sep(pp.sid, pp.pp_hash, b"keygen", participant_id) + seed
    pk_ntt, sk_ntt = kem_keygen(pp.A_kem_ntt, sk_seed, pp.params.d_kem, pp.params.eta_kem)
    return ParticipantKeyPair(
        participant_id=participant_id,
        pk_ntt=tuple(tuple(p) for p in pk_ntt),
        sk_ntt=tuple(tuple(p) for p in sk_ntt),
    )


def _sample_bdlop_randomness(seed: bytes, params: DPLMVSSParams) -> List[List[int]]:
    """Sample r_{i,j} in CBD_{eta_com}^{m_com x N} satisfying ||r_{i,j}||_2^2 <= B_r_sq_int."""
    b_r_sq = params.B_r_sq_int
    ctr = 0
    while True:
        raw_seed = seed + struct.pack(">Q", ctr)
        ctr += 1
        flat = sample_cbd_eta(raw_seed, params.m_com * params.N, params.eta_com)
        sq = sum(v * v for v in flat)
        if sq <= b_r_sq:
            return [flat[m * params.N : (m + 1) * params.N] for m in range(params.m_com)]


def stage_deal(
    pp: PublicParameters,
    pks_ntt: Sequence[Sequence[Sequence[int]]],
    stage_id: int,
    secret_vec: Sequence[Number],
    dealer_seed: Optional[bytes] = None,
) -> StageDescriptor:
    """Online StageDeal: Two-tier pack -> Ring-SIMD Shamir -> BDLOP -> Dual-Code ZKP -> Multi-Receiver KEM-DEM."""
    params = pp.params
    n = params.n
    t = params.t
    p = params.p
    N = params.N
    B = params.B_blk
    if len(pks_ntt) != n:
        raise ValueError(f"Expected {n} public keys, got {len(pks_ntt)}")
    if stage_id < 1:
        raise ValueError("stage_id must be >= 1")
    if dealer_seed is None:
        dealer_seed = secrets.token_bytes(params.seed_bytes)

    # 1. Two-Tier Packing (IntCRT -> B_blk polynomials in R_p)
    secret_polys = encode_two_tier(secret_vec, params)

    # 2. Ring-SIMD (t, n) Shamir Sharing over R_p at scalar evaluation points alpha_j = j
    # sigma_all[j][beta] = F_beta(j) in R_p
    sigma_all: List[List[List[int]]] = [[None] * B for _ in range(n)]  # type: ignore
    for beta in range(B):
        # Sample t-1 random polynomials in R_p
        coeffs_polys: List[List[int]] = [secret_polys[beta]]
        if t > 1:
            coeff_seed = domain_sep(pp.sid, pp.pp_hash, b"shamir", stage_id, beta) + dealer_seed
            rand_vals = sample_uniform_mod_stream(coeff_seed, (t - 1) * N, p)
            for ell in range(1, t):
                coeffs_polys.append(rand_vals[(ell - 1) * N : ell * N])
        for j in range(1, n + 1):
            # Horner evaluation at scalar j over all N=256 coefficients in parallel
            acc = list(coeffs_polys[t - 1])
            for ell in range(t - 2, -1, -1):
                c_poly = coeffs_polys[ell]
                acc = [(acc[idx] * j + c_poly[idx]) % p for idx in range(N)]
            sigma_all[j - 1][beta] = acc

    # 3. Amortized Vector BDLOP Commitments per party
    r_all: List[List[List[int]]] = []
    commitments: List[BDLOPCommitment] = []
    for j in range(1, n + 1):
        r_seed = domain_sep(pp.sid, pp.pp_hash, b"bdlop_r", stage_id, j) + dealer_seed
        r_j = _sample_bdlop_randomness(r_seed, params)
        r_all.append(r_j)
        t1, t2 = bdlop_commit(pp.A1_rem_ntt, pp.A2_rem_ntt, sigma_all[j - 1], r_j, params)
        commitments.append(
            BDLOPCommitment(
                t1=tuple(tuple(poly) for poly in t1),
                t2=tuple(tuple(poly) for poly in t2),
            )
        )

    com_hash = _hash_commitments(commitments)

    # 4. Non-Interactive Dual-Code Linear Consistency Proof (when t < n)
    proof: Optional[DualCodeProof] = None
    if t < n:
        h_scalars = _derive_dual_check_scalars(pp, stage_id, com_hash)
        rho_hash = _hash_dual_scalars(h_scalars)
        sigma_y_int = params.sigma_y_int
        alpha_int = int(params.alpha_rej)
        B_z_sq = params.B_z_sq_int
        B_z_inf = params.B_z_inf_int
        sig2 = sigma_y_int * sigma_y_int
        alpha2 = alpha_int * alpha_int
        B_den = 2 * alpha2 * sig2
        M_base = (24 * alpha_int + 1) * sig2

        attempt = 0
        while True:
            attempt += 1
            # Sample masking vectors y_j from exact D_{Z, sigma_y_int}^{m_com x N} via Karney Alg. D
            y_all: List[List[List[int]]] = []
            w1_list: List[List[List[int]]] = []
            w_lin_list: List[List[int]] = [[0] * N for _ in range(params.dual_checks)]

            for j in range(n):
                y_seed = (
                    domain_sep(pp.sid, pp.pp_hash, b"sigma_y", stage_id, attempt, j + 1)
                    + dealer_seed
                )
                y_flat = sample_discrete_gaussian_vec(y_seed, params.m_com * N, sigma_y_int)
                y_j = [y_flat[m * N : (m + 1) * N] for m in range(params.m_com)]
                y_all.append(y_j)
                y_j_mod = [[v % p for v in poly] for poly in y_j]
                w1_list.append(bdlop_eval_A1(pp.A1_rem_ntt, y_j_mod, params))
                a2_yj = bdlop_eval_A2(pp.A2_rem_ntt, y_j_mod, params)
                for q_idx in range(params.dual_checks):
                    w_q = w_lin_list[q_idx]
                    for beta in range(B):
                        h_val = h_scalars[q_idx][beta][j]
                        if h_val == 0:
                            continue
                        a2_b = a2_yj[beta]
                        for c_idx in range(N):
                            w_q[c_idx] = (w_q[c_idx] + h_val * a2_b[c_idx]) % p

            c_chal = _derive_challenge(pp, stage_id, com_hash, rho_hash, w1_list, w_lin_list)

            # Compute z_j = y_j + c * r_{i,j} over Z and exact integer Lyubashevsky rejection
            z_all: List[List[List[int]]] = []
            dot_zcR = 0
            norm2_cR = 0
            norm_ok = True
            for j in range(n):
                z_j: List[List[int]] = []
                sq_zj = 0
                for m_idx in range(params.m_com):
                    cr_poly = poly_mul_exact_int(c_chal, r_all[j][m_idx])
                    y_poly = y_all[j][m_idx]
                    z_poly = [y_poly[k] + cr_poly[k] for k in range(N)]
                    z_j.append(z_poly)
                    for k in range(N):
                        zv = z_poly[k]
                        if abs(zv) > B_z_inf:
                            norm_ok = False
                            break
                        crv = cr_poly[k]
                        sq_zj += zv * zv
                        dot_zcR += zv * crv
                        norm2_cR += crv * crv
                    if not norm_ok:
                        break
                if not norm_ok or sq_zj > B_z_sq:
                    norm_ok = False
                    break
                z_all.append(z_j)

            if not norm_ok:
                continue

            # Exact integer Bernoulli-exp rejection: accept w.p. min(1, exp(-A_num / B_den))
            A_num = M_base + alpha2 * (2 * dot_zcR - norm2_cR)
            u_seed = domain_sep(pp.sid, pp.pp_hash, b"sigma_u", stage_id, attempt) + dealer_seed
            if A_num <= 0 or bernoulli_exp_exact(ShakeBitStream(u_seed, chunk_bytes=256), A_num, B_den):
                proof = DualCodeProof(
                    c=tuple(c_chal),
                    z_list=tuple(tuple(tuple(poly) for poly in z_j) for z_j in z_all),
                    attempts=attempt,
                )
                break

    # 5. Independent Per-Receiver K-PKE-768 + XOF-DEM Encryption
    keys32 = [
        shake256_bytes(
            domain_sep(pp.sid, pp.pp_hash, b"kem_key", stage_id, j + 1) + dealer_seed, 32
        )
        for j in range(n)
    ]
    enc_seed = domain_sep(pp.sid, pp.pp_hash, b"kem_enc", stage_id) + dealer_seed
    u_polys, v_polys = kem_multi_encaps(
        pp.A_kem_ntt, pks_ntt, keys32, enc_seed, params.d_kem, params.eta_kem
    )

    dem_cts: List[bytes] = []
    for j in range(n):
        pt = pack_opening_plaintext(sigma_all[j], r_all[j], params)
        ct = dem_xor(pp.sid, pp.pp_hash, stage_id, j + 1, keys32[j], pt)
        dem_cts.append(ct)

    return StageDescriptor(
        stage_id=stage_id,
        commitments=tuple(commitments),
        proof=proof,
        kem_u=tuple(tuple(tuple(poly) for poly in u_j) for u_j in u_polys),
        kem_v=tuple(tuple(poly) for poly in v_polys),
        dem_cts=tuple(dem_cts),
    )


def verify_deal(pp: PublicParameters, desc: StageDescriptor) -> bool:
    """Public non-interactive dealer consistency verification (checks Dual-Code Sigma-Protocol)."""
    params = pp.params
    n = params.n
    p = params.p
    N = params.N
    B = params.B_blk
    psi = params.psi_32

    if len(desc.commitments) != n or len(desc.kem_u) != n or len(desc.kem_v) != n or len(desc.dem_cts) != n:
        return False
    if params.t == n:
        return desc.proof is None
    if desc.proof is None:
        return False

    proof = desc.proof
    if len(proof.c) != N or len(proof.z_list) != n:
        return False
    # Check c is ternary with ||c||_1 == tau
    if sum(abs(v) for v in proof.c) != params.tau_chal or any(v not in (-1, 0, 1) for v in proof.c):
        return False

    com_hash = _hash_commitments(desc.commitments)
    h_scalars = _derive_dual_check_scalars(pp, desc.stage_id, com_hash)
    rho_hash = _hash_dual_scalars(h_scalars)

    c_mod = [v % p for v in proof.c]
    c_ntt = partial_ntt_p(c_mod, p, psi)

    w1_list: List[List[List[int]]] = []
    w_lin_list: List[List[int]] = [[0] * N for _ in range(params.dual_checks)]

    for j in range(n):
        z_j = proof.z_list[j]
        if len(z_j) != params.m_com:
            return False
        sq_zj = 0
        B_z_inf = params.B_z_inf_int
        for poly in z_j:
            if len(poly) != N:
                return False
            for v in poly:
                if abs(v) > B_z_inf:
                    return False
                sq_zj += v * v
        if sq_zj > params.B_z_sq_int:
            return False

        z_j_mod = [[v % p for v in poly] for poly in z_j]
        a1_zj = bdlop_eval_A1(pp.A1_rem_ntt, z_j_mod, params)
        a2_zj = bdlop_eval_A2(pp.A2_rem_ntt, z_j_mod, params)
        com_j = desc.commitments[j]

        # Recompute w_{1,j} = A_1 * z_j - c * t_{1,j} mod p
        w1_j: List[List[int]] = []
        for k_idx in range(params.kappa):
            c_t1 = partial_intt_p_exact(
                partial_basemul_p(c_ntt, partial_ntt_p(com_j.t1[k_idx], p, psi), p, psi), p, psi
            )
            w1_j.append(poly_sub_mod(a1_zj[k_idx], c_t1, p))
        w1_list.append(w1_j)

        # Accumulate w_lin^{(q)} = sum_{beta, j} h_{q,beta,j} * (a_{2,beta}^T z_j - c * t_{2,j}^{(beta)})
        diff_t2: List[List[int]] = []
        for beta in range(B):
            c_t2 = partial_intt_p_exact(
                partial_basemul_p(c_ntt, partial_ntt_p(com_j.t2[beta], p, psi), p, psi), p, psi
            )
            diff_t2.append(poly_sub_mod(a2_zj[beta], c_t2, p))

        for q_idx in range(params.dual_checks):
            w_q = w_lin_list[q_idx]
            for beta in range(B):
                h_val = h_scalars[q_idx][beta][j]
                if h_val == 0:
                    continue
                d_b = diff_t2[beta]
                for c_idx in range(N):
                    w_q[c_idx] = (w_q[c_idx] + h_val * d_b[c_idx]) % p

    expected_c = _derive_challenge(pp, desc.stage_id, com_hash, rho_hash, w1_list, w_lin_list)
    return list(proof.c) == expected_c


def pseudo_share_gen(
    pp: PublicParameters,
    keypair: ParticipantKeyPair,
    desc: StageDescriptor,
    verify_own: bool = True,
) -> PseudoShare:
    """Participant decrypts stage opening via invariant MLWE secret key and verifies against C_{i,j}."""
    j = keypair.participant_id
    j_idx = j - 1
    params = pp.params

    key32 = kem_decaps(keypair.sk_ntt, desc.kem_u[j_idx], desc.kem_v[j_idx], params.d_kem)
    pt = dem_xor(pp.sid, pp.pp_hash, desc.stage_id, j, key32, desc.dem_cts[j_idx])
    sigma_polys, r_polys = unpack_opening_plaintext(pt, params)

    ps = PseudoShare(
        participant_id=j,
        stage_id=desc.stage_id,
        sigma_polys=tuple(tuple(poly) for poly in sigma_polys),
        r_polys=tuple(tuple(poly) for poly in r_polys),
    )
    if verify_own and not verify_pseudo_share(pp, desc, ps):
        raise ValueError(f"Dealer complaint: decrypted opening for P_{j} failed BDLOP verification")
    return ps


def raise_complaint(
    pp: PublicParameters,
    keypair: ParticipantKeyPair,
    desc: StageDescriptor,
) -> Optional[DealerComplaint]:
    """Return a DealerComplaint iff P_j's decrypted opening fails BDLOP VerifyPS (else None)."""
    try:
        pseudo_share_gen(pp, keypair, desc, verify_own=True)
        return None
    except ValueError:
        return DealerComplaint(
            participant_id=keypair.participant_id,
            stage_id=desc.stage_id,
            com_hash=_hash_commitments(desc.commitments),
        )


def resolve_complaint(
    pp: PublicParameters,
    desc: StageDescriptor,
    complaint: DealerComplaint,
    dealer_broadcast_opening: Optional[PseudoShare],
) -> Tuple[bool, Optional[PseudoShare]]:
    """Public VSS broadcast-on-complaint resolution.

    Upon an authenticated complaint from P_j, the dealer must broadcast P_j's plaintext opening
    (sigma_{i,j}, r_{i,j}) (never revealing long-term s_j). Any verifier checks VerifyPS:
    - Returns (True, opening) if the broadcast opening is valid for (stage_id, participant_id).
    - Returns (False, None) if missing or invalid -> publicly identifiable malicious dealer abort.
    """
    if complaint.stage_id != desc.stage_id:
        return False, None
    if complaint.com_hash != _hash_commitments(desc.commitments):
        return False, None
    if dealer_broadcast_opening is None:
        return False, None
    if (
        dealer_broadcast_opening.participant_id != complaint.participant_id
        or dealer_broadcast_opening.stage_id != desc.stage_id
    ):
        return False, None
    if not verify_pseudo_share(pp, desc, dealer_broadcast_opening):
        return False, None
    return True, dealer_broadcast_opening


def verify_pseudo_share(
    pp: PublicParameters,
    desc: StageDescriptor,
    ps: PseudoShare,
) -> bool:
    """Microsecond public verification of participant pseudo-share against C_{i,j} (identifiable abort)."""
    params = pp.params
    if ps.stage_id != desc.stage_id:
        return False
    if not (1 <= ps.participant_id <= params.n):
        return False
    com_j = desc.commitments[ps.participant_id - 1]
    return bdlop_verify_opening(
        pp.A1_rem_ntt,
        pp.A2_rem_ntt,
        com_j.t1,
        com_j.t2,
        ps.sigma_polys,
        ps.r_polys,
        params,
    )


@lru_cache(maxsize=16)
def _cached_weights(pids: Tuple[int, ...], p: int) -> Tuple[int, ...]:
    """Only cache immutable, locally computed weights for this ordered set."""
    return tuple(lagrange_weights_at_zero(pids, p))


def reconstruct(
    pp: PublicParameters,
    desc: StageDescriptor,
    pseudo_shares: Sequence[PseudoShare],
    verify: bool = True,
    precomputed_weights: Optional[Sequence[int]] = None,
) -> List[Union[int, float]]:
    """Verify pseudo-shares -> O(t^2 + Lt) Lagrange combination -> rep_p + IntCRT decode."""
    params = pp.params
    t = params.t
    p = params.p
    N = params.N
    B = params.B_blk

    if len(pseudo_shares) < t:
        raise ValueError(f"Need at least t={t} pseudo-shares, got {len(pseudo_shares)}")

    selected = list(pseudo_shares[:t])
    pids = tuple(ps.participant_id for ps in selected)
    if any(type(pid) is not int or not 1 <= pid <= params.n for pid in pids):
        raise ValueError("Invalid participant_id in pseudo-shares")
    if any(ps.stage_id != desc.stage_id or len(ps.sigma_polys) != B for ps in selected):
        raise ValueError("Invalid pseudo-share stage or block count")
    if precomputed_weights is None:
        weights = lagrange_weights_at_zero(pids, p)
    else:
        weights = _cached_weights(pids, p)
        if tuple(precomputed_weights) != weights:
            raise ValueError("Invalid precomputed Lagrange weights")

    if verify:
        for ps in selected:
            if not verify_pseudo_share(pp, desc, ps):
                raise ValueError(
                    f"Active cheating detected: invalid pseudo-share from participant P_{ps.participant_id}"
                )

    # Direct Lagrange linear combination over R_p (zero matrix inversion!)
    secret_polys: List[List[int]] = []
    for beta in range(B):
        acc = [0] * N
        for ell in range(t):
            w = weights[ell]
            sig = selected[ell].sigma_polys[beta]
            for c_idx in range(N):
                acc[c_idx] = (acc[c_idx] + w * sig[c_idx]) % p
        secret_polys.append(acc)

    return decode_two_tier(secret_polys, params)


def compute_wire_sizes(params: DPLMVSSParams) -> Dict[str, int]:
    """Exact bit-packed wire byte counts for DP-LMVSS (excluding small framing headers)."""
    N = params.N
    n = params.n
    B = params.B_blk
    b_p = params.b_p  # 52 bits
    poly_p_bytes = (N * b_p + 7) // 8  # 1664 bytes

    # Participant invariant long-term master share: sk in CBD_2^{d_kem x 256} (3 bits/coeff)
    sk_bytes = (params.d_kem * N * 3 + 7) // 8  # 288 bytes (constant! independent of m, n, u!)
    pk_bytes = (params.d_kem * N * 12 + 7) // 8  # 1152 bytes (12 bits mod 3329)

    # Per-stage BDLOP commitments: n * (kappa + B_blk) polynomials over Z_p
    com_bytes = n * (params.kappa + B) * poly_p_bytes

    # Per-stage Dual-Code proof: c (32-byte seed) + n * m_com * 256 ints (exact w_z-bit fixed-width)
    z_bits = params.z_bits
    proof_bytes = 0 if params.t == n else (32 + (n * params.m_com * N * z_bits + 7) // 8)

    # Per-stage Custom Uncompressed Per-Receiver uMLWE-PKE + XOF-DEM:
    # u_j: d_kem * 256 * 12 bits = 1152 B/party; v_j: 256 * 12 bits = 384 B/party -> 1536*n B
    kem_bytes = n * ((params.d_kem * N * 12 + 7) // 8 + (N * 12 + 7) // 8)
    opening_bytes = (B * N * b_p + 7) // 8 + (params.m_com * N * 3 + 7) // 8
    dem_bytes = n * opening_bytes

    return {
        "master_share_bytes_per_party": sk_bytes,
        "public_key_bytes_per_party": pk_bytes,
        "stage_commitments_bytes": com_bytes,
        "stage_proof_bytes": proof_bytes,
        "stage_kem_bytes": kem_bytes,
        "stage_dem_bytes": dem_bytes,
        "stage_public_total_bytes": com_bytes + proof_bytes + kem_bytes + dem_bytes,
        "pseudoshare_bytes_per_party": opening_bytes,
    }
