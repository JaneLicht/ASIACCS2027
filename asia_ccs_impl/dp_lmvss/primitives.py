"""Cryptographic primitives for DP-LMVSS: SHAKE-256 domain separation, CBD_2, uMLWE-PKE, XOF-DEM, BDLOP."""

from __future__ import annotations

import hashlib
import struct
from typing import List, Sequence, Tuple

from .params import DPLMVSSParams, KEM_N, KEM_Q
from .ring import (
    kem_basemul,
    kem_intt,
    kem_ntt,
    partial_basemul_p,
    partial_intt_p_exact,
    partial_ntt_p,
    poly_add_mod,
    poly_sub_mod,
)


def domain_sep(sid: bytes, pp_hash: bytes, tag: bytes, *u64_args: int) -> bytes:
    """Prefix-free 64-bit domain separation bound to session ID and parameter hash."""
    parts = [
        struct.pack(">I", len(sid)),
        sid,
        struct.pack(">I", len(pp_hash)),
        pp_hash,
        struct.pack(">I", len(tag)),
        tag,
    ]
    for val in u64_args:
        parts.append(struct.pack(">Q", val))
    return b"".join(parts)


def shake256_bytes(data: bytes, out_len: int) -> bytes:
    xof = hashlib.shake_256()
    xof.update(data)
    return xof.digest(out_len)


def sample_cbd_eta(seed: bytes, length: int, eta: int = 2) -> List[int]:
    """Deterministic centered binomial CBD_eta in [-eta, eta] from SHAKE-256."""
    # Exact bit extraction: byte-stream LSB-first, 2*eta bits per coefficient (matches C++ identically)
    total_bits = length * 2 * eta
    raw = shake256_bytes(seed, (total_bits + 7) // 8)
    out: List[int] = []
    bit_pos = 0
    for _ in range(length):
        a = 0
        b = 0
        for _ in range(eta):
            a += (raw[bit_pos >> 3] >> (bit_pos & 7)) & 1
            bit_pos += 1
        for _ in range(eta):
            b += (raw[bit_pos >> 3] >> (bit_pos & 7)) & 1
            bit_pos += 1
        out.append(a - b)
    return out


def sample_uniform_mod_stream(seed: bytes, count: int, mod: int) -> List[int]:
    """Deterministic rejection sampling of `count` uniform elements in [0, mod) via SHAKE-256."""
    b_mod = mod.bit_length()
    byte_len = (b_mod + 7) // 8
    mask = (1 << b_mod) - 1
    out: List[int] = []
    block_idx = 0
    # Pull chunks deterministically with counter suffix (matches C++ identically)
    chunk_items = max(64, count + 32)
    while len(out) < count:
        raw = shake256_bytes(seed + struct.pack(">Q", block_idx), chunk_items * byte_len)
        block_idx += 1
        for off in range(0, len(raw), byte_len):
            val = int.from_bytes(raw[off : off + byte_len], "little") & mask
            if val < mod:
                out.append(val)
                if len(out) == count:
                    break
    return out


def sample_ternary_challenge(seed: bytes, N: int = 256, tau: int = 36) -> List[int]:
    """Dilithium-style Fisher-Yates deterministic sampling of ternary c in {-1,0,1}^N with ||c||_1 = tau."""
    raw = shake256_bytes(seed, 8 + 512)
    signs = int.from_bytes(raw[:8], "little")
    pos = 8
    c = [0] * N
    for i in range(N - tau, N):
        while True:
            if pos >= len(raw):
                raw = shake256_bytes(seed + struct.pack(">Q", pos), 512)
                pos = 0
            j = raw[pos]
            pos += 1
            if j <= i:
                break
        c[i] = c[j]
        c[j] = 1 if (signs & 1) == 0 else -1
        signs >>= 1
    return c


class ShakeBitStream:
    """Deterministic SHAKE-256 bit reservoir for exact integer sampling (bit-exact with C++17)."""

    def __init__(self, seed: bytes, chunk_bytes: int = 4096) -> None:
        self._seed = seed
        self._chunk_bytes = chunk_bytes
        self._blk = 0
        self._buf = b""
        self._pos = 0
        self._bit_buf = 0
        self._bit_cnt = 0

    def _next_byte(self) -> int:
        if self._pos >= len(self._buf):
            self._buf = shake256_bytes(self._seed + struct.pack(">Q", self._blk), self._chunk_bytes)
            self._blk += 1
            self._pos = 0
        b = self._buf[self._pos]
        self._pos += 1
        return b

    def next_bits(self, nbits: int) -> int:
        if nbits == 0:
            return 0
        if nbits <= 56:
            while self._bit_cnt < nbits:
                self._bit_buf |= self._next_byte() << self._bit_cnt
                self._bit_cnt += 8
            val = self._bit_buf & ((1 << nbits) - 1)
            self._bit_buf >>= nbits
            self._bit_cnt -= nbits
            return val
        lo = self.next_bits(32)
        hi = self.next_bits(nbits - 32)
        return lo | (hi << 32)

    def next_bit(self) -> int:
        if self._bit_cnt == 0:
            self._bit_buf = self._next_byte()
            self._bit_cnt = 8
        bit = self._bit_buf & 1
        self._bit_buf >>= 1
        self._bit_cnt -= 1
        return bit

    def uniform_below(self, bound: int) -> int:
        """Exact unbiased uniform integer in [0, bound) via rejection sampling."""
        if bound <= 1:
            return 0
        nbits = (bound - 1).bit_length()
        while True:
            val = self.next_bits(nbits)
            if val < bound:
                return val


def bernoulli_exp_unit(stream: ShakeBitStream, num: int, den: int) -> bool:
    """Exact Bernoulli(exp(-num / den)) for integers 0 <= num <= den (CKS20 Alg. 1)."""
    if num == 0:
        return True
    k = 1
    while True:
        if stream.uniform_below(k * den) >= num:
            break
        k += 1
    return (k & 1) == 1


def bernoulli_exp_exact(stream: ShakeBitStream, num: int, den: int) -> bool:
    """Exact Bernoulli(exp(-num / den)) for any integers num >= 0, den > 0 (zero float)."""
    q, r = divmod(num, den)
    for _ in range(q):
        if not bernoulli_exp_unit(stream, 1, 1):
            return False
    return bernoulli_exp_unit(stream, r, den)


def sample_discrete_gaussian_vec(seed: bytes, count: int, sigma: int) -> List[int]:
    """Pure-integer Karney (2016) Alg. D + CKS20 BernoulliExp discrete Gaussian sampler.

    Uses zero floating-point or libm calls. Under an ideal independent uniform bit tape,
    the algorithm outputs exact D_{Z, sigma} (statistical TVD = 0). Under a finite 256-bit
    SHAKE-256 seed, the deterministic output replaces ideal coins via a computational
    XOF-PRF / QROM-O2H transition (Theorem 2). Bit-for-bit aligned with C++17.
    """
    s = int(sigma)
    if s < 1:
        raise ValueError("sigma must be a positive integer")
    stream = ShakeBitStream(seed, chunk_bytes=4096)
    two_s2 = 2 * s * s
    out: List[int] = []
    while len(out) < count:
        # 1. Sample k >= 0 from half-normal base D_{Z>=0, 1} (Karney Alg. G)
        while True:
            k = 0
            while bernoulli_exp_unit(stream, 1, 2):
                k += 1
            ok = True
            for _ in range(k * (k - 1)):
                if not bernoulli_exp_unit(stream, 1, 2):
                    ok = False
                    break
            if ok:
                break
        # 2. Sample uniform j in [0, s - 1] and accept w.p. exp(-j*(2*k*s + j) / (2*s^2))
        j = stream.uniform_below(s)
        if not bernoulli_exp_exact(stream, j * (2 * k * s + j), two_s2):
            continue
        # 3. Sample sign; reject negative zero to avoid double-counting 0
        sign = stream.next_bit()
        if sign == 1 and k == 0 and j == 0:
            continue
        mag = k * s + j
        out.append(-mag if sign == 1 else mag)
    return out


# ---------------------------------------------------------------------------
# Custom Uncompressed Per-Receiver MLWE PKE (uMLWE-PKE; instantiated with the
# ML-KEM-768 ring/module parameters N=256, q_k=3329, d_k=3, eta=2, without
# ciphertext compression, per-key matrix resampling, or the FO transform)
# ---------------------------------------------------------------------------


def expand_kem_matrix_ntt(sid: bytes, pp_hash: bytes, d_kem: int) -> List[List[List[int]]]:
    """Expand public d_kem x d_kem matrix A_k directly in ML-KEM NTT domain."""
    A_ntt: List[List[List[int]]] = []
    for r in range(d_kem):
        row: List[List[int]] = []
        for c in range(d_kem):
            seed = domain_sep(sid, pp_hash, b"A_kem", r, c)
            row.append(sample_uniform_mod_stream(seed, KEM_N, KEM_Q))
        A_ntt.append(row)
    return A_ntt


def kem_keygen(
    A_ntt: Sequence[Sequence[Sequence[int]]],
    sk_seed: bytes,
    d_kem: int = 3,
    eta: int = 2,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Return (pk_ntt = A_k * s + e in NTT domain, sk_ntt = s in NTT domain)."""
    s_ntt: List[List[int]] = []
    e_ntt: List[List[int]] = []
    for idx in range(d_kem):
        s_poly = [v % KEM_Q for v in sample_cbd_eta(sk_seed + b"s" + bytes([idx]), KEM_N, eta)]
        e_poly = [v % KEM_Q for v in sample_cbd_eta(sk_seed + b"e" + bytes([idx]), KEM_N, eta)]
        s_ntt.append(kem_ntt(s_poly))
        e_ntt.append(kem_ntt(e_poly))

    t_ntt: List[List[int]] = []
    for r in range(d_kem):
        acc = list(e_ntt[r])
        for c in range(d_kem):
            acc = poly_add_mod(acc, kem_basemul(A_ntt[r][c], s_ntt[c]), KEM_Q)
        t_ntt.append(acc)
    return t_ntt, s_ntt


def _encode_key_poly(key32: bytes) -> List[int]:
    """Encode 256-bit key into R_{3329} via bit -> round(q/2) = 1665."""
    half_q = (KEM_Q + 1) // 2  # 1665
    out = [0] * 256
    for i in range(256):
        bit = (key32[i >> 3] >> (i & 7)) & 1
        out[i] = half_q if bit else 0
    return out


def _decode_key_poly(poly: Sequence[int]) -> bytes:
    """Decode R_{3329} noisy polynomial back into 32-byte key (nearest to 0 vs 1665)."""
    out = bytearray(32)
    q = KEM_Q
    for i in range(256):
        v = poly[i] % q
        # Distance to q/2 (1665): bit=1 iff v in [q/4, 3q/4] = [833, 2496]
        if 833 <= v <= 2496:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def kem_multi_encaps(
    A_ntt: Sequence[Sequence[Sequence[int]]],
    pks_ntt: Sequence[Sequence[Sequence[int]]],
    keys32: Sequence[bytes],
    enc_seed: bytes,
    d_kem: int = 3,
    eta: int = 2,
) -> Tuple[List[List[List[int]]], List[List[int]]]:
    """Independent per-receiver uncompressed IND-CPA K-PKE-768 encapsulation.

    Each receiver j receives fresh independent MLWE randomness (r_{i,j}, e_{i,j,0}, e_{i,j}),
    preventing rogue-key and multi-party noise-collusion attacks that break shared-u schemes.
    Returns (u_polys_per_party [n x d_kem x 256], v_polys [n x 256]).
    """
    u_all: List[List[List[int]]] = []
    v_polys: List[List[int]] = []
    for j, (pk_j, key_j) in enumerate(zip(pks_ntt, keys32)):
        j_tag = struct.pack(">I", j)
        r_ntt = [
            kem_ntt(
                [
                    v % KEM_Q
                    for v in sample_cbd_eta(enc_seed + b"r" + j_tag + bytes([idx]), KEM_N, eta)
                ]
            )
            for idx in range(d_kem)
        ]
        e0 = [
            [
                v % KEM_Q
                for v in sample_cbd_eta(enc_seed + b"e0" + j_tag + bytes([idx]), KEM_N, eta)
            ]
            for idx in range(d_kem)
        ]
        # Independent u_j = A^T * r_j + e_{j,0}
        u_j: List[List[int]] = []
        for c in range(d_kem):
            acc = [0] * KEM_N
            for row in range(d_kem):
                acc = poly_add_mod(acc, kem_basemul(A_ntt[row][c], r_ntt[row]), KEM_Q)
            u_j.append(poly_add_mod(kem_intt(acc), e0[c], KEM_Q))
        u_all.append(u_j)

        # v_j = t_j^T * r_j + e_j + round(q/2) * K_j
        acc = [0] * KEM_N
        for idx in range(d_kem):
            acc = poly_add_mod(acc, kem_basemul(pk_j[idx], r_ntt[idx]), KEM_Q)
        ej = [v % KEM_Q for v in sample_cbd_eta(enc_seed + b"ej" + j_tag, KEM_N, eta)]
        msg_poly = _encode_key_poly(key_j)
        vj = poly_add_mod(poly_add_mod(kem_intt(acc), ej, KEM_Q), msg_poly, KEM_Q)
        v_polys.append(vj)

    return u_all, v_polys


def kem_decaps(
    sk_ntt: Sequence[Sequence[int]],
    u_polys: Sequence[Sequence[int]],
    v_poly: Sequence[int],
    d_kem: int = 3,
) -> bytes:
    """Decapsulate 256-bit key K_{i,j} = Decode(v_j - s_j^T * u)."""
    acc = [0] * KEM_N
    for idx in range(d_kem):
        u_ntt_idx = kem_ntt(u_polys[idx])
        acc = poly_add_mod(acc, kem_basemul(sk_ntt[idx], u_ntt_idx), KEM_Q)
    diff = poly_sub_mod(v_poly, kem_intt(acc), KEM_Q)
    return _decode_key_poly(diff)


def dem_xor(
    sid: bytes,
    pp_hash: bytes,
    stage_id: int,
    participant_id: int,
    key32: bytes,
    data: bytes,
) -> bytes:
    """Domain-separated SHAKE-256 stream cipher (XOF-DEM)."""
    mask_seed = domain_sep(sid, pp_hash, b"dem", stage_id, participant_id) + key32
    pad = shake256_bytes(mask_seed, len(data))
    return bytes(a ^ b for a, b in zip(data, pad))


# ---------------------------------------------------------------------------
# Amortized Vector BDLOP Commitment over R_p
#   A_1 = [ I_kappa | A_{1,2} | A_{1,3} ]  (kappa x m_com)
#   A_2 = [ 0       | I_{B}   | A_{2,3} ]  (B_blk x m_com)
# ---------------------------------------------------------------------------


def expand_bdlop_matrices_ntt(
    sid: bytes,
    pp_hash: bytes,
    params: DPLMVSSParams,
) -> Tuple[List[List[List[int]]], List[List[List[int]]]]:
    """Expand BDLOP random submatrices A_{1,2..3} (kappa x (B_blk+d_hide)) and A_{2,3} (B_blk x d_hide) in partial-NTT domain."""
    p = params.p
    N = params.N
    kappa = params.kappa
    B = params.B_blk
    d_hide = params.d_hide

    A1_rem_ntt: List[List[List[int]]] = []
    for r in range(kappa):
        row: List[List[int]] = []
        for c in range(B + d_hide):
            seed = domain_sep(sid, pp_hash, b"A1_bdlop", r, c)
            row.append(sample_uniform_mod_stream(seed, N, p))
        A1_rem_ntt.append(row)

    A2_rem_ntt: List[List[List[int]]] = []
    for r in range(B):
        row = []
        for c in range(d_hide):
            seed = domain_sep(sid, pp_hash, b"A2_bdlop", r, c)
            row.append(sample_uniform_mod_stream(seed, N, p))
        A2_rem_ntt.append(row)

    return A1_rem_ntt, A2_rem_ntt


def bdlop_eval_A1(
    A1_rem_ntt: Sequence[Sequence[Sequence[int]]],
    r_polys: Sequence[Sequence[int]],
    params: DPLMVSSParams,
) -> List[List[int]]:
    """Compute t_1 = A_1 * r = r[0:kappa] + A1_rem * r[kappa:] mod p."""
    p = params.p
    psi = params.psi_32
    kappa = params.kappa
    r_rem_ntt = [partial_ntt_p(r_polys[kappa + c], p, psi) for c in range(len(r_polys) - kappa)]

    t1: List[List[int]] = []
    for row_idx in range(kappa):
        acc_ntt = [0] * params.N
        for c, rc_ntt in enumerate(r_rem_ntt):
            prod = partial_basemul_p(A1_rem_ntt[row_idx][c], rc_ntt, p, psi)
            acc_ntt = poly_add_mod(acc_ntt, prod, p)
        acc = partial_intt_p_exact(acc_ntt, p, psi)
        t1.append(poly_add_mod(r_polys[row_idx], acc, p))
    return t1


def bdlop_eval_A2(
    A2_rem_ntt: Sequence[Sequence[Sequence[int]]],
    r_polys: Sequence[Sequence[int]],
    params: DPLMVSSParams,
) -> List[List[int]]:
    """Compute A_2 * r = r[kappa:kappa+B] + A2_rem * r[kappa+B:] mod p."""
    p = params.p
    psi = params.psi_32
    kappa = params.kappa
    B = params.B_blk
    r_tail_ntt = [partial_ntt_p(r_polys[kappa + B + c], p, psi) for c in range(params.d_hide)]

    out: List[List[int]] = []
    for row_idx in range(B):
        acc_ntt = [0] * params.N
        for c, rc_ntt in enumerate(r_tail_ntt):
            prod = partial_basemul_p(A2_rem_ntt[row_idx][c], rc_ntt, p, psi)
            acc_ntt = poly_add_mod(acc_ntt, prod, p)
        acc = partial_intt_p_exact(acc_ntt, p, psi)
        out.append(poly_add_mod(r_polys[kappa + row_idx], acc, p))
    return out


def bdlop_commit(
    A1_rem_ntt: Sequence[Sequence[Sequence[int]]],
    A2_rem_ntt: Sequence[Sequence[Sequence[int]]],
    msg_polys: Sequence[Sequence[int]],
    r_polys: Sequence[Sequence[int]],
    params: DPLMVSSParams,
) -> Tuple[List[List[int]], List[List[int]]]:
    """Compute amortized BDLOP commitment (t_1, t_2) to msg_polys (length B_blk)."""
    p = params.p
    t1 = bdlop_eval_A1(A1_rem_ntt, r_polys, params)
    a2r = bdlop_eval_A2(A2_rem_ntt, r_polys, params)
    t2 = [poly_add_mod(a2r[b], msg_polys[b], p) for b in range(params.B_blk)]
    return t1, t2


def bdlop_verify_opening(
    A1_rem_ntt: Sequence[Sequence[Sequence[int]]],
    A2_rem_ntt: Sequence[Sequence[Sequence[int]]],
    t1: Sequence[Sequence[int]],
    t2: Sequence[Sequence[int]],
    msg_polys: Sequence[Sequence[int]],
    r_polys: Sequence[Sequence[int]],
    params: DPLMVSSParams,
) -> bool:
    """Verify BDLOP opening (msg_polys, r_polys) with strict infinity & l2 norm bounds."""
    if len(r_polys) != params.m_com or len(msg_polys) != params.B_blk:
        return False
    sq_norm = 0
    for poly in r_polys:
        if len(poly) != params.N:
            return False
        for coeff in poly:
            if abs(coeff) > params.eta_com:
                return False
            sq_norm += coeff * coeff
    if sq_norm > params.B_r_sq_int:
        return False

    calc_t1, calc_t2 = bdlop_commit(A1_rem_ntt, A2_rem_ntt, msg_polys, r_polys, params)
    return calc_t1 == [list(v) for v in t1] and calc_t2 == [list(v) for v in t2]
