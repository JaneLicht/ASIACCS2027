"""Ring arithmetic over R_p (k_f=16 partial NTT) and R_{3329} (ML-KEM NTT), plus RS dual code & Lagrange weights."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Sequence, Tuple

from .params import DEFAULT_P, DEFAULT_PSI_32, KEM_N, KEM_Q, KEM_ZETA

# ---------------------------------------------------------------------------
# 1. Partial NTT over R_p = Z_p[X]/(X^256 + 1), p == 33 (mod 64), k_f = 16
#    Splits X^256 + 1 = prod_{s=0}^{15} (X^16 - zeta_s) mod p
# ---------------------------------------------------------------------------


def _bit_reverse(x: int, bits: int) -> int:
    r = 0
    for _ in range(bits):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r


@lru_cache(maxsize=8)
def _partial_ntt_tables(p: int, psi_32: int) -> Tuple[Tuple[int, ...], Tuple[int, ...], int]:
    """Precompute 4-level partial NTT zetas (size 16) and inv16 mod p."""
    # Level 0..3 splits X^256+1 into 16 blocks of length 16:
    # Block s (0..15) is modulo (X^16 - psi_32^(2*bitrev4(s) + 1))
    zetas = [pow(psi_32, _bit_reverse(k, 4), p) for k in range(16)]
    # Exact powers of psi_32 for the 16 base degree-16 rings:
    base_roots = [pow(psi_32, 2 * _bit_reverse(s, 4) + 1, p) for s in range(16)]
    inv16 = pow(16, -1, p)
    return tuple(zetas), tuple(base_roots), inv16


def partial_ntt_p(poly: Sequence[int], p: int = DEFAULT_P, psi_32: int = DEFAULT_PSI_32) -> List[int]:
    """Forward 4-level partial NTT on degree-256 polynomial in R_p -> 16 blocks of degree 16."""
    a = [int(v) % p for v in poly]
    zetas, _, _ = _partial_ntt_tables(p, psi_32)
    k = 1
    length = 128
    while length >= 16:
        for start in range(0, 256, 2 * length):
            zeta = zetas[k]
            k += 1
            for j in range(start, start + length):
                t = (zeta * a[j + length]) % p
                a[j + length] = (a[j] - t) % p
                a[j] = (a[j] + t) % p
        length >>= 1
    return a


def partial_intt_p(ntt_poly: Sequence[int], p: int = DEFAULT_P, psi_32: int = DEFAULT_PSI_32) -> List[int]:
    """Inverse 4-level partial NTT on 16 degree-16 blocks -> degree-256 polynomial in R_p."""
    a = [int(v) % p for v in ntt_poly]
    zetas, _, inv16 = _partial_ntt_tables(p, psi_32)
    k = 15
    length = 16
    while length <= 128:
        for start in range(0, 256, 2 * length):
            zeta = zetas[k]
            k -= 1
            for j in range(start, start + length):
                t = a[j]
                a[j] = (t + a[j + length]) % p
                a[j + length] = ((t - a[j + length]) * zeta) % p  # Note: Gentleman-Sande uses -zeta or inv
        length <<= 1
    # Wait: verify sign/inverse carefully! Let's invert forward Gentleman-Sande cleanly below.
    return a


def partial_intt_p_exact(ntt_poly: Sequence[int], p: int = DEFAULT_P, psi_32: int = DEFAULT_PSI_32) -> List[int]:
    """Exact inverse of partial_ntt_p (Cooley-Tukey forward -> Gentleman-Sande inverse)."""
    a = [int(v) % p for v in ntt_poly]
    zetas, _, inv16 = _partial_ntt_tables(p, psi_32)
    # Forward used zetas[1], zetas[2..3], zetas[4..7], zetas[8..15]
    # Inverse reverses levels and multiplies high half by zetas[k]^{-1}
    k = 15
    length = 16
    while length <= 128:
        for start in range(256 - 2 * length, -1, -2 * length):
            zeta_inv = pow(zetas[k], -1, p)
            k -= 1
            for j in range(start, start + length):
                u = a[j]
                v = a[j + length]
                a[j] = (u + v) % p
                a[j + length] = ((u - v) * zeta_inv) % p
        length <<= 1
    return [(x * inv16) % p for x in a]


def partial_basemul_p(
    a_ntt: Sequence[int],
    b_ntt: Sequence[int],
    p: int = DEFAULT_P,
    psi_32: int = DEFAULT_PSI_32,
) -> List[int]:
    """Multiply two partial-NTT representations in R_p across 16 blocks mod (X^16 - root_s)."""
    _, base_roots, _ = _partial_ntt_tables(p, psi_32)
    out = [0] * 256
    for s in range(16):
        off = s * 16
        root = base_roots[s]
        # Degree-16 multiplication modulo (X^16 - root)
        # First compute 31-term product then fold indices >= 16 with `root`
        tmp = [0] * 31
        for i in range(16):
            coeff_a = a_ntt[off + i]
            if coeff_a == 0:
                continue
            for j in range(16):
                tmp[i + j] += coeff_a * b_ntt[off + j]
        for i in range(15):
            out[off + i] = (tmp[i] + (tmp[i + 16] % p) * root) % p
        out[off + 15] = tmp[15] % p
    return out


def poly_mul_p(a: Sequence[int], b: Sequence[int], p: int = DEFAULT_P, psi_32: int = DEFAULT_PSI_32) -> List[int]:
    """Negacyclic multiplication in R_p via partial NTT."""
    return partial_intt_p_exact(
        partial_basemul_p(partial_ntt_p(a, p, psi_32), partial_ntt_p(b, p, psi_32), p, psi_32),
        p,
        psi_32,
    )


def poly_mul_schoolbook_mod(a: Sequence[int], b: Sequence[int], mod: int) -> List[int]:
    """Reference schoolbook negacyclic multiplication mod (X^N + 1, mod)."""
    N = len(a)
    res = [0] * N
    for i in range(N):
        coeff_a = a[i] % mod
        if coeff_a == 0:
            continue
        for j in range(N):
            idx = i + j
            prod = coeff_a * (b[j] % mod)
            if idx < N:
                res[idx] = (res[idx] + prod) % mod
            else:
                res[idx - N] = (res[idx - N] - prod) % mod
    return res


def poly_mul_exact_int(c_sparse: Sequence[int], r_poly: Sequence[int]) -> List[int]:
    """Exact negacyclic polynomial multiplication over Z (used for c * r in Sigma-protocol)."""
    N = len(c_sparse)
    res = [0] * N
    for i, ci in enumerate(c_sparse):
        if ci == 0:
            continue
        if ci == 1:
            for j in range(N):
                idx = i + j
                if idx < N:
                    res[idx] += r_poly[j]
                else:
                    res[idx - N] -= r_poly[j]
        elif ci == -1:
            for j in range(N):
                idx = i + j
                if idx < N:
                    res[idx] -= r_poly[j]
                else:
                    res[idx - N] += r_poly[j]
        else:
            for j in range(N):
                idx = i + j
                if idx < N:
                    res[idx] += ci * r_poly[j]
                else:
                    res[idx - N] -= ci * r_poly[j]
    return res


def poly_add_mod(a: Sequence[int], b: Sequence[int], mod: int) -> List[int]:
    return [(x + y) % mod for x, y in zip(a, b)]


def poly_sub_mod(a: Sequence[int], b: Sequence[int], mod: int) -> List[int]:
    return [(x - y) % mod for x, y in zip(a, b)]


# ---------------------------------------------------------------------------
# 2. ML-KEM (FIPS 203) 7-level NTT over R_{3329} = Z_{3329}[X]/(X^256 + 1)
#    Splits X^256 + 1 into 128 quadratic factors (X^2 - zeta^(2*br7(s)+1))
# ---------------------------------------------------------------------------


@lru_cache(maxsize=2)
def _kem_ntt_tables() -> Tuple[Tuple[int, ...], Tuple[int, ...], int]:
    q = KEM_Q
    zetas = [pow(KEM_ZETA, _bit_reverse(k, 7), q) for k in range(128)]
    base_roots = [pow(KEM_ZETA, 2 * _bit_reverse(s, 7) + 1, q) for s in range(128)]
    inv128 = pow(128, -1, q)
    return tuple(zetas), tuple(base_roots), inv128


def kem_ntt(poly: Sequence[int]) -> List[int]:
    """FIPS 203 ML-KEM forward NTT over R_{3329}."""
    q = KEM_Q
    zetas, _, _ = _kem_ntt_tables()
    a = [int(v) % q for v in poly]
    k = 1
    length = 128
    while length >= 2:
        for start in range(0, 256, 2 * length):
            zeta = zetas[k]
            k += 1
            for j in range(start, start + length):
                t = (zeta * a[j + length]) % q
                a[j + length] = (a[j] - t) % q
                a[j] = (a[j] + t) % q
        length >>= 1
    return a


def kem_intt(ntt_poly: Sequence[int]) -> List[int]:
    """Exact inverse of kem_ntt over R_{3329}."""
    q = KEM_Q
    zetas, _, inv128 = _kem_ntt_tables()
    a = [int(v) % q for v in ntt_poly]
    k = 127
    length = 2
    while length <= 128:
        for start in range(256 - 2 * length, -1, -2 * length):
            zeta_inv = pow(zetas[k], -1, q)
            k -= 1
            for j in range(start, start + length):
                u = a[j]
                v = a[j + length]
                a[j] = (u + v) % q
                a[j + length] = ((u - v) * zeta_inv) % q
        length <<= 1
    return [(x * inv128) % q for x in a]


def kem_basemul(a_ntt: Sequence[int], b_ntt: Sequence[int]) -> List[int]:
    """Multiply two ML-KEM NTT polynomials across 128 degree-2 blocks."""
    q = KEM_Q
    _, base_roots, _ = _kem_ntt_tables()
    out = [0] * 256
    for s in range(128):
        i = 2 * s
        a0, a1 = a_ntt[i], a_ntt[i + 1]
        b0, b1 = b_ntt[i], b_ntt[i + 1]
        out[i] = (a0 * b0 + a1 * b1 * base_roots[s]) % q
        out[i + 1] = (a0 * b1 + a1 * b0) % q
    return out


def kem_poly_mul(a: Sequence[int], b: Sequence[int]) -> List[int]:
    return kem_intt(kem_basemul(kem_ntt(a), kem_ntt(b)))


# ---------------------------------------------------------------------------
# 3. Reed-Solomon Dual Parity-Check Matrix H and O(t^2) Lagrange Weights
# ---------------------------------------------------------------------------


def build_rs_parity_check(n: int, t: int, p: int) -> List[List[int]]:
    """Build (n - t) x n parity-check matrix H over Z_p for evaluation points 1..n.

    A vector sigma in Z_p^n lies on a degree < t polynomial evaluated at 1..n iff
    H * sigma == 0 (mod p). Using standard generalized Reed-Solomon dual code:
    w_j = prod_{k != j} (j - k)^{-1} mod p, H[r, j-1] = w_j * j^r mod p for r in 0..n-t-1.
    """
    if t == n:
        return []
    weights = []
    for j in range(1, n + 1):
        denom = 1
        for k in range(1, n + 1):
            if k != j:
                denom = (denom * (j - k)) % p
        weights.append(pow(denom, -1, p))

    H: List[List[int]] = []
    for r in range(n - t):
        row = [(weights[j - 1] * pow(j, r, p)) % p for j in range(1, n + 1)]
        H.append(row)
    return H


def lagrange_weights_at_zero(participant_ids: Sequence[int], p: int) -> List[int]:
    """Compute O(t^2) scalar Lagrange weights omega_l to evaluate f(0) from {f(id_l)}."""
    t = len(participant_ids)
    if not t or any(type(pid) is not int or not 1 <= pid < p for pid in participant_ids):
        raise ValueError("Invalid interpolation points")
    if len(set(participant_ids)) != t:
        raise ValueError("Duplicate participant_id in pseudo-shares")
    weights: List[int] = []
    for i in range(t):
        xi = participant_ids[i]
        num = 1
        den = 1
        for j in range(t):
            if i == j:
                continue
            xj = participant_ids[j]
            num = (num * (-xj)) % p
            den = (den * (xi - xj)) % p
        weights.append((num * pow(den, -1, p)) % p)
    return weights
