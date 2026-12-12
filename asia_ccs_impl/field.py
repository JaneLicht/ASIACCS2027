"""Exact finite-field Z_q and cyclotomic ring R_q = Z_q[x]/(x^N + 1) arithmetic."""

from __future__ import annotations

from functools import lru_cache
from typing import List, Sequence, Tuple


def add_mod(a: int, b: int, q: int) -> int:
    return (a + b) % q


def sub_mod(a: int, b: int, q: int) -> int:
    return (a - b) % q


def mul_mod(a: int, b: int, q: int) -> int:
    return (int(a) * int(b)) % q


def inv_mod(a: int, q: int) -> int:
    a_mod = int(a) % q
    if a_mod == 0:
        raise ZeroDivisionError("Cannot invert 0 modulo q")
    return pow(a_mod, -1, q)


def mat_vec_mul_mod(A: Sequence[Sequence[int]], x: Sequence[int], q: int) -> List[int]:
    """Compute A * x mod q using exact Python big-integer arithmetic."""
    out: List[int] = []
    for row in A:
        acc = 0
        for a_ij, x_j in zip(row, x):
            acc += int(a_ij) * int(x_j)
        out.append(acc % q)
    return out


def mat_mul_mod(A: Sequence[Sequence[int]], B: Sequence[Sequence[int]], q: int) -> List[List[int]]:
    """Compute A * B mod q using exact Python big-integer arithmetic."""
    if not A or not B:
        return []
    rows_a = len(A)
    cols_a = len(A[0])
    rows_b = len(B)
    cols_b = len(B[0])
    if cols_a != rows_b:
        raise ValueError(f"Incompatible matrix dimensions: ({rows_a}x{cols_a}) * ({rows_b}x{cols_b})")

    B_T = [[int(B[r][c]) for r in range(rows_b)] for c in range(cols_b)]
    C: List[List[int]] = []
    for i in range(rows_a):
        row_a = [int(v) for v in A[i]]
        row_c: List[int] = []
        for j in range(cols_b):
            col_b = B_T[j]
            acc = 0
            for a_ik, b_kj in zip(row_a, col_b):
                acc += a_ik * b_kj
            row_c.append(acc % q)
        C.append(row_c)
    return C


def mat_inv_mod(M: Sequence[Sequence[int]], q: int) -> List[List[int]]:
    """Compute M^{-1} mod q via Gauss-Jordan elimination over Z_q."""
    n = len(M)
    if n == 0 or any(len(row) != n for row in M):
        raise ValueError("Matrix must be non-empty and square")

    aug = [
        [int(M[i][j]) % q for j in range(n)] + [1 if i == j else 0 for j in range(n)]
        for i in range(n)
    ]

    for col in range(n):
        pivot = -1
        for row in range(col, n):
            if aug[row][col] != 0:
                pivot = row
                break
        if pivot == -1:
            raise ValueError("Matrix is singular modulo q")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]

        inv_piv = pow(aug[col][col], -1, q)
        piv_row = aug[col]
        for j in range(col, 2 * n):
            piv_row[j] = (piv_row[j] * inv_piv) % q

        for row in range(n):
            if row == col:
                continue
            factor = aug[row][col]
            if factor != 0:
                cur_row = aug[row]
                for j in range(col, 2 * n):
                    cur_row[j] = (cur_row[j] - factor * piv_row[j]) % q

    return [row[n:] for row in aug]


# ---------------------------------------------------------------------------
# Cyclotomic Ring R_q = Z_q[x] / (x^N + 1) Arithmetic (Naive & Negacyclic NTT)
# ---------------------------------------------------------------------------

def poly_add_mod(a: Sequence[int], b: Sequence[int], q: int) -> List[int]:
    return [(int(x) + int(y)) % q for x, y in zip(a, b)]


def poly_mul_naive(a: Sequence[int], b: Sequence[int], q: int) -> List[int]:
    """Exact schoolbook multiplication in Z_q[x]/(x^N + 1)."""
    N = len(a)
    if len(b) != N:
        raise ValueError("Polynomial lengths must match")
    res = [0] * N
    for i in range(N):
        coeff_a = int(a[i])
        if coeff_a == 0:
            continue
        for j in range(N):
            idx = i + j
            prod = coeff_a * int(b[j])
            if idx < N:
                res[idx] += prod
            else:
                res[idx - N] -= prod
    return [v % q for v in res]


def _factor_distinct_primes(n: int) -> List[int]:
    factors: List[int] = []
    d = 2
    temp = n
    while d * d <= temp:
        if temp % d == 0:
            factors.append(d)
            while temp % d == 0:
                temp //= d
        d += 1
    if temp > 1:
        factors.append(temp)
    return factors


@lru_cache(maxsize=16)
def _ntt_tables(N: int, q: int) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], int]:
    """Precompute bit-reversal and twiddle tables for negacyclic NTT mod (x^N + 1, q)."""
    if (q - 1) % (2 * N) != 0:
        raise ValueError(f"q={q} is not NTT-friendly for N={N}")
    phi_factors = _factor_distinct_primes(q - 1)

    # Find a primitive root g mod q
    g = 2
    while True:
        if all(pow(g, (q - 1) // p, q) != 1 for p in phi_factors):
            break
        g += 1

    psi = pow(g, (q - 1) // (2 * N), q)
    # Verify primitive 2N-th root: psi^N == q - 1 (mod q)
    assert pow(psi, N, q) == q - 1
    psi_inv = pow(psi, -1, q)
    n_inv = pow(N, -1, q)

    log_n = N.bit_length() - 1
    bit_rev = tuple(int(f"{i:0{log_n}b}"[::-1], 2) for i in range(N))

    psi_pows = [1] * N
    psi_inv_pows = [1] * N
    for i in range(1, N):
        psi_pows[i] = (psi_pows[i - 1] * psi) % q
        psi_inv_pows[i] = (psi_inv_pows[i - 1] * psi_inv) % q

    # Precompute twiddle factors for iterative Cooley-Tukey NTT
    return bit_rev, tuple(psi_pows), tuple(psi_inv_pows), n_inv, psi


def ntt_forward(a: Sequence[int], q: int) -> List[int]:
    """Negacyclic forward NTT of length N over Z_q."""
    N = len(a)
    bit_rev, psi_pows, _, _, _ = _ntt_tables(N, q)
    # Twist by psi^i and bit-reverse
    x = [0] * N
    for i in range(N):
        x[bit_rev[i]] = (int(a[i]) * psi_pows[i]) % q

    # Standard iterative Cooley-Tukey NTT using omega = psi^2
    # At stage m_len (half = m_len // 2), stride in psi_pows for omega^(N/m_len * k) is (N // half)
    half = 1
    while half < N:
        m_len = half << 1
        step = N // m_len  # omega = psi^2, so omega^(N/m_len) = psi^(2N/m_len) = psi^(N/half)
        w_step = psi_pows[(2 * step) % N] if (2 * step) < N else (q - 1)
        # Wait: psi^(2*step) when 2*step == N is psi^N = -1, only occurs when half=1 (m_len=2, step=N//2)
        if half == 1:
            w_step = q - 1
        for start in range(0, N, m_len):
            w = 1
            for j in range(half):
                u = x[start + j]
                v = (x[start + j + half] * w) % q
                x[start + j] = (u + v) % q
                x[start + j + half] = (u - v) % q
                w = (w * w_step) % q
        half = m_len
    return x


def ntt_inverse(a_hat: Sequence[int], q: int) -> List[int]:
    """Negacyclic inverse NTT of length N over Z_q."""
    N = len(a_hat)
    bit_rev, _, psi_inv_pows, n_inv, _ = _ntt_tables(N, q)
    x = [int(a_hat[bit_rev[i]]) % q for i in range(N)]

    half = 1
    while half < N:
        m_len = half << 1
        step = N // m_len
        if half == 1:
            w_step = q - 1
        else:
            w_step = psi_inv_pows[(2 * step) % N]
        for start in range(0, N, m_len):
            w = 1
            for j in range(half):
                u = x[start + j]
                v = (x[start + j + half] * w) % q
                x[start + j] = (u + v) % q
                x[start + j + half] = (u - v) % q
                w = (w * w_step) % q
        half = m_len

    # Untwist by psi^{-i} and scale by N^{-1}
    return [((x[i] * psi_inv_pows[i]) % q * n_inv) % q for i in range(N)]


def poly_mul_ntt(a: Sequence[int], b: Sequence[int], q: int) -> List[int]:
    """Multiply two polynomials in Z_q[x]/(x^N + 1) via negacyclic NTT."""
    a_hat = ntt_forward(a, q)
    b_hat = ntt_forward(b, q)
    c_hat = [(x * y) % q for x, y in zip(a_hat, b_hat)]
    return ntt_inverse(c_hat, q)
