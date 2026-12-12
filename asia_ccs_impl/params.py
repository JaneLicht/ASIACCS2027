"""Parameter definitions and strict algebraic validation for DP-LMSS."""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass
from typing import Tuple

# Sorenson & Webster (2015): first 13 prime bases are deterministic for all
# integers strictly below 3,317,044,064,679,887,385,961,981 (~3.317e24, > 81 bits).
_DETERMINISTIC_MR_LIMIT = 3_317_044_064_679_887_385_961_981
_DETERMINISTIC_MR_BASES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)


def _mr_witness(a: int, d: int, s: int, n: int) -> bool:
    """Return True if `a` is a Miller-Rabin compositeness witness for odd `n`."""
    x = pow(a, d, n)
    if x == 1 or x == n - 1:
        return False
    for _ in range(s - 1):
        x = (x * x) % n
        if x == n - 1:
            return False
    return True


def is_prime(n: int) -> bool:
    """Exact deterministic Miller-Rabin for n < 3.317e24; +40 random rounds above."""
    if n < 2:
        return False
    for p in _DETERMINISTIC_MR_BASES:
        if n == p:
            return True
        if n % p == 0:
            return False

    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1

    for a in _DETERMINISTIC_MR_BASES:
        if a >= n:
            continue
        if _mr_witness(a, d, s, n):
            return False

    if n >= _DETERMINISTIC_MR_LIMIT:
        for _ in range(40):
            a = secrets.randbelow(n - 3) + 2
            if _mr_witness(a, d, s, n):
                return False

    return True


def find_ntt_prime(bits: int, N: int) -> int:
    """Find a prime q of approximately `bits` bits satisfying q == 1 (mod 2N)."""
    if N < 2 or (N & (N - 1)) != 0:
        raise ValueError(f"N must be a power of 2 >= 2, got {N}")
    step = 2 * N
    candidate = ((1 << bits) // step) * step + 1
    if candidate >= (1 << bits):
        candidate -= step
    while candidate > step:
        if is_prime(candidate):
            return candidate
        candidate -= step
    raise RuntimeError(f"No {bits}-bit NTT prime found for N={N}")


def select_coprime_moduli(k: int, min_modulus: int) -> Tuple[int, ...]:
    """Select k pairwise coprime (prime) moduli strictly greater than min_modulus."""
    if k < 1:
        raise ValueError("k must be >= 1")
    moduli = []
    cand = max(3, min_modulus + 1)
    if cand % 2 == 0:
        cand += 1
    while len(moduli) < k:
        if is_prime(cand):
            moduli.append(cand)
        cand += 2
    return tuple(moduli)


@dataclass(frozen=True)
class DPLMSSParams:
    """Validated parameter set for the revised DP-LMSS protocol."""

    n: int
    t: int
    m: int
    u: int
    k: int
    N: int
    q: int
    moduli: Tuple[int, ...]
    ell: int = 16
    delta: float = 1.0
    lambda_bits: int = 128
    cbd_eta: int = 2
    use_crt: bool = True
    mask_mode: str = "full"  # "full" or "debug_only"

    def __post_init__(self) -> None:
        if not (1 <= self.t <= self.n):
            raise ValueError(f"Require 1 <= t <= n, got t={self.t}, n={self.n}")
        if self.m < 1:
            raise ValueError(f"Stage count m must be >= 1, got {self.m}")
        if self.u < 1:
            raise ValueError(f"Secret dimension u must be >= 1, got {self.u}")
        if self.k < 1:
            raise ValueError(f"Packing factor k must be >= 1, got {self.k}")
        if self.N < 2 or (self.N & (self.N - 1)) != 0:
            raise ValueError(f"Ring dimension N must be a power of 2 >= 2, got {self.N}")
        if not is_prime(self.q):
            raise ValueError(f"Modulus q={self.q} is not prime")
        if (self.q - 1) % (2 * self.N) != 0:
            raise ValueError(
                f"q={self.q} does not satisfy NTT condition q == 1 (mod 2N={2*self.N})"
            )
        if self.q <= self.n + 1:
            raise ValueError(f"q={self.q} must be > n + 1 = {self.n + 1} for Vandermonde points")
        if self.ell < 0:
            raise ValueError(f"Quantization bit-depth ell must be >= 0, got {self.ell}")
        if self.delta <= 0:
            raise ValueError(f"Secret bound delta must be > 0, got {self.delta}")
        if self.lambda_bits < 64 or self.lambda_bits % 8 != 0:
            raise ValueError(
                f"Security parameter lambda_bits must be >= 64 and a multiple of 8, got {self.lambda_bits}"
            )
        if self.mask_mode not in ("full", "debug_only"):
            raise ValueError(f"Invalid mask_mode: {self.mask_mode}")

        if self.use_crt:
            if len(self.moduli) != self.k:
                raise ValueError(f"Expected {self.k} CRT moduli, got {len(self.moduli)}")
            min_req = 2.0 * self.delta * self.Q_ell + 1.0
            for idx, mj in enumerate(self.moduli):
                if mj <= min_req:
                    raise ValueError(
                        f"Modulus m[{idx}]={mj} must satisfy m_j > 2*Delta*Q_ell + 1 = {min_req}"
                    )
            for i in range(len(self.moduli)):
                for j in range(i + 1, len(self.moduli)):
                    if math.gcd(self.moduli[i], self.moduli[j]) != 1:
                        raise ValueError(
                            f"CRT moduli m[{i}]={self.moduli[i]} and m[{j}]={self.moduli[j]} are not coprime"
                        )
            if self.M > self.q:
                raise ValueError(f"CRT product M={self.M} exceeds field modulus q={self.q}")
        else:
            if self.k != 1:
                raise ValueError(f"When use_crt=False, k must be 1, got {self.k}")
            if len(self.moduli) != 1:
                raise ValueError("When use_crt=False, provide a single modulus (m_0,) > 2*Delta*Q_ell+1")
            min_req = 2.0 * self.delta * self.Q_ell + 1.0
            if self.moduli[0] <= min_req or self.moduli[0] > self.q:
                raise ValueError(
                    f"Single modulus m_0={self.moduli[0]} must satisfy {min_req} < m_0 <= q={self.q}"
                )

    @property
    def Q_ell(self) -> int:
        return 1 if self.ell == 0 else (1 << self.ell)

    @property
    def M(self) -> int:
        prod = 1
        for mj in self.moduli:
            prod *= mj
        return prod

    @property
    def L(self) -> int:
        return math.ceil(self.u / self.k)

    @property
    def r(self) -> int:
        return self.n + self.L

    @property
    def B_blk(self) -> int:
        return math.ceil(self.L / self.N)

    @property
    def B_part(self) -> int:
        return math.ceil(self.n / self.N)

    @property
    def b_q(self) -> int:
        return self.q.bit_length()

    def block_len(self, beta: int) -> int:
        """Return K_beta for 1-indexed block beta in [1, B_blk]."""
        if not (1 <= beta <= self.B_blk):
            raise ValueError(f"Block index beta={beta} out of range [1, {self.B_blk}]")
        return min(self.N, self.L - (beta - 1) * self.N)

    def part_block_len(self, gamma: int) -> int:
        """Return L_gamma for 1-indexed participant block gamma in [1, B_part]."""
        if not (1 <= gamma <= self.B_part):
            raise ValueError(f"Part block index gamma={gamma} out of range [1, {self.B_part}]")
        return min(self.N, self.n - (gamma - 1) * self.N)
