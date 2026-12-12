"""Validated parameters for DP-LMVSS (Per-Receiver uMLWE-PKE + XOF-DEM + Amortized BDLOP)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple


def _isqrt_ceil(x: int) -> int:
    """Exact pure-integer ceiling square root ceil(sqrt(x)) (zero floating-point)."""
    if x <= 0:
        return 0
    return math.isqrt(x - 1) + 1


# Verified 52-bit prime p == 33 (mod 64) so X^256 + 1 splits into k_f = 16
# irreducible degree-16 factors mod p, giving Lyubashevsky-Seiler bound 2.3784 > 2.0.
DEFAULT_P = 4_503_599_627_368_993
DEFAULT_PSI_32 = 2_566_065_512_935_254  # primitive 32nd root of unity mod DEFAULT_P
DEFAULT_CRT_MODULI = (131101, 131111, 131113)

# Ring/module parameter tuple shared with ML-KEM-768 (used in custom uncompressed uMLWE-PKE)
KEM_N = 256
KEM_Q = 3329
KEM_D = 3
KEM_ETA = 2
KEM_ZETA = 17  # primitive 256th root of unity mod 3329 (zeta^128 == -1 mod 3329)


@dataclass(frozen=True)
class DPLMVSSParams:
    """Complete validated parameter set for DP-LMVSS."""

    n: int
    t: int
    u: int
    k: int = 3
    N: int = 256
    p: int = DEFAULT_P
    psi_32: int = DEFAULT_PSI_32
    crt_moduli: Tuple[int, ...] = DEFAULT_CRT_MODULI
    ell: int = 16
    delta: float = 1.0
    use_crt: bool = True

    # Symmetric security (256-bit seeds: 128-bit single-target Grover indicator for QROM privacy/unf.)
    seed_bytes: int = 32

    # Custom Uncompressed Per-Receiver MLWE PKE (uMLWE-PKE; ML-KEM-768 ring/MLWE params, no FO/comp.)
    q_kem: int = KEM_Q
    d_kem: int = KEM_D
    eta_kem: int = KEM_ETA

    # Amortized Vector BDLOP over R_p
    # kappa=5 ensures MSIS Core-SVP >= 153-bit cons. Q even under the true (2,2)-forking relaxed
    # extraction norm beta_SIS = 8 * tau * B_z up to n=128, B_blk=12.
    kappa: int = 5
    d_hide: int = 11
    eta_com: int = 2

    # Non-Interactive Dual-Code Linear Sigma-Protocol (classical ROM soundness)
    tau_chal: int = 36
    dual_checks: int = 3
    alpha_rej: int = 11  # Exact integer alpha -> ln(M_rej) = 12/11 + 1/242 = 265/242 (exact rational)

    def __post_init__(self) -> None:
        if not (1 <= self.t <= self.n):
            raise ValueError(f"Require 1 <= t <= n, got t={self.t}, n={self.n}")
        if self.n >= self.p:
            raise ValueError("Require n < p")
        if self.u < 1:
            raise ValueError("Secret dimension u must be >= 1")
        if self.N != 256:
            raise ValueError("DP-LMVSS fixed module ring degree is N=256")
        if self.p % 64 != 33:
            raise ValueError("p must satisfy p == 33 (mod 64) for k_f=16 partial splitting")
        if pow(self.psi_32, 16, self.p) != self.p - 1:
            raise ValueError("psi_32 must be a primitive 32nd root of unity mod p")
        if self.seed_bytes < 32:
            raise ValueError("seed_bytes must be >= 32 (256 bits) for 128-bit PQ security")

        if self.use_crt:
            if len(self.crt_moduli) != self.k:
                raise ValueError("len(crt_moduli) must equal k")
            min_req = 2.0 * self.delta * self.Q_ell + 1.0
            for mj in self.crt_moduli:
                if mj <= min_req:
                    raise ValueError(f"CRT modulus {mj} <= 2*Delta*Q_ell + 1 = {min_req}")
            for i in range(self.k):
                for j in range(i + 1, self.k):
                    if math.gcd(self.crt_moduli[i], self.crt_moduli[j]) != 1:
                        raise ValueError("CRT moduli must be pairwise coprime")
            if self.M_crt > self.p:
                raise ValueError(f"M_crt={self.M_crt} exceeds p={self.p}")
        else:
            if self.k != 1:
                raise ValueError("use_crt=False requires k=1")

    @property
    def Q_ell(self) -> int:
        return 1 if self.ell == 0 else (1 << self.ell)

    @property
    def max_quant_int(self) -> int:
        """Maximum admissible quantized integer magnitude floor(Delta * Q_ell + 0.5)."""
        return math.floor(self.delta * self.Q_ell + 0.5)

    @property
    def M_crt(self) -> int:
        prod = 1
        for mj in self.crt_moduli:
            prod *= mj
        return prod

    @property
    def L(self) -> int:
        return (self.u + self.k - 1) // self.k

    @property
    def B_blk(self) -> int:
        return (self.L + self.N - 1) // self.N

    @property
    def m_com(self) -> int:
        return self.kappa + self.B_blk + self.d_hide

    @property
    def b_p(self) -> int:
        return self.p.bit_length()

    @property
    def B_r_sq_int(self) -> int:
        """Exact pure-integer squared l2 norm bound floor((27/20)^2 * m_com * N * eta_com / 2)."""
        return (729 * self.m_com * self.N * self.eta_com) // 800

    @property
    def B_r_l2(self) -> float:
        """Tight per-party l2 norm bound on r_{i,j} (CBD_2 has std=1.0; >99.9999% pass)."""
        return 1.35 * math.sqrt(self.m_com * self.N) * math.sqrt(self.eta_com / 2.0)

    @property
    def T_cR_l2(self) -> float:
        """Deterministic worst-case l2 bound on c * R across all n parties."""
        return math.sqrt(self.n) * self.tau_chal * self.B_r_l2

    @property
    def sigma_y_int(self) -> int:
        """Exact pure-integer discrete Gaussian std >= alpha_rej * T_cR_l2 (zero float/libm)."""
        num = (
            729
            * self.alpha_rej
            * self.alpha_rej
            * self.n
            * self.tau_chal
            * self.tau_chal
            * self.m_com
            * self.N
            * self.eta_com
        )
        return _isqrt_ceil((num + 799) // 800)

    @property
    def sigma_y(self) -> float:
        """Discrete Gaussian std for Sigma-protocol masking vectors y_j."""
        return float(self.sigma_y_int)

    @property
    def M_rej(self) -> float:
        """Rejection sampling repetition constant M = exp(12/alpha + 1/(2*alpha^2))."""
        a = float(self.alpha_rej)
        return math.exp(12.0 / a + 1.0 / (2.0 * a * a))

    @property
    def B_z_sq_int(self) -> int:
        """Exact pure-integer squared l2 verification bound (5/4)^2 * sigma_y^2 * m_com * N."""
        return (25 * self.sigma_y_int * self.sigma_y_int * self.m_com * self.N) // 16

    @property
    def z_bits(self) -> int:
        """Exact fixed-width signed bit-length per z_j coordinate."""
        return max(16, (12 * self.sigma_y_int - 1).bit_length() + 1)

    @property
    def B_z_inf_int(self) -> int:
        """Exact l_inf verification bound 2^(z_bits - 1) - 1 matching fixed-width z_bits encoding."""
        return (1 << (self.z_bits - 1)) - 1

    @property
    def B_z_l2(self) -> float:
        """Per-party l2 verification bound on z_j (tail prob < 2^-128 for dim >= 4352)."""
        return 1.25 * self.sigma_y * math.sqrt(self.m_com * self.N)

    @property
    def beta_sis_extracted(self) -> float:
        """Extracted M-SIS witness l2 norm bound 8 * tau * B_z from multi-round relaxed openings."""
        return 8.0 * self.tau_chal * self.B_z_l2
