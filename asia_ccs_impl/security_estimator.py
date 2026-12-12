"""Concrete Security & Parameter Estimator for DP-LMVSS.

Evaluates heuristic asymptotic GSA Core-SVP lattice estimates alongside exact combinatorial bounds:
1. Symmetric / XOF (SHAKE-256) with 256-bit seeds -> 128-bit single-target Grover indicator
   (applicable to the QROM-proved privacy/unforgeability layer; domain separation mitigates
   single-function multi-target Grover per HRS16). Note: overall 128-bit active quantum security
   is NOT claimed because malicious-dealer consistency (Theorem 4) is proved only in the classical ROM.
2. Custom Uncompressed Per-Receiver MLWE PKE (uMLWE-PKE; using the ML-KEM-768 ring/module
   parameter tuple N=256, q=3329, d=3, eta=2, without compression or FO transform; m_max=(d+1)*N):
   - Evaluated under Primal uSVP (exact step=1), Primal BDD, and ADPS16 Dual-Amortized attacks.
   - Exact arbitrary-precision INTEGER PMF convolution for decryption failure probability
     (verified via zero-float integer inequalities: <= 2^-301.28 and <= 2^-301 per 256-bit key).
3. BDLOP Commitment Hiding (MLWE over R_p, N=256, 52-bit partial-splitting prime p, d_hide=11):
   - Evaluated under Primal uSVP (exact step=1), Primal BDD, and ADPS16 Dual-Amortized attacks.
4. BDLOP Commitment Binding (MSIS over R_p, N=256, kappa=5) against the exact multi-round
   relaxed extraction witness norm beta_SIS = 8 * tau * B_z (finite-m' constrained BKZ-SIS).
5. Lyubashevsky-Seiler deterministic challenge-difference invertibility over R_p (k_f = 16).

SCOPING CAVEAT: Lattice bit-security entries (0.292*beta classical BDGL16, 0.265*beta quantum
Laarhoven, 0.257*beta conservative Chailloux-Loyer) are heuristic asymptotic GSA Core-SVP models
from this self-contained script. Independent SageMath cross-checks in malb/lattice-estimator
(covering CN11/Z-shape simulation, bdd_hybrid, dual_hybrid/MATZOV, and SIS.estimate) are not
executed locally; ready-to-paste LWE.Parameters / SIS.Parameters snippets are printed below.
"""

from __future__ import annotations

import functools
import json
import math
from dataclasses import asdict, dataclass
from typing import Dict, Tuple


def _isqrt_ceil(x: int) -> int:
    if x <= 0:
        return 0
    return math.isqrt(x - 1) + 1


def delta0_bkz(beta: int) -> float:
    """Asymptotic root Hermite factor delta_0(beta) (Chen 2013 / Albrecht Lattice Estimator)."""
    return ((math.pi * beta) ** (1.0 / beta) * beta / (2.0 * math.pi * math.e)) ** (
        1.0 / (2.0 * (beta - 1.0))
    )


def mlwe_primal_usvp_beta(n_dim: int, q: int, sigma: float, m_max: int) -> Tuple[int, int]:
    """Smallest BKZ blocksize beta solving Primal uSVP for LWE_{n_dim, q, sigma} (exact step=1)."""
    log_q = math.log2(q)
    for beta in range(50, 1800):
        d0 = delta0_bkz(beta)
        log_d0 = math.log2(d0)
        lhs = math.log2(sigma * math.sqrt(beta))
        start_m = max(1, beta - n_dim)
        for m in range(start_m, m_max + 1):
            d = n_dim + m + 1
            if d < beta:
                continue
            rhs = (2 * beta - d - 1) * log_d0 + (m / d) * log_q
            if lhs <= rhs:
                return beta, m
    return 1800, m_max


def mlwe_primal_bdd_beta(n_dim: int, q: int, sigma: float, m_max: int) -> Tuple[int, int]:
    """Smallest BKZ blocksize beta solving simplified GSA Primal BDD (exact step=1)."""
    log_q = math.log2(q)
    for beta in range(50, 1800):
        d0 = delta0_bkz(beta)
        log_d0 = math.log2(d0)
        lhs = math.log2(sigma * math.sqrt(beta))
        start_m = max(1, beta - n_dim)
        for m in range(start_m, m_max + 1):
            d = n_dim + m
            if d < beta:
                continue
            rhs = (2 * beta - d) * log_d0 + (m / d) * log_q
            if lhs <= rhs:
                return beta, m
    return 1800, m_max


def mlwe_dual_amortized_beta(n_dim: int, q: int, sigma: float, m_max: int) -> Tuple[int, int]:
    """Smallest BKZ blocksize beta for ADPS16 Dual attack with amortized single-sieve list 2^(0.2075*beta)."""
    log_q = math.log2(q)
    ln2 = math.log(2.0)
    for beta in range(50, 1800):
        d0 = delta0_bkz(beta)
        log_d0 = math.log2(d0)
        max_l = (q / sigma) * math.sqrt((0.2075 * beta * ln2) / (4.0 * math.pi * math.pi))
        log_max_l = math.log2(max_l)
        start_m = max(1, beta - n_dim)
        for m in range(start_m, m_max + 1):
            d = n_dim + m
            if d < beta:
                continue
            log_l = (d - 1) * log_d0 + (n_dim / d) * log_q
            if log_l <= log_max_l:
                return beta, m
    return 1800, m_max


def msis_core_svp_beta(
    kappa: int, N: int, q: int, norm_l2: float, m_max_cols: int
) -> Tuple[int, int]:
    """Smallest BKZ blocksize beta finding an MSIS vector of l2 norm <= norm_l2 (finite-m' constrained)."""
    log_norm = math.log2(norm_l2)
    log_q = math.log2(q)
    for beta in range(50, 1800):
        d0 = delta0_bkz(beta)
        log_d0 = math.log2(d0)
        m_opt = int(round(math.sqrt((kappa * N * log_q) / log_d0)))
        m_use = max(kappa * N + 1, min(m_max_cols, m_opt))
        log_sis = m_use * log_d0 + (kappa * N * log_q) / m_use
        if log_sis <= log_norm:
            return beta, m_use
    return 1800, m_max_cols


def _exact_log2_upper_2dec(num: int, den_pow2: int) -> float:
    """Return a sound 2-decimal upper bound on log2(num / 2^den_pow2), rounded toward +infinity."""
    # Exact high-precision float log2(num) - den_pow2, then verify via exact integer power!
    b = num.bit_length()
    shift = max(0, b - 53)
    approx = (math.log2(num >> shift) + shift) - den_pow2
    cand_hundredths = math.ceil(approx * 100.0)
    # Soundness check using exact integers: num^100 <= 2^(100*den_pow2 + cand_hundredths)
    while (num ** 100) > (1 << (100 * den_pow2 + cand_hundredths)):
        cand_hundredths += 1
    return cand_hundredths / 100.0


@functools.lru_cache(maxsize=4)
def exact_uncompressed_mlwe_pke_dfp(d_kem: int = 3, N: int = 256, q: int = 3329) -> Dict[str, object]:
    """100% exact arbitrary-precision INTEGER convolution for uncompressed uMLWE-PKE DFP.

    Convolves 2*d_kem*N = 1536 i.i.d. CBD_2*CBD_2 product distributions (reduced symmetric kernel
    {-4:1, -2:8, -1:16, 0:78, 1:16, 2:8, 4:1}, sum 2^7) plus one CBD_2 error (sum 2^4) using
    exact Python ints (denominator D_red = 2^(7*1536 + 4) = 2^10756). Zero floating-point error
    or tail underflow; upper bounds are asserted via exact integer inequalities.
    """
    n_terms = 2 * d_kem * N
    # Store half-array h[k] = exact integer count at +k (by even symmetry h[-k] == h[k])
    h = [1]
    for _ in range(n_terms):
        old_len = len(h)
        new_h = [0] * (old_len + 4)
        for k in range(old_len + 4):
            val = 0
            if k < old_len:
                val += 78 * h[k]
            # +/- 1
            k1 = k - 1 if k >= 1 else 1 - k
            if k1 < old_len:
                val += 16 * h[k1]
            if k + 1 < old_len:
                val += 16 * h[k + 1]
            # +/- 2
            k2 = k - 2 if k >= 2 else 2 - k
            if k2 < old_len:
                val += 8 * h[k2]
            if k + 2 < old_len:
                val += 8 * h[k + 2]
            # +/- 4
            k4 = k - 4 if k >= 4 else 4 - k
            if k4 < old_len:
                val += h[k4]
            if k + 4 < old_len:
                val += h[k + 4]
            new_h[k] = val
        h = new_h

    # Convolve with final independent e_j ~ CBD_2: {-2:1, -1:4, 0:6, 1:4, 2:1} (sum 2^4)
    old_len = len(h)
    full_half = [0] * (old_len + 2)
    for k in range(old_len + 2):
        val = 0
        if k < old_len:
            val += 6 * h[k]
        k1 = k - 1 if k >= 1 else 1 - k
        if k1 < old_len:
            val += 4 * h[k1]
        if k + 1 < old_len:
            val += 4 * h[k + 1]
        k2 = k - 2 if k >= 2 else 2 - k
        if k2 < old_len:
            val += h[k2]
        if k + 2 < old_len:
            val += h[k + 2]
        full_half[k] = val

    den_pow2 = 7 * n_terms + 4  # 10756
    den_exact = 1 << den_pow2
    total_mass = full_half[0] + 2 * sum(full_half[1:])
    assert total_mass == den_exact, "Exact integer PMF normalization check failed"

    # Exact decoding boundary in primitives.py: bit=1 iff 833 <= (v mod 3329) <= 2496, half_q=1665
    half_q = (q + 1) // 2
    fail0_num = 0
    fail1_num = 0
    for k, cnt in enumerate(full_half):
        if cnt == 0:
            continue
        deltas = (0,) if k == 0 else (k, -k)
        for delta in deltas:
            v0 = delta % q
            if 833 <= v0 <= 2496:
                fail0_num += cnt
            v1 = (half_q + delta) % q
            if not (833 <= v1 <= 2496):
                fail1_num += cnt

    worst_coeff_num = max(fail0_num, fail1_num)
    avg_coeff_num2 = fail0_num + fail1_num  # over 2^(den_pow2 + 1)
    per_key_worst_num = N * worst_coeff_num
    per_key_avg_num2 = N * avg_coeff_num2

    # Zero-float exact integer assertions for paper upper bounds:
    # 1) single-coeff <= 2^-309.28 (7732/25 = 309.28)
    assert ((worst_coeff_num ** 25) << 7732) <= (den_exact ** 25)
    # 2) per-key union bound <= 2^-301.28 (7532/25 = 301.28) and <= 2^-301
    assert ((per_key_worst_num ** 25) << 7532) <= (den_exact ** 25)
    assert (per_key_worst_num << 301) <= den_exact

    return {
        "method": "exact_arbitrary_precision_integer_convolution",
        "denominator_log2": den_pow2,
        "noise_variance": float(2 * d_kem * N + 1),
        "coeff_fail_upper_log2_bit0": _exact_log2_upper_2dec(fail0_num, den_pow2),
        "coeff_fail_upper_log2_bit1": _exact_log2_upper_2dec(fail1_num, den_pow2),
        "per_key_union_upper_log2_avg": _exact_log2_upper_2dec(per_key_avg_num2, den_pow2 + 1),
        "per_key_union_upper_log2_worst": _exact_log2_upper_2dec(per_key_worst_num, den_pow2),
        "exact_integer_bound_le_2_neg_301_28": True,
        "exact_integer_bound_le_2_neg_301": True,
    }


def core_svp_bits(beta: int, m_opt: int, attack_name: str) -> dict:
    return {
        "attack": attack_name,
        "beta": beta,
        "m_opt": m_opt,
        "classical_bdgl16": round(0.292 * beta, 1),
        "quantum_laarhoven": round(0.265 * beta, 1),
        "quantum_chailloux_loyer": round(0.257 * beta, 1),
    }


def evaluate_lwe_all(n_dim: int, q: int, sigma: float, m_max: int) -> dict:
    b_usvp, m_usvp = mlwe_primal_usvp_beta(n_dim, q, sigma, m_max)
    b_bdd, m_bdd = mlwe_primal_bdd_beta(n_dim, q, sigma, m_max)
    b_dual, m_dual = mlwe_dual_amortized_beta(n_dim, q, sigma, m_max)
    attacks = [
        core_svp_bits(b_usvp, m_usvp, "primal_usvp"),
        core_svp_bits(b_bdd, m_bdd, "primal_bdd"),
        core_svp_bits(b_dual, m_dual, "dual_amortized"),
    ]
    best = min(attacks, key=lambda x: x["beta"])
    return {
        "lattice_estimator_input": {"n": n_dim, "q": q, "sigma": sigma, "m_max": m_max},
        "lattice_estimator_sage_snippet": (
            f"LWE.Parameters(n={n_dim}, q={q}, Xs=ND.CenteredBinomial(2), "
            f"Xe=ND.CenteredBinomial(2), m={m_max})"
        ),
        "primal_usvp": attacks[0],
        "primal_bdd": attacks[1],
        "dual_amortized": attacks[2],
        "min_across_script_models": best,
    }


@dataclass(frozen=True)
class DPLMVSSSecurityReport:
    symmetric_single_target_grover_bits: float
    consistency_proof_model: str
    N: int
    p: int
    p_bits: int
    k_factors: int
    ls_invertibility_bound: float
    crt_moduli: tuple
    M_crt: int
    q_kem: int
    d_kem: int
    eta_kem: int
    umlwe_pke_dfp: dict
    kappa_bdlop: int
    d_hide_bdlop: int
    eta_com: int
    tau_chal: int
    chal_space_log2: float
    chal_space_quantum_query_scaling_log2: float
    dual_checks: int
    dual_soundness_classical_log2: float
    dual_check_quantum_query_scaling_log2: float
    max_n_evaluated: int
    max_B_blk_evaluated: int
    sigma_y_int: int
    B_z_sq_int: int
    beta_sis_relaxed_8tauBz: float
    beta_sis_log2: float
    umlwe_pke_mlwe_security: dict
    bdlop_mlwe_security: dict
    bdlop_msis_security: dict


def compute_report(max_n: int = 128, max_B_blk: int = 12) -> DPLMVSSSecurityReport:
    N = 256
    p = 4_503_599_627_368_993
    k_factors = 16
    crt_moduli = (131101, 131111, 131113)
    M_crt = crt_moduli[0] * crt_moduli[1] * crt_moduli[2]
    assert M_crt < p and p % 64 == 33

    ls_bound = (p ** (1.0 / k_factors)) / math.sqrt(k_factors)
    assert ls_bound > 2.0

    q_kem, d_kem, eta_kem = 3329, 3, 2
    sigma_kem = math.sqrt(eta_kem / 2.0)

    kappa, d_hide, eta_com = 5, 11, 2
    sigma_com = math.sqrt(eta_com / 2.0)
    tau = 36
    chal_space_log2 = math.log2(math.comb(N, tau)) + tau

    m_com = kappa + max_B_blk + d_hide
    alpha_rej = 11
    # Pure-integer sigma_y_int and B_z_sq_int matching params.py & dp_lmvss.hpp identically
    num_sig = 729 * alpha_rej * alpha_rej * max_n * tau * tau * m_com * N * eta_com
    sigma_y_int = _isqrt_ceil((num_sig + 799) // 800)
    B_z_sq_int = (25 * sigma_y_int * sigma_y_int * m_com * N) // 16
    B_z_l2 = math.sqrt(B_z_sq_int)
    beta_sis = 8.0 * tau * B_z_l2

    umlwe_pke_sec = evaluate_lwe_all(d_kem * N, q_kem, sigma_kem, (d_kem + 1) * N)
    bdlop_mlwe_sec = evaluate_lwe_all(d_hide * N, p, sigma_com, (kappa + max_B_blk) * N)
    msis_beta, msis_m = msis_core_svp_beta(kappa, N, p, beta_sis, m_com * N)
    bdlop_msis_sec = {
        "lattice_estimator_input": {
            "kappa": kappa,
            "N": N,
            "m_cols": m_com * N,
            "q": p,
            "beta_sis_l2": round(beta_sis, 1),
        },
        "lattice_estimator_sage_snippet": (
            f"SIS.Parameters(n={kappa * N}, q={p}, length_bound={beta_sis:.1f}, m={m_com * N})"
        ),
        "bkz_sis": core_svp_bits(msis_beta, msis_m, "bkz_sis"),
    }

    dual_checks = 3
    dual_classical = dual_checks * math.log2(p)

    return DPLMVSSSecurityReport(
        symmetric_single_target_grover_bits=128.0,
        consistency_proof_model="classical_ROM_only",
        N=N,
        p=p,
        p_bits=p.bit_length(),
        k_factors=k_factors,
        ls_invertibility_bound=round(ls_bound, 4),
        crt_moduli=crt_moduli,
        M_crt=M_crt,
        q_kem=q_kem,
        d_kem=d_kem,
        eta_kem=eta_kem,
        umlwe_pke_dfp=exact_uncompressed_mlwe_pke_dfp(d_kem, N, q_kem),
        kappa_bdlop=kappa,
        d_hide_bdlop=d_hide,
        eta_com=eta_com,
        tau_chal=tau,
        chal_space_log2=round(chal_space_log2, 1),
        chal_space_quantum_query_scaling_log2=round(0.5 * chal_space_log2, 1),
        dual_checks=dual_checks,
        dual_soundness_classical_log2=round(dual_classical, 1),
        dual_check_quantum_query_scaling_log2=round(0.5 * dual_classical, 1),
        max_n_evaluated=max_n,
        max_B_blk_evaluated=max_B_blk,
        sigma_y_int=sigma_y_int,
        B_z_sq_int=B_z_sq_int,
        beta_sis_relaxed_8tauBz=round(beta_sis, 1),
        beta_sis_log2=round(math.log2(beta_sis), 2),
        umlwe_pke_mlwe_security=umlwe_pke_sec,
        bdlop_mlwe_security=bdlop_mlwe_sec,
        bdlop_msis_security=bdlop_msis_sec,
    )


if __name__ == "__main__":
    for max_n, max_b in [(8, 1), (32, 4), (128, 12), (8, 32)]:
        rep = compute_report(max_n=max_n, max_B_blk=max_b)
        print(f"=== DP-LMVSS Security Report (max_n={max_n}, max_B_blk={max_b}) ===")
        print(json.dumps(asdict(rep), indent=2))
