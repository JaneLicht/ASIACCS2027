"""Deterministic domain-separated cryptographic masks for DP-LMSS."""

from __future__ import annotations

import hashlib
import struct
from typing import List, Sequence

from .field import mat_vec_mul_mod, poly_add_mod, poly_mul_ntt
from .params import DPLMSSParams


def _domain_input(tag: bytes, *ints: int) -> bytes:
    """Prefix-free domain separation: len(tag)_u32 || tag || int_0_u32 || ..."""
    parts = [struct.pack(">I", len(tag)), tag]
    for val in ints:
        parts.append(struct.pack(">I", val))
    return b"".join(parts)


def _shake256_bytes(key: bytes, domain: bytes, num_bytes: int) -> bytes:
    xof = hashlib.shake_256()
    xof.update(key)
    xof.update(domain)
    return xof.digest(num_bytes)


def _rejection_sample_zq_vec(
    key: bytes,
    domain: bytes,
    count: int,
    q: int,
    T_rej: int,
) -> List[int]:
    """Bounded rejection sampling into Z_q^count using T_rej trials per coordinate."""
    b_q = q.bit_length()
    byte_len = (b_q + 7) // 8
    mask = (1 << b_q) - 1
    total_bytes = count * T_rej * byte_len
    raw = _shake256_bytes(key, domain, total_bytes)

    out: List[int] = []
    offset = 0
    stride = T_rej * byte_len
    for _ in range(count):
        chosen = 0
        for trial in range(T_rej):
            start = offset + trial * byte_len
            cand = int.from_bytes(raw[start : start + byte_len], "big") & mask
            if cand < q:
                chosen = cand
                break
        out.append(chosen)
        offset += stride
    return out


def expand_public_M2(
    seed_M: bytes,
    i: int,
    beta: int,
    K_beta: int,
    q: int,
    T_rej: int = 16,
) -> List[List[int]]:
    """Expand public seed_M into K_beta x K_beta matrix M_{i,2}^{(beta)} over Z_q."""
    domain = _domain_input(b"M2", i, beta)
    flat = _rejection_sample_zq_vec(seed_M, domain, K_beta * K_beta, q, T_rej)
    return [flat[r * K_beta : (r + 1) * K_beta] for r in range(K_beta)]


def expand_a_H(
    seed_H: bytes,
    i: int,
    beta: int,
    gamma: int,
    N: int,
    q: int,
    T_rej: int = 16,
) -> List[int]:
    """Expand public seed_H into polynomial a_{H, i, beta, gamma} in R_q."""
    domain = _domain_input(b"aH", i, beta, gamma)
    return _rejection_sample_zq_vec(seed_H, domain, N, q, T_rej)


def expand_A_prf(
    seed_prf: bytes,
    i: int,
    beta: int,
    K_beta: int,
    q: int,
    T_rej: int = 16,
) -> List[List[int]]:
    """Expand public seed_PRF^public into K_beta x K_beta matrix A_prf(i, beta) over Z_q."""
    domain = _domain_input(b"Aprf", i, beta)
    flat = _rejection_sample_zq_vec(seed_prf, domain, K_beta * K_beta, q, T_rej)
    return [flat[r * K_beta : (r + 1) * K_beta] for r in range(K_beta)]


def sample_cbd_error(
    seed_j: bytes,
    tag: bytes,
    i: int,
    beta: int,
    length: int,
    eta: int,
    q: int,
) -> List[int]:
    """Deterministic centered binomial CBD_eta sampler over Z_q^length."""
    domain = _domain_input(tag, i, beta)
    # 2*eta bits per coordinate -> use full bytes per coordinate or bitstream
    total_bits = length * 2 * eta
    num_bytes = (total_bits + 7) // 8
    raw = _shake256_bytes(seed_j, domain, num_bytes)
    bit_int = int.from_bytes(raw, "big")

    out: List[int] = []
    mask_eta = (1 << eta) - 1
    for _ in range(length):
        a = (bit_int & mask_eta).bit_count()
        bit_int >>= eta
        b = (bit_int & mask_eta).bit_count()
        bit_int >>= eta
        out.append((a - b) % q)
    return out


def H_RLWE(
    c_j1: Sequence[int],
    i: int,
    beta: int,
    seed_j: bytes,
    params: DPLMSSParams,
    seed_H: bytes,
) -> List[int]:
    """Ring-LWE structural mask H_RLWE(c_{j,1}, i, beta, seed_j) in Z_q^{K_beta}."""
    N = params.N
    q = params.q
    K_beta = params.block_len(beta)

    acc = [0] * N
    for gamma in range(1, params.B_part + 1):
        start = (gamma - 1) * N
        end = min(params.n, start + N)
        poly_c = [int(v) % q for v in c_j1[start:end]]
        if len(poly_c) < N:
            poly_c.extend([0] * (N - len(poly_c)))
        a_H = expand_a_H(seed_H, i, beta, gamma, N, q, T_rej=16)
        prod = poly_mul_ntt(a_H, poly_c, q)
        acc = poly_add_mod(acc, prod, q)

    e_H = sample_cbd_error(seed_j, b"H", i, beta, N, params.cbd_eta, q)
    res_poly = poly_add_mod(acc, e_H, q)
    return res_poly[:K_beta]


def PRF_LWE(
    c_j2_beta: Sequence[int],
    i: int,
    beta: int,
    seed_j: bytes,
    params: DPLMSSParams,
    seed_prf: bytes,
) -> List[int]:
    """LWE structural mask PRF_LWE(c_{j,2}^{(beta)}, i, beta, seed_j) in Z_q^{K_beta}."""
    K_beta = params.block_len(beta)
    if len(c_j2_beta) != K_beta:
        raise ValueError(f"Expected c_j2_beta length {K_beta}, got {len(c_j2_beta)}")
    A_prf = expand_A_prf(seed_prf, i, beta, K_beta, params.q, T_rej=16)
    prod = mat_vec_mul_mod(A_prf, c_j2_beta, params.q)
    e_prf = sample_cbd_error(seed_j, b"PRF", i, beta, K_beta, params.cbd_eta, params.q)
    return [(p + e) % params.q for p, e in zip(prod, e_prf)]


def PRG_mask(
    seed_j: bytes,
    i: int,
    beta: int,
    K_beta: int,
    q: int,
    lambda_bits: int,
) -> List[int]:
    """Ephemeral PRG mask PRG(seed_j, "mask" || i || beta) in Z_q^{K_beta}."""
    domain = _domain_input(b"mask", i, beta)
    return _rejection_sample_zq_vec(seed_j, domain, K_beta, q, T_rej=lambda_bits)


def eval_stage_block_mask(
    c_j1: Sequence[int],
    c_j2_beta: Sequence[int],
    i: int,
    beta: int,
    seed_j: bytes,
    params: DPLMSSParams,
    seed_H: bytes,
    seed_prf: bytes,
) -> List[int]:
    """Compute block mask z_{i,j}^{(beta)} in Z_q^{K_beta}."""
    K_beta = params.block_len(beta)
    prg_vec = PRG_mask(seed_j, i, beta, K_beta, params.q, params.lambda_bits)
    if params.mask_mode == "debug_only":
        return prg_vec

    h_vec = H_RLWE(c_j1, i, beta, seed_j, params, seed_H)
    lwe_vec = PRF_LWE(c_j2_beta, i, beta, seed_j, params, seed_prf)
    q = params.q
    return [(h + lwe + prg) % q for h, lwe, prg in zip(h_vec, lwe_vec, prg_vec)]


def eval_stage_mask(
    c_j1: Sequence[int],
    c_j2: Sequence[int],
    i: int,
    seed_j: bytes,
    params: DPLMSSParams,
    seed_H: bytes,
    seed_prf: bytes,
) -> List[int]:
    """Compute full stage-i mask z_{i,j} in Z_q^L by concatenating all B_blk blocks."""
    out: List[int] = []
    for beta in range(1, params.B_blk + 1):
        start = (beta - 1) * params.N
        end = start + params.block_len(beta)
        c_j2_beta = c_j2[start:end]
        out.extend(
            eval_stage_block_mask(
                c_j1, c_j2_beta, i, beta, seed_j, params, seed_H, seed_prf
            )
        )
    return out
