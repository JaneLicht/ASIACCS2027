"""Two-Tier Data Packing for DP-LMVSS: Tier-1 IntCRT (with exact rep_p recovery) + Tier-2 R_p polynomial blocks."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple, Union

from .params import DPLMVSSParams

Number = Union[int, float]


def round_half_away_from_zero(val: Number) -> int:
    if isinstance(val, int):
        return val
    if val >= 0.0:
        return math.floor(val + 0.5)
    return -math.floor(-val + 0.5)


def center_mod(r: int, m: int) -> int:
    r = r % m
    return r - m if 2 * r >= m else r


def encode_two_tier(secret: Sequence[Number], params: DPLMVSSParams) -> List[List[int]]:
    """Quantize -> Tier-1 same-stage IntCRT -> Tier-2 B_blk polynomials in R_p."""
    if len(secret) != params.u:
        raise ValueError(f"Expected secret length {params.u}, got {len(secret)}")

    Q = params.Q_ell
    x = [round_half_away_from_zero(s * Q) for s in secret]
    for idx, xi in enumerate(x):
        if abs(xi) > params.delta * Q + 0.5:
            raise ValueError(f"Coordinate {idx} out of bound [-Delta, Delta]")

    L = params.L
    k = params.k
    padded = x + [0] * (k * L - params.u)

    if params.use_crt:
        M = params.M_crt
        moduli = params.crt_moduli
        M_j = [M // m for m in moduli]
        N_j = [pow(Mj, -1, m) for Mj, m in zip(M_j, moduli)]
        packed: List[int] = []
        for g in range(L):
            acc = 0
            base = g * k
            for j in range(k):
                r_gj = padded[base + j] % moduli[j]
                acc += r_gj * M_j[j] * N_j[j]
            packed.append(acc % M)
    else:
        m0 = params.crt_moduli[0]
        packed = [v % m0 for v in padded]

    # Tier-2: Pack L CRT integers directly into B_blk polynomials of degree < N=256 over Z_p
    polys: List[List[int]] = []
    N = params.N
    for beta in range(params.B_blk):
        start = beta * N
        chunk = packed[start : start + N]
        if len(chunk) < N:
            chunk = chunk + [0] * (N - len(chunk))
        polys.append([v % params.p for v in chunk])
    return polys


def decode_two_tier(
    polys: Sequence[Sequence[int]],
    params: DPLMVSSParams,
    check_range: bool = True,
) -> List[Union[int, float]]:
    """Tier-2 R_p polynomials -> exact non-negative rep_p -> Tier-1 IntCRT -> range/padding check -> dequantize."""
    if len(polys) != params.B_blk:
        raise ValueError(f"Expected {params.B_blk} blocks, got {len(polys)}")

    p = params.p
    L = params.L
    N = params.N
    packed: List[int] = []
    for beta in range(params.B_blk):
        if len(polys[beta]) != N:
            raise ValueError(f"Expected polynomial length {N}, got {len(polys[beta])}")
        for coeff in polys[beta]:
            c_mod = int(coeff) % p
            if len(packed) < L:
                # Non-negative canonical representative rep_p in [0, p)
                packed.append(c_mod)
            elif check_range and c_mod != 0:
                raise ValueError(
                    "Malicious dealer abort: non-zero unused tail coefficient in recovered polynomial"
                )

    x_hat: List[int] = []
    if params.use_crt:
        moduli = params.crt_moduli
        M_crt = params.M_crt
        for a_g in packed:
            if check_range and a_g >= M_crt:
                raise ValueError(
                    f"Malicious dealer abort: packed integer {a_g} outside canonical CRT range [0, M_crt)"
                )
            for mj in moduli:
                x_hat.append(center_mod(a_g % mj, mj))
    else:
        m0 = params.crt_moduli[0]
        for a_g in packed:
            if check_range and a_g >= m0:
                raise ValueError(
                    f"Malicious dealer abort: unpacked integer {a_g} outside canonical range [0, m_0)"
                )
            x_hat.append(center_mod(a_g % m0, m0))

    if check_range:
        max_q = params.max_quant_int
        for idx in range(params.u):
            if abs(x_hat[idx]) > max_q:
                raise ValueError(
                    f"Malicious dealer abort: coordinate {idx} ({x_hat[idx]}) outside admissible grid S_{{ell,Delta}}"
                )
        for idx in range(params.u, len(x_hat)):
            if x_hat[idx] != 0:
                raise ValueError(
                    f"Malicious dealer abort: non-zero padding slot {idx} ({x_hat[idx]})"
                )

    trimmed = x_hat[: params.u]
    if params.ell == 0:
        return trimmed
    Q = float(params.Q_ell)
    return [v / Q for v in trimmed]
