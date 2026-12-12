"""Two-tier data packing codec: Quantization, Tier-1 IntCRT, and Tier-2 PolyCoef."""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
from typing import List, Sequence, Tuple, Union

from .params import DPLMSSParams

Number = Union[int, float, Decimal]


def round_half_away_from_zero(val: Number, scale: int) -> int:
    """Deterministic nearest-integer rounding with half-away-from-zero tie breaking.

    Note: Python `float` values are converted via `Decimal(str(val))` to avoid
    binary floating-point representation artifacts at decimal half-way boundaries;
    callers needing exact decimal inputs may pass `Decimal` or `int` directly.
    """
    if isinstance(val, Decimal):
        d = val
    elif isinstance(val, int):
        d = Decimal(val)
    else:
        d = Decimal(str(val))
    scaled = d * Decimal(scale)
    return int(scaled.quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def center_mod(r: int, m: int) -> int:
    """Centered lifting operator center_m: Z_m -> [-m/2, m/2)."""
    r_mod = r % m
    if r_mod * 2 < m:
        return r_mod
    return r_mod - m


def quantize(
    s: Sequence[Number],
    u: int,
    delta: float,
    Q_ell: int,
) -> List[int]:
    """Check range [-delta, delta]^u and quantize with deterministic rounding."""
    if len(s) != u:
        raise ValueError(f"Expected secret length u={u}, got {len(s)}")
    out: List[int] = []
    for idx, val in enumerate(s):
        fval = float(val)
        if fval < -delta or fval > delta:
            raise ValueError(
                f"Coordinate s[{idx}]={val} exceeds admissible range [-{delta}, {delta}]"
            )
        out.append(round_half_away_from_zero(val, Q_ell))
    return out


def pack_intcrt(
    x_vec: Sequence[int],
    moduli: Sequence[int],
    q: int,
) -> List[int]:
    """Tier-1 Same-Stage IntCRT packing: k coordinates -> 1 integer in [0, M) subset [0, q)."""
    k = len(moduli)
    if k == 0:
        raise ValueError("moduli must be non-empty")
    u = len(x_vec)
    L = (u + k - 1) // k
    padded = list(x_vec) + [0] * (k * L - u)

    M = 1
    for mj in moduli:
        M *= mj
    if M > q:
        raise ValueError(f"CRT product M={M} must be <= q={q}")

    M_j = [M // mj for mj in moduli]
    N_j = [pow(M_j[j], -1, moduli[j]) for j in range(k)]

    a_vec: List[int] = []
    for g in range(L):
        acc = 0
        base = g * k
        for j in range(k):
            r_gj = padded[base + j] % moduli[j]
            acc += r_gj * M_j[j] * N_j[j]
        a_g = acc % M
        if not (0 <= a_g < M <= q):
            raise RuntimeError(f"CRT integer a_g={a_g} out of [0, M={M})")
        a_vec.append(a_g)
    return a_vec


def polycoef_blocks(a_vec: Sequence[int], N: int, q: int) -> List[List[int]]:
    """Tier-2 PolyCoef representation: partition L field elements into blocks of <= N."""
    L = len(a_vec)
    B_blk = (L + N - 1) // N
    blocks: List[List[int]] = []
    for beta in range(1, B_blk + 1):
        start = (beta - 1) * N
        end = min(L, start + N)
        blocks.append([int(v) % q for v in a_vec[start:end]])
    return blocks


def blocks_to_vec(blocks: Sequence[Sequence[int]], q: int) -> List[int]:
    """Concatenate polynomial coefficient blocks back into length-L Z_q vector."""
    out: List[int] = []
    for blk in blocks:
        out.extend(int(v) % q for v in blk)
    return out


def unpack_intcrt(
    S_vec: Sequence[int],
    moduli: Sequence[int],
    q: int,
    u: int,
    Q_ell: int,
) -> List[Union[int, float]]:
    """Non-negative canonical representative rep_q -> CRT residues -> center -> trim -> dequantize."""
    k = len(moduli)
    L = (u + k - 1) // k
    if len(S_vec) != L:
        raise ValueError(f"Expected packed vector length L={L}, got {len(S_vec)}")

    x_hat: List[int] = []
    for g in range(L):
        # Critical: non-negative canonical representative in [0, q), NOT centered mod q
        a_g = int(S_vec[g]) % q
        for mj in moduli:
            r_gj = a_g % mj
            x_hat.append(center_mod(r_gj, mj))

    x_trimmed = x_hat[:u]
    if Q_ell == 1:
        return x_trimmed
    return [val / Q_ell for val in x_trimmed]


def encode_same_stage_crt(s: Sequence[Number], params: DPLMSSParams) -> Tuple[List[int], List[List[int]]]:
    """Full encoding pipeline: quantize -> Tier-1 IntCRT -> Tier-2 PolyCoef blocks."""
    x = quantize(s, params.u, params.delta, params.Q_ell)
    if params.use_crt:
        a_vec = pack_intcrt(x, params.moduli, params.q)
    else:
        # Unpacked baseline: each coordinate in (-m_0/2, m_0/2) mapped to [0, m_0) subset [0, q)
        m0 = params.moduli[0]
        a_vec = [xi % m0 for xi in x]
    blocks = polycoef_blocks(a_vec, params.N, params.q)
    return a_vec, blocks


def decode_same_stage_crt(S_vec: Sequence[int], params: DPLMSSParams) -> List[Union[int, float]]:
    """Full decoding pipeline: rep_q -> CRT/single-mod unpack -> trim -> dequantize."""
    return unpack_intcrt(S_vec, params.moduli, params.q, params.u, params.Q_ell)
