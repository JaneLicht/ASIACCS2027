"""Same-field, same-security-model baselines for fair ablation studies (E1-E3)."""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple, Union

from .codec import Number, decode_same_stage_crt, encode_same_stage_crt, quantize
from .field import mat_inv_mod, mat_mul_mod, mat_vec_mul_mod
from .masks import PRG_mask
from .params import DPLMSSParams
from .protocol import PseudoShare, PublicParameters, setup


# ---------------------------------------------------------------------------
# Baseline 1: Public-Shift PRG MSSS (C_1 = I_n, no C_2, no M_{i,2})
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ShiftParticipantState:
    participant_id: int
    seed_j: bytes


@dataclass(frozen=True)
class ShiftStageDescriptor:
    stage_id: int
    Y_i: Tuple[Tuple[int, ...], ...]  # L x n


@dataclass
class ShiftDealerState:
    participant_states: List[ShiftParticipantState]
    stage_descriptors: List[ShiftStageDescriptor]


def _rand_bytes(nbytes: int, rng: Optional[object]) -> bytes:
    if rng is None:
        return secrets.token_bytes(nbytes)
    return bytes(rng.randrange(0, 256) for _ in range(nbytes))


def _rand_zq(q: int, rng: Optional[object]) -> int:
    if rng is None:
        return secrets.randbelow(q)
    return rng.randrange(0, q)


def shift_share_gen(
    pp: PublicParameters,
    secrets_list: Sequence[Sequence[Number]],
    rng: Optional[object] = None,
) -> ShiftDealerState:
    """Public-shift PRG baseline: Y_i = B_i G - Z_i (mod q), C_1 = I_n."""
    params = pp.params
    if len(secrets_list) != params.m:
        raise ValueError(f"Expected {params.m} stage secrets, got {len(secrets_list)}")

    q = params.q
    n = params.n
    t = params.t
    L = params.L
    seed_bytes = params.lambda_bits // 8
    seeds = [_rand_bytes(seed_bytes, rng) for _ in range(n)]
    part_states = [
        ShiftParticipantState(participant_id=j + 1, seed_j=seeds[j])
        for j in range(n)
    ]

    v_prefix = pp.v[: t - 1]
    v_t_inv = pow(pp.v[t - 1], -1, q)
    stage_descs: List[ShiftStageDescriptor] = []

    for i in range(1, params.m + 1):
        S_i, _ = encode_same_stage_crt(secrets_list[i - 1], params)
        B_i: List[List[int]] = []
        for row in range(L):
            b_row = [_rand_zq(q, rng) for _ in range(t - 1)]
            dot_prefix = sum(b_row[c] * v_prefix[c] for c in range(t - 1)) % q
            b_t = ((S_i[row] - dot_prefix) * v_t_inv) % q
            b_row.append(b_t)
            B_i.append(b_row)

        BG = mat_mul_mod(B_i, pp.G, q)

        Z_cols: List[List[int]] = []
        for j in range(n):
            z_ij: List[int] = []
            for beta in range(1, params.B_blk + 1):
                K_beta = params.block_len(beta)
                z_ij.extend(PRG_mask(seeds[j], i, beta, K_beta, q, params.lambda_bits))
            Z_cols.append(z_ij)

        Y_i = tuple(
            tuple((BG[r][c] - Z_cols[c][r]) % q for c in range(n))
            for r in range(L)
        )
        stage_descs.append(ShiftStageDescriptor(stage_id=i, Y_i=Y_i))

    return ShiftDealerState(participant_states=part_states, stage_descriptors=stage_descs)


def shift_pseudo_share_gen(
    pp: PublicParameters,
    st: ShiftParticipantState,
    desc: ShiftStageDescriptor,
) -> PseudoShare:
    """Participant computes ps_j^{(i)} = Y_i[:, j] + z_{i,j} (mod q)."""
    params = pp.params
    q = params.q
    i = desc.stage_id
    j_idx = st.participant_id - 1

    z_ij: List[int] = []
    for beta in range(1, params.B_blk + 1):
        K_beta = params.block_len(beta)
        z_ij.extend(PRG_mask(st.seed_j, i, beta, K_beta, q, params.lambda_bits))

    ps_vec = tuple((desc.Y_i[r][j_idx] + z_ij[r]) % q for r in range(params.L))
    return PseudoShare(participant_id=st.participant_id, stage_id=i, vector=ps_vec)


# ---------------------------------------------------------------------------
# Baseline 2: Direct Compact Base-B Integer Packing (Mixed-Radix Alternative)
# ---------------------------------------------------------------------------

def pack_compact_base(
    s: Sequence[Number],
    params: DPLMSSParams,
    base_B: int,
) -> List[int]:
    """Pack k signed quantized coordinates into one integer in [0, B^k) subset [0, q)."""
    x = quantize(s, params.u, params.delta, params.Q_ell)
    k = params.k
    L = params.L
    offset = int(params.delta * params.Q_ell) + 1
    if 2 * offset > base_B:
        raise ValueError(f"Base B={base_B} too small for offset={offset}")
    if pow(base_B, k) > params.q:
        raise ValueError(f"B^k={pow(base_B, k)} exceeds q={params.q}")

    padded = list(x) + [0] * (k * L - params.u)
    out: List[int] = []
    for g in range(L):
        acc = 0
        mult = 1
        base = g * k
        for j in range(k):
            y_gj = padded[base + j] + offset
            acc += y_gj * mult
            mult *= base_B
        out.append(acc)
    return out


def unpack_compact_base(
    S_vec: Sequence[int],
    params: DPLMSSParams,
    base_B: int,
) -> List[Union[int, float]]:
    """Unpack base-B packed integers using rep_q -> base-B digits -> unshift -> dequantize."""
    offset = int(params.delta * params.Q_ell) + 1
    x_hat: List[int] = []
    for val in S_vec:
        a_g = int(val) % params.q
        for _ in range(params.k):
            digit = a_g % base_B
            a_g //= base_B
            x_hat.append(digit - offset)
    trimmed = x_hat[: params.u]
    if params.Q_ell == 1:
        return trimmed
    return [v / params.Q_ell for v in trimmed]
