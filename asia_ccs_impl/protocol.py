"""Core DP-LMSS protocol: Setup, ShareGen, ShareDistribution, PseudoShareGen, Reconstruct."""

from __future__ import annotations

import itertools
import math
import secrets
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple, Union

from .codec import decode_same_stage_crt, encode_same_stage_crt, Number
from .field import mat_inv_mod, mat_mul_mod, mat_vec_mul_mod
from .masks import eval_stage_mask, expand_public_M2
from .params import DPLMSSParams


@dataclass(frozen=True)
class PublicParameters:
    params: DPLMSSParams
    G: Tuple[Tuple[int, ...], ...]  # t x n
    v: Tuple[int, ...]               # length t
    seed_M: bytes
    seed_H: bytes
    seed_prf: bytes
    eval_points: Tuple[int, ...]     # alpha_1 .. alpha_n
    alpha_star: int


@dataclass(frozen=True)
class ParticipantState:
    """Strictly isolated private state for participant P_j (1-indexed)."""
    participant_id: int
    c_j1: Tuple[int, ...]  # length n
    c_j2: Tuple[int, ...]  # length L
    seed_j: bytes


@dataclass(frozen=True)
class StageDescriptor:
    """Public stage announcement pub_i = (i, M_{i,1})."""
    stage_id: int
    M_i1: Tuple[Tuple[int, ...], ...]  # L x n


@dataclass(frozen=True)
class PseudoShare:
    participant_id: int
    stage_id: int
    vector: Tuple[int, ...]  # length L


@dataclass
class DealerState:
    C1: List[List[int]]
    C1_inv: List[List[int]]
    C2: List[List[int]]
    participant_states: List[ParticipantState]
    stage_descriptors: List[StageDescriptor]
    B_matrices: Optional[List[List[List[int]]]] = None  # populated only if requested for tests


def _rand_bytes(nbytes: int, rng: Optional[object]) -> bytes:
    if rng is None:
        return secrets.token_bytes(nbytes)
    return bytes(rng.randrange(0, 256) for _ in range(nbytes))


def _rand_zq(q: int, rng: Optional[object]) -> int:
    if rng is None:
        return secrets.randbelow(q)
    return rng.randrange(0, q)


def verify_vandermonde_full_rank(
    G: Sequence[Sequence[int]],
    v: Sequence[int],
    q: int,
    t: int,
) -> bool:
    """Exhaustively check every t-column subset of [G | v] is invertible mod q (for small params)."""
    n = len(G[0])
    aug_cols = [[G[r][c] for r in range(t)] for c in range(n)] + [list(v)]
    for comb in itertools.combinations(range(n + 1), t):
        submat = [[aug_cols[col][row] for col in comb] for row in range(t)]
        try:
            mat_inv_mod(submat, q)
        except ValueError:
            return False
    return True


def setup(
    params: DPLMSSParams,
    rng: Optional[object] = None,
    verify_small_rank: bool = True,
) -> PublicParameters:
    """System Setup: construct Vandermonde [G | v] and sample public master seeds."""
    q = params.q
    n = params.n
    t = params.t

    # Choose n + 1 pairwise distinct non-zero points in Z_q^*
    # Sequential 1..n+1 is guaranteed distinct and non-zero since q > n + 1,
    # and Vandermonde determinant is nonzero for any distinct points.
    points = list(range(1, n + 2))
    eval_points = tuple(points[:n])
    alpha_star = points[n]
    if alpha_star == 0 or len(set(points)) != n + 1:
        raise RuntimeError("Failed to construct n+1 distinct non-zero evaluation points")

    G = tuple(
        tuple(pow(alpha_j, row, q) for alpha_j in eval_points)
        for row in range(t)
    )
    v = tuple(pow(alpha_star, row, q) for row in range(t))
    if v[-1] % q == 0:
        raise RuntimeError("v_t must be invertible modulo q")

    if verify_small_rank and math.comb(n + 1, t) <= 1000:
        if not verify_vandermonde_full_rank(G, v, q, t):
            raise RuntimeError("Augmented matrix [G | v] failed full-rank check")

    seed_bytes = params.lambda_bits // 8
    seed_M = _rand_bytes(seed_bytes, rng)
    seed_H = _rand_bytes(seed_bytes, rng)
    seed_prf = _rand_bytes(seed_bytes, rng)

    return PublicParameters(
        params=params,
        G=G,
        v=v,
        seed_M=seed_M,
        seed_H=seed_H,
        seed_prf=seed_prf,
        eval_points=eval_points,
        alpha_star=alpha_star,
    )


def _blockwise_M2_mul_C2(
    seed_M: bytes,
    i: int,
    C2: Sequence[Sequence[int]],
    params: DPLMSSParams,
) -> List[List[int]]:
    """Compute M_{i,2} * C_2 mod q blockwise without materializing full L x L matrix."""
    out: List[List[int]] = []
    for beta in range(1, params.B_blk + 1):
        K_beta = params.block_len(beta)
        start = (beta - 1) * params.N
        M2_beta = expand_public_M2(seed_M, i, beta, K_beta, params.q)
        C2_beta = C2[start : start + K_beta]
        out.extend(mat_mul_mod(M2_beta, C2_beta, params.q))
    return out


def share_gen(
    pp: PublicParameters,
    secrets_list: Sequence[Sequence[Number]],
    rng: Optional[object] = None,
    keep_B_for_test: bool = False,
) -> DealerState:
    """Dealer ShareGen: generate invariant master shares and m stage descriptors."""
    params = pp.params
    if len(secrets_list) != params.m:
        raise ValueError(f"Expected {params.m} stage secrets, got {len(secrets_list)}")

    q = params.q
    n = params.n
    t = params.t
    L = params.L

    # Step 1: Sample C_1 (invertible n x n) and C_2 (L x n)
    while True:
        C1 = [[_rand_zq(q, rng) for _ in range(n)] for _ in range(n)]
        try:
            C1_inv = mat_inv_mod(C1, q)
            break
        except ValueError:
            continue

    C2 = [[_rand_zq(q, rng) for _ in range(n)] for _ in range(L)]
    seed_bytes = params.lambda_bits // 8
    seeds = [_rand_bytes(seed_bytes, rng) for _ in range(n)]

    participant_states: List[ParticipantState] = []
    for j in range(n):
        c_j1 = tuple(C1[row][j] for row in range(n))
        c_j2 = tuple(C2[row][j] for row in range(L))
        participant_states.append(
            ParticipantState(
                participant_id=j + 1,
                c_j1=c_j1,
                c_j2=c_j2,
                seed_j=seeds[j],
            )
        )

    v_prefix = pp.v[: t - 1]
    v_t_inv = pow(pp.v[t - 1], -1, q)

    stage_descriptors: List[StageDescriptor] = []
    B_list: List[List[List[int]]] = []

    # Step 2: Per-stage embedding
    for i in range(1, params.m + 1):
        S_i, _ = encode_same_stage_crt(secrets_list[i - 1], params)

        # Construct B_i = [B_{i,1} | b_{i,t}] such that B_i * v == S_i (mod q)
        B_i: List[List[int]] = []
        for row in range(L):
            b_row = [_rand_zq(q, rng) for _ in range(t - 1)]
            dot_prefix = sum(b_row[c] * v_prefix[c] for c in range(t - 1)) % q
            b_t = ((S_i[row] - dot_prefix) * v_t_inv) % q
            b_row.append(b_t)
            B_i.append(b_row)

        if keep_B_for_test:
            B_list.append(B_i)

        BG = mat_mul_mod(B_i, pp.G, q)  # L x n
        M2_C2 = _blockwise_M2_mul_C2(pp.seed_M, i, C2, params)  # L x n

        # Compute Z_i columns
        Z_cols: List[List[int]] = []
        for j in range(n):
            ps_state = participant_states[j]
            z_ij = eval_stage_mask(
                ps_state.c_j1,
                ps_state.c_j2,
                i,
                ps_state.seed_j,
                params,
                pp.seed_H,
                pp.seed_prf,
            )
            Z_cols.append(z_ij)

        rhs = [
            [(BG[r][c] - M2_C2[r][c] - Z_cols[c][r]) % q for c in range(n)]
            for r in range(L)
        ]
        M_i1 = mat_mul_mod(rhs, C1_inv, q)
        stage_descriptors.append(
            StageDescriptor(
                stage_id=i,
                M_i1=tuple(tuple(row) for row in M_i1),
            )
        )

    return DealerState(
        C1=C1,
        C1_inv=C1_inv,
        C2=C2,
        participant_states=participant_states,
        stage_descriptors=stage_descriptors,
        B_matrices=B_list if keep_B_for_test else None,
    )


def share_distribution(dealer_state: DealerState) -> Dict[int, ParticipantState]:
    """Return mapping participant_id -> isolated ParticipantState."""
    return {st.participant_id: st for st in dealer_state.participant_states}


def pseudo_share_gen(
    pp: PublicParameters,
    participant_state: ParticipantState,
    stage_desc: StageDescriptor,
) -> PseudoShare:
    """Participant-side PseudoShareGen using ONLY public params, own state, and stage descriptor."""
    params = pp.params
    q = params.q
    i = stage_desc.stage_id

    # M_{i,1} * c_{j,1}
    term1 = mat_vec_mul_mod(stage_desc.M_i1, participant_state.c_j1, q)

    # Blockwise M_{i,2} * c_{j,2}
    term2: List[int] = []
    for beta in range(1, params.B_blk + 1):
        K_beta = params.block_len(beta)
        start = (beta - 1) * params.N
        c_j2_beta = participant_state.c_j2[start : start + K_beta]
        M2_beta = expand_public_M2(pp.seed_M, i, beta, K_beta, q)
        term2.extend(mat_vec_mul_mod(M2_beta, c_j2_beta, q))

    # Deterministic ephemeral mask z_{i,j}
    z_ij = eval_stage_mask(
        participant_state.c_j1,
        participant_state.c_j2,
        i,
        participant_state.seed_j,
        params,
        pp.seed_H,
        pp.seed_prf,
    )

    ps_vec = tuple((t1 + t2 + z) % q for t1, t2, z in zip(term1, term2, z_ij))
    return PseudoShare(
        participant_id=participant_state.participant_id,
        stage_id=i,
        vector=ps_vec,
    )


def reconstruct(
    pp: PublicParameters,
    pseudo_shares: Sequence[PseudoShare],
) -> List[Union[int, float]]:
    """Threshold reconstruction from at least t valid pseudo-shares for a single stage."""
    params = pp.params
    t = params.t
    q = params.q
    L = params.L

    if len(pseudo_shares) < t:
        raise ValueError(f"Need at least t={t} pseudo-shares, got {len(pseudo_shares)}")

    selected = list(pseudo_shares[:t])
    stage_id = selected[0].stage_id
    pids = [ps.participant_id for ps in selected]
    if len(set(pids)) != t:
        raise ValueError("Duplicate participant_id in pseudo-shares")
    if any(ps.stage_id != stage_id for ps in selected):
        raise ValueError("All pseudo-shares must belong to the same stage")

    # W_i = [g_{j_1} | ... | g_{j_t}] in Z_q^{t x t}
    W_i = [[pp.G[row][pid - 1] for pid in pids] for row in range(t)]
    W_i_inv = mat_inv_mod(W_i, q)

    # E_i in Z_q^{L x t}
    E_i = [[selected[col].vector[row] for col in range(t)] for row in range(L)]

    # B_i = E_i * W_i^{-1} mod q, S_i = B_i * v mod q
    B_i = mat_mul_mod(E_i, W_i_inv, q)
    S_i = mat_vec_mul_mod(B_i, pp.v, q)

    return decode_same_stage_crt(S_i, params)
