"""Reproducible benchmark suite (E1-E3, microbenchmarks, communication) for revised DP-LMSS."""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Callable, Dict, List

from asia_ccs_impl.baselines import (
    pack_compact_base,
    shift_pseudo_share_gen,
    shift_share_gen,
    unpack_compact_base,
)
from asia_ccs_impl.codec import decode_same_stage_crt, encode_same_stage_crt
from asia_ccs_impl.field import mat_inv_mod, mat_mul_mod, mat_vec_mul_mod
from asia_ccs_impl.masks import H_RLWE, PRF_LWE, PRG_mask, expand_public_M2
from asia_ccs_impl.params import DPLMSSParams
from asia_ccs_impl.protocol import (
    ParticipantState,
    PseudoShare,
    StageDescriptor,
    pseudo_share_gen,
    reconstruct,
    setup,
    share_distribution,
    share_gen,
)
from asia_ccs_impl.serialization import (
    serialize_participant_state,
    serialize_pseudo_share,
    serialize_stage_descriptor,
)

PAPER_Q_60 = 1152921504606830593  # 60-bit prime == 1 (mod 2*8192)
PAPER_MODULI = (131101, 131111, 131113)  # > 2*1*65536 + 1 = 131073, product < PAPER_Q_60


def _stats_ms(samples_sec: List[float]) -> Dict[str, float]:
    ms = [s * 1000.0 for s in samples_sec]
    return {
        "n_samples": len(ms),
        "median_ms": round(statistics.median(ms), 4),
        "mean_ms": round(statistics.mean(ms), 4),
        "stdev_ms": round(statistics.stdev(ms), 4) if len(ms) > 1 else 0.0,
        "min_ms": round(min(ms), 4),
        "max_ms": round(max(ms), 4),
    }


def _time_fn(fn: Callable[[], Any], warmup: int = 1, iters: int = 5) -> Dict[str, float]:
    for _ in range(warmup):
        fn()
    samples: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        samples.append(t1 - t0)
    return _stats_ms(samples)


def get_env_metadata() -> Dict[str, Any]:
    return {
        "python_version": sys.version.split()[0],
        "rng_mode": "deterministic_test_seed_for_reproducibility",
    }


def _measure_peak_kb(fn: Callable[[], Any]) -> float:
    """Measure peak Python allocation in KiB in an isolated pass (never during timing)."""
    tracemalloc.start()
    try:
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return round(peak_bytes / 1024.0, 2)


def comm_theory_and_serialized(
    params: DPLMSSParams,
    full_outputs: tuple[ParticipantState, StageDescriptor, PseudoShare] | None = None,
) -> Dict[str, Any]:
    """Compute theoretical bit-level model and actual serialized byte sizes.

    If `full_outputs` is provided (from a full-mode protocol run), serializes those
    exact protocol messages directly. Otherwise, constructs dimension-matched Z_q
    messages and records `serialization_source = "dimension_matched_wire_framing"`.
    """
    b_q = params.b_q
    n, t, L, m = params.n, params.t, params.L, params.m
    lam = params.lambda_bits

    # Theoretical bit-packed sizes
    c_state_bits_one = (n + L) * b_q + lam
    c_state_bits_all = n * c_state_bits_one
    c_public_bits_stage = L * n * b_q
    c_pseudo_bits_t = t * L * b_q
    c_pseudo_bits_n = n * L * b_q
    c_total_t_bits = c_state_bits_all + m * (c_public_bits_stage + c_pseudo_bits_t)

    if full_outputs is not None:
        st0, desc0, ps0 = full_outputs
        source = "full_protocol_output"
    else:
        rng = random.Random(42)
        q = params.q
        st0 = ParticipantState(
            participant_id=1,
            c_j1=tuple(rng.randrange(0, q) for _ in range(n)),
            c_j2=tuple(rng.randrange(0, q) for _ in range(L)),
            seed_j=bytes(rng.randrange(0, 256) for _ in range(lam // 8)),
        )
        desc0 = StageDescriptor(
            stage_id=1,
            M_i1=tuple(tuple(rng.randrange(0, q) for _ in range(n)) for _ in range(L)),
        )
        ps0 = PseudoShare(
            participant_id=1,
            stage_id=1,
            vector=tuple(rng.randrange(0, q) for _ in range(L)),
        )
        source = "dimension_matched_wire_framing"

    _, rep_st = serialize_participant_state(st0, params)
    _, rep_pub = serialize_stage_descriptor(desc0, params)
    _, rep_ps = serialize_pseudo_share(ps0, params)

    return {
        "u": params.u,
        "k": params.k,
        "L": L,
        "B_blk": params.B_blk,
        "b_q": b_q,
        "serialization_source": source,
        "theory_state_one_bytes": (c_state_bits_one + 7) // 8,
        "theory_state_all_bytes": (c_state_bits_all + 7) // 8,
        "theory_public_stage_bytes": (c_public_bits_stage + 7) // 8,
        "theory_pseudo_one_bytes": (L * b_q + 7) // 8,
        "theory_pseudo_t_bytes": (c_pseudo_bits_t + 7) // 8,
        "theory_pseudo_n_bytes": (c_pseudo_bits_n + 7) // 8,
        "theory_total_m_stages_t_bytes": (c_total_t_bits + 7) // 8,
        "serialized_state_one_bytes": rep_st.serialized_bytes,
        "serialized_public_stage_bytes": rep_pub.serialized_bytes,
        "serialized_pseudo_one_bytes": rep_ps.serialized_bytes,
    }


def bench_protocol_full(
    params: DPLMSSParams, label: str, iters: int = 3
) -> tuple[Dict[str, Any], tuple[ParticipantState, StageDescriptor, PseudoShare]]:
    """Measure Setup, CRT encode/decode, ShareGen/stage, PseudoShareGen, Reconstruct, and peak memory."""
    secrets_list = [
        [((i * 7 + j) % 19 - 9) / 10.0 for j in range(params.u)]
        for i in range(params.m)
    ]

    t_setup = _time_fn(lambda: setup(params, rng=random.Random(101), verify_small_rank=False), warmup=1, iters=iters)
    pp = setup(params, rng=random.Random(101), verify_small_rank=False)

    t_enc = _time_fn(lambda: encode_same_stage_crt(secrets_list[0], params), warmup=1, iters=max(iters, 5))
    a_vec, _ = encode_same_stage_crt(secrets_list[0], params)
    t_dec = _time_fn(lambda: decode_same_stage_crt(a_vec, params), warmup=1, iters=max(iters, 5))

    # Timing strictly WITHOUT tracemalloc active
    t_share = _time_fn(lambda: share_gen(pp, secrets_list, rng=random.Random(202)), warmup=1, iters=iters)
    # Isolated peak memory pass
    peak_share_kb = _measure_peak_kb(lambda: share_gen(pp, secrets_list, rng=random.Random(202)))

    dealer = share_gen(pp, secrets_list, rng=random.Random(202))
    part_map = share_distribution(dealer)
    desc0 = dealer.stage_descriptors[0]

    t_ps_single = _time_fn(lambda: pseudo_share_gen(pp, part_map[1], desc0), warmup=1, iters=iters)
    t_ps_all = _time_fn(
        lambda: [pseudo_share_gen(pp, part_map[j], desc0) for j in range(1, params.n + 1)],
        warmup=1,
        iters=iters,
    )
    ps_list = [pseudo_share_gen(pp, part_map[j], desc0) for j in range(1, params.t + 1)]
    t_recon = _time_fn(lambda: reconstruct(pp, ps_list), warmup=1, iters=max(iters, 5))

    report = {
        "label": label,
        "params": {
            "n": params.n, "t": params.t, "m": params.m, "u": params.u,
            "k": params.k, "L": params.L, "N": params.N, "b_q": params.b_q,
            "use_crt": params.use_crt, "mask_mode": params.mask_mode,
        },
        "timings": {
            "setup": t_setup,
            "crt_encode_stage": t_enc,
            "crt_decode_stage": t_dec,
            "share_gen_all_stages": t_share,
            "share_gen_per_stage_median_ms": round(t_share["median_ms"] / params.m, 4),
            "pseudo_share_single": t_ps_single,
            "pseudo_share_all_n": t_ps_all,
            "reconstruct_t": t_recon,
        },
        "peak_memory_sharegen_kb": peak_share_kb,
    }
    return report, (part_map[1], desc0, ps_list[0])


def bench_micro_ops(params: DPLMSSParams) -> Dict[str, Any]:
    """Measure individual DP-LMSS operations listed in Section 6."""
    rng = random.Random(77)
    pp = setup(params, rng=rng, verify_small_rank=False)
    C1 = [[rng.randrange(0, params.q) for _ in range(params.n)] for _ in range(params.n)]
    C2 = [[rng.randrange(0, params.q) for _ in range(params.n)] for _ in range(params.L)]
    B_i = [[rng.randrange(0, params.q) for _ in range(params.t)] for _ in range(params.L)]
    c_j1 = [rng.randrange(0, params.q) for _ in range(params.n)]
    c_j2_b = [rng.randrange(0, params.q) for _ in range(params.block_len(1))]
    seed_j = b"\x01" * 16

    t_c1_inv = _time_fn(lambda: mat_inv_mod(C1, params.q), warmup=1, iters=5)
    t_bg = _time_fn(lambda: mat_mul_mod(B_i, pp.G, params.q), warmup=1, iters=5)
    M2_1 = expand_public_M2(pp.seed_M, 1, 1, params.block_len(1), params.q)
    t_m2_expand = _time_fn(lambda: expand_public_M2(pp.seed_M, 1, 1, params.block_len(1), params.q), warmup=1, iters=3)
    t_m2_c2 = _time_fn(lambda: mat_mul_mod(M2_1, C2[: params.block_len(1)], params.q), warmup=1, iters=3)
    t_h_rlwe = _time_fn(lambda: H_RLWE(c_j1, 1, 1, seed_j, params, pp.seed_H), warmup=1, iters=3)
    t_prf_lwe = _time_fn(lambda: PRF_LWE(c_j2_b, 1, 1, seed_j, params, pp.seed_prf), warmup=1, iters=3)
    t_prg = _time_fn(lambda: PRG_mask(seed_j, 1, 1, params.block_len(1), params.q, params.lambda_bits), warmup=1, iters=5)

    return {
        "N": params.N,
        "u": params.u,
        "L": params.L,
        "n": params.n,
        "t": params.t,
        "C1_inv": t_c1_inv,
        "Bi_G": t_bg,
        "M2_expand": t_m2_expand,
        "M2_C2_mul": t_m2_c2,
        "H_RLWE": t_h_rlwe,
        "PRF_LWE": t_prf_lwe,
        "PRG_mask": t_prg,
    }


def bench_e2_packing(u: int = 8192) -> Dict[str, Any]:
    """E2: Compare IntCRT packing vs Direct Compact Base-B packing at u=8192, k=3."""
    params = DPLMSSParams(
        n=8, t=5, m=1, u=u, k=3, N=8192, q=PAPER_Q_60,
        moduli=PAPER_MODULI, ell=16, delta=1.0,
    )
    s = [((i % 21) - 10) / 10.0 for i in range(u)]
    base_B = 131101  # > 2*65536 + 1, 131101^3 < PAPER_Q_60

    t_crt_enc = _time_fn(lambda: encode_same_stage_crt(s, params), warmup=1, iters=5)
    a_crt, _ = encode_same_stage_crt(s, params)
    t_crt_dec = _time_fn(lambda: decode_same_stage_crt(a_crt, params), warmup=1, iters=5)

    t_base_enc = _time_fn(lambda: pack_compact_base(s, params, base_B), warmup=1, iters=5)
    a_base = pack_compact_base(s, params, base_B)
    t_base_dec = _time_fn(lambda: unpack_compact_base(a_base, params, base_B), warmup=1, iters=5)

    return {
        "u": u,
        "k": 3,
        "L": params.L,
        "intcrt_encode": t_crt_enc,
        "intcrt_decode": t_crt_dec,
        "compact_base_encode": t_base_enc,
        "compact_base_decode": t_base_dec,
    }


def bench_e3_public_shift(params: DPLMSSParams, iters: int = 3) -> Dict[str, Any]:
    """E3: Public-Shift PRG baseline (C_1 = I_n, no C_2, no M_{i,2}) under identical params."""
    pp = setup(params, rng=random.Random(101), verify_small_rank=False)
    secrets_list = [
        [((i * 7 + j) % 19 - 9) / 10.0 for j in range(params.u)]
        for i in range(params.m)
    ]
    # Timing strictly WITHOUT tracemalloc active
    t_share = _time_fn(lambda: shift_share_gen(pp, secrets_list, rng=random.Random(202)), warmup=1, iters=iters)
    # Isolated peak memory pass (matching E1 methodology)
    peak_share_kb = _measure_peak_kb(lambda: shift_share_gen(pp, secrets_list, rng=random.Random(202)))
    dealer = shift_share_gen(pp, secrets_list, rng=random.Random(202))
    desc0 = dealer.stage_descriptors[0]
    t_ps_single = _time_fn(lambda: shift_pseudo_share_gen(pp, dealer.participant_states[0], desc0), warmup=1, iters=iters)
    t_ps_all = _time_fn(
        lambda: [shift_pseudo_share_gen(pp, dealer.participant_states[j], desc0) for j in range(params.n)],
        warmup=1,
        iters=iters,
    )
    ps_list = [shift_pseudo_share_gen(pp, dealer.participant_states[j], desc0) for j in range(params.t)]
    t_recon = _time_fn(lambda: reconstruct(pp, ps_list), warmup=1, iters=max(iters, 5))
    return {
        "n": params.n, "t": params.t, "m": params.m, "u": params.u, "L": params.L, "N": params.N,
        "share_gen_all_stages": t_share,
        "share_gen_per_stage_median_ms": round(t_share["median_ms"] / params.m, 4),
        "pseudo_share_single": t_ps_single,
        "pseudo_share_all_n": t_ps_all,
        "reconstruct_t": t_recon,
        "peak_memory_sharegen_kb": peak_share_kb,
    }


def main() -> None:
    results: Dict[str, Any] = {"environment": get_env_metadata()}

    # Parameter groups P1 (N=4096) and P2 (N=8192) for full protocol timing
    p1_crt = DPLMSSParams(
        n=8, t=5, m=3, u=192, k=3, N=4096, q=PAPER_Q_60,
        moduli=PAPER_MODULI, ell=16, delta=1.0, use_crt=True,
    )
    p1_nocrt = DPLMSSParams(
        n=8, t=5, m=3, u=192, k=1, N=4096, q=PAPER_Q_60,
        moduli=(PAPER_MODULI[0],), ell=16, delta=1.0, use_crt=False,
    )
    p2_crt = DPLMSSParams(
        n=8, t=5, m=3, u=384, k=3, N=8192, q=PAPER_Q_60,
        moduli=PAPER_MODULI, ell=16, delta=1.0, use_crt=True,
    )
    p2_nocrt = DPLMSSParams(
        n=8, t=5, m=3, u=384, k=1, N=8192, q=PAPER_Q_60,
        moduli=(PAPER_MODULI[0],), ell=16, delta=1.0, use_crt=False,
    )

    print("Running microbenchmarks...", flush=True)
    results["micro_ops"] = {
        "P1_N4096_u192_L64": bench_micro_ops(p1_crt),
        "P2_N8192_u384_L128": bench_micro_ops(p2_crt),
    }

    print("Running E1 (CRT vs No-CRT)...", flush=True)
    p1_crt_m1 = DPLMSSParams(
        n=8, t=5, m=1, u=192, k=3, N=4096, q=PAPER_Q_60,
        moduli=PAPER_MODULI, ell=16, delta=1.0, use_crt=True,
    )
    p1_nocrt_m1 = DPLMSSParams(
        n=8, t=5, m=1, u=192, k=1, N=4096, q=PAPER_Q_60,
        moduli=(PAPER_MODULI[0],), ell=16, delta=1.0, use_crt=False,
    )
    p2_crt_m1 = DPLMSSParams(
        n=8, t=5, m=1, u=384, k=3, N=8192, q=PAPER_Q_60,
        moduli=PAPER_MODULI, ell=16, delta=1.0, use_crt=True,
    )
    p2_nocrt_m1 = DPLMSSParams(
        n=8, t=5, m=1, u=384, k=1, N=8192, q=PAPER_Q_60,
        moduli=(PAPER_MODULI[0],), ell=16, delta=1.0, use_crt=False,
    )
    results["E1_protocol"] = {}
    full_outputs_map: Dict[str, tuple[ParticipantState, StageDescriptor, PseudoShare]] = {}
    for name, p_cfg in [
        ("P1_CRT", p1_crt_m1),
        ("P1_NoCRT", p1_nocrt_m1),
        ("P2_CRT", p2_crt_m1),
        ("P2_NoCRT", p2_nocrt_m1),
    ]:
        print(f"  benchmarking {name}...", flush=True)
        rep, outs = bench_protocol_full(p_cfg, name, iters=3)
        results["E1_protocol"][name] = rep
        full_outputs_map[name] = outs

    print("Running E2 (IntCRT vs Compact Base-B at u=8192)...", flush=True)
    results["E2_packing_u8192"] = bench_e2_packing(u=8192)

    print("Running E3 (Public-Shift PRG baseline)...", flush=True)
    results["E3_public_shift"] = {
        "P1_Shift_CRT": bench_e3_public_shift(p1_crt_m1, iters=3),
        "P2_Shift_CRT": bench_e3_public_shift(p2_crt_m1, iters=3),
    }

    print("Computing communication and serialized payload sizes (including u=8192)...", flush=True)
    p_u8192_crt = DPLMSSParams(
        n=8, t=5, m=3, u=8192, k=3, N=8192, q=PAPER_Q_60,
        moduli=PAPER_MODULI, ell=16, delta=1.0, use_crt=True,
    )
    p_u8192_nocrt = DPLMSSParams(
        n=8, t=5, m=3, u=8192, k=1, N=8192, q=PAPER_Q_60,
        moduli=(PAPER_MODULI[0],), ell=16, delta=1.0, use_crt=False,
    )
    results["communication"] = {
        "P1_CRT": comm_theory_and_serialized(p1_crt, full_outputs=full_outputs_map["P1_CRT"]),
        "P1_NoCRT": comm_theory_and_serialized(p1_nocrt, full_outputs=full_outputs_map["P1_NoCRT"]),
        "P2_CRT": comm_theory_and_serialized(p2_crt, full_outputs=full_outputs_map["P2_CRT"]),
        "P2_NoCRT": comm_theory_and_serialized(p2_nocrt, full_outputs=full_outputs_map["P2_NoCRT"]),
        "Large_u8192_CRT": comm_theory_and_serialized(p_u8192_crt, full_outputs=None),
        "Large_u8192_NoCRT": comm_theory_and_serialized(p_u8192_nocrt, full_outputs=None),
    }

    out_path = Path(__file__).resolve().parent.parent / "results" / "benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
