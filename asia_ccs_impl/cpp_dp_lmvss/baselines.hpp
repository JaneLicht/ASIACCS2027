#pragma once
// Four fair same-machine C++17 baselines (all using optimized O(t^2 + Lt) Lagrange reconstruction
// and identical quantization precision ell=16, Delta=1):
//   B1: XOF-Shift-MinQ  (Modern He-Dawson / Yang-Chang-Hwang passive public-shift over 18-bit prime q0=131101, 256-bit seeds)
//   B2: DP-LMVSS-NoCRT  (Same 52-bit lattice-mandated BDLOP modulus p, active verifiable, k=1 unpacked)
//   B3: Shamir-Redist   (Per-stage Shamir secret sharing over 18-bit q0=131101; tracks private-channel vs broadcast)
//   B4: Hash-LMSS       (Representative linear-projection lattice MSSS: Pilaram15 / Kumar25 paradigm over 52-bit p)

#include <cmath>
#include <cstdint>
#include <vector>

#include "dp_lmvss.hpp"

namespace dplmvss {

static constexpr uint64_t MIN_Q0 = 131101ULL;  // 18-bit prime > 2 * 1.0 * 2^16 + 1 = 131073

// Quantize secret in [-1, 1]^u to Z_{q0}^u
static inline std::vector<uint64_t> quantize_to_mod(
    const std::vector<double>& secret, uint32_t ell, uint64_t mod) {
    uint64_t Q = (ell == 0) ? 1ULL : (1ULL << ell);
    std::vector<uint64_t> out(secret.size());
    for (size_t i = 0; i < secret.size(); ++i)
        out[i] = signed_mod(round_half_away(secret[i] * static_cast<double>(Q)), mod);
    return out;
}

static inline std::vector<double> dequantize_from_mod(
    const std::vector<uint64_t>& vec, uint32_t ell, uint64_t mod) {
    double invQ = 1.0 / static_cast<double>((ell == 0) ? 1ULL : (1ULL << ell));
    std::vector<double> out(vec.size());
    for (size_t i = 0; i < vec.size(); ++i)
        out[i] = static_cast<double>(center_mod(vec[i], mod)) * invQ;
    return out;
}

// ---------------------------------------------------------------------------
// Baseline 1: XOF-Shift-MinQ (Passive, 256-bit seeds, smallest feasible 18-bit q0=131101)
// ---------------------------------------------------------------------------

struct XofShiftState {
    size_t n, t, u;
    uint64_t q0 = MIN_Q0;
    std::vector<uint8_t> sid;
    std::vector<std::vector<uint8_t>> seeds; // n x 32 bytes
};

struct XofStagePub {
    uint64_t stage_id;
    std::vector<std::vector<uint64_t>> Y; // n x u over Z_{q0}
};

static inline XofShiftState xof_setup(size_t n, size_t t, size_t u, const std::vector<uint8_t>& sid) {
    XofShiftState st;
    st.n = n; st.t = t; st.u = u; st.sid = sid;
    st.seeds.resize(n);
    for (size_t j = 0; j < n; ++j) {
        Shake256 x; x.update(sid); x.update_u64_be(j + 1);
        st.seeds[j] = x.digest(32);
    }
    return st;
}

static inline XofStagePub xof_stage_deal(
    const XofShiftState& st, uint64_t stage_id, const std::vector<double>& secret,
    const std::vector<uint8_t>& dealer_seed) {
    auto s_q = quantize_to_mod(secret, 16, st.q0);
    // Sample (t-1)*u polynomial coeffs
    Shake256 x; x.update(st.sid); x.update(dealer_seed); x.update_u64_be(stage_id);
    auto rvals = sample_uniform_mod_stream(x.digest(32), (st.t - 1) * st.u, st.q0);

    XofStagePub pub;
    pub.stage_id = stage_id;
    pub.Y.assign(st.n, std::vector<uint64_t>(st.u));
    for (size_t j = 1; j <= st.n; ++j) {
        Shake256 xm; xm.update(st.sid); xm.update(st.seeds[j - 1]); xm.update_u64_be(stage_id); xm.update_u64_be(j);
        auto z_j = sample_uniform_mod_stream(xm.digest(32), st.u, st.q0);
        for (size_t idx = 0; idx < st.u; ++idx) {
            uint64_t acc = (st.t > 1) ? rvals[(st.t - 2) * st.u + idx] : s_q[idx];
            if (st.t > 1) {
                for (int ell = static_cast<int>(st.t) - 3; ell >= 0; --ell)
                    acc = add_mod(mul_mod(acc, j, st.q0), rvals[static_cast<size_t>(ell) * st.u + idx], st.q0);
                acc = add_mod(mul_mod(acc, j, st.q0), s_q[idx], st.q0);
            }
            pub.Y[j - 1][idx] = sub_mod(acc, z_j[idx], st.q0);
        }
    }
    return pub;
}

static inline std::vector<uint64_t> xof_ps_gen(
    const XofShiftState& st, size_t pid, const XofStagePub& pub) {
    Shake256 xm; xm.update(st.sid); xm.update(st.seeds[pid - 1]); xm.update_u64_be(pub.stage_id); xm.update_u64_be(pid);
    auto z_j = sample_uniform_mod_stream(xm.digest(32), st.u, st.q0);
    std::vector<uint64_t> ps(st.u);
    for (size_t i = 0; i < st.u; ++i) ps[i] = add_mod(pub.Y[pid - 1][i], z_j[i], st.q0);
    return ps;
}

static inline std::vector<double> xof_reconstruct(
    const XofShiftState& st, const std::vector<size_t>& pids,
    const std::vector<std::vector<uint64_t>>& ps_list,
    const std::vector<uint64_t>* pre_w = nullptr) {
    std::vector<uint64_t> lw;
    const auto& w = pre_w ? *pre_w : (lw = lagrange_weights_at_zero(pids, st.q0));
    std::vector<uint64_t> rec(st.u, 0);
    for (size_t l = 0; l < st.t; ++l) {
        uint64_t wl = w[l];
        for (size_t i = 0; i < st.u; ++i)
            rec[i] = add_mod(rec[i], mul_mod(wl, ps_list[l][i], st.q0), st.q0);
    }
    return dequantize_from_mod(rec, 16, st.q0);
}

// ---------------------------------------------------------------------------
// Baseline 3: Per-Stage Shamir Redistribution over smallest feasible 18-bit q0=131101
// ---------------------------------------------------------------------------

static inline std::vector<std::vector<uint64_t>> shamir_redist_deal(
    size_t n, size_t t, size_t u, uint64_t q0, uint64_t stage_id,
    const std::vector<double>& secret, const std::vector<uint8_t>& dealer_seed) {
    auto s_q = quantize_to_mod(secret, 16, q0);
    Shake256 x; x.update(dealer_seed); x.update_u64_be(stage_id);
    auto rvals = sample_uniform_mod_stream(x.digest(32), (t - 1) * u, q0);
    std::vector<std::vector<uint64_t>> shares(n, std::vector<uint64_t>(u));
    for (size_t j = 1; j <= n; ++j) {
        for (size_t idx = 0; idx < u; ++idx) {
            uint64_t acc = (t > 1) ? rvals[(t - 2) * u + idx] : s_q[idx];
            if (t > 1) {
                for (int ell = static_cast<int>(t) - 3; ell >= 0; --ell)
                    acc = add_mod(mul_mod(acc, j, q0), rvals[static_cast<size_t>(ell) * u + idx], q0);
                acc = add_mod(mul_mod(acc, j, q0), s_q[idx], q0);
            }
            shares[j - 1][idx] = acc;
        }
    }
    return shares;
}

// ---------------------------------------------------------------------------
// Baseline 4: Representative Linear-Projection Lattice MSSS (Pilaram15 / Kumar25 Hash-LMSS)
//   Master share c_j in Z_p^n (n x n invertible C); per stage M_i = (B_i G - H(c_j, i)) C^{-1} mod p.
//   Passive linear-projection paradigm over the same 52-bit prime p (unpacked u elements).
// ---------------------------------------------------------------------------

struct HashLMSSState {
    size_t n, t, u;
    uint64_t p = DEFAULT_P;
    std::vector<uint8_t> sid;
    std::vector<std::vector<uint64_t>> C;     // n x n
    std::vector<std::vector<uint64_t>> C_inv; // n x n
};

static inline std::vector<std::vector<uint64_t>> mat_inv_mod(
    const std::vector<std::vector<uint64_t>>& A, uint64_t p) {
    size_t n = A.size();
    std::vector<std::vector<uint64_t>> aug(n, std::vector<uint64_t>(2 * n, 0));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) aug[i][j] = A[i][j] % p;
        aug[i][n + i] = 1;
    }
    for (size_t col = 0; col < n; ++col) {
        size_t piv = col;
        while (piv < n && aug[piv][col] == 0) ++piv;
        if (piv == n) throw std::runtime_error("Singular matrix");
        if (piv != col) std::swap(aug[piv], aug[col]);
        uint64_t invp = inv_mod(aug[col][col], p);
        for (size_t j = col; j < 2 * n; ++j) aug[col][j] = mul_mod(aug[col][j], invp, p);
        for (size_t r = 0; r < n; ++r) {
            if (r == col || aug[r][col] == 0) continue;
            uint64_t f = aug[r][col];
            for (size_t j = col; j < 2 * n; ++j)
                aug[r][j] = sub_mod(aug[r][j], mul_mod(f, aug[col][j], p), p);
        }
    }
    std::vector<std::vector<uint64_t>> inv(n, std::vector<uint64_t>(n));
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) inv[i][j] = aug[i][n + j];
    return inv;
}

static inline HashLMSSState hashlmss_setup(size_t n, size_t t, size_t u, const std::vector<uint8_t>& sid) {
    HashLMSSState st;
    st.n = n; st.t = t; st.u = u; st.sid = sid;
    uint64_t ctr = 0;
    while (true) {
        Shake256 x; x.update(sid); x.update_u64_be(ctr++);
        auto vals = sample_uniform_mod_stream(x.digest(32), n * n, st.p);
        st.C.assign(n, std::vector<uint64_t>(n));
        for (size_t r = 0; r < n; ++r)
            for (size_t c = 0; c < n; ++c) st.C[r][c] = vals[r * n + c];
        try {
            st.C_inv = mat_inv_mod(st.C, st.p);
            break;
        } catch (...) { continue; }
    }
    return st;
}

static inline std::vector<std::vector<uint64_t>> hashlmss_stage_deal(
    const HashLMSSState& st, uint64_t stage_id, const std::vector<double>& secret,
    const std::vector<uint8_t>& dealer_seed) {
    auto s_p = quantize_to_mod(secret, 16, st.p);
    Shake256 x; x.update(st.sid); x.update(dealer_seed); x.update_u64_be(stage_id);
    auto rvals = sample_uniform_mod_stream(x.digest(32), (st.t - 1) * st.u, st.p);

    // rhs[row][j] = B_i g_j - H(c_j, i) mod p
    std::vector<std::vector<uint64_t>> rhs(st.u, std::vector<uint64_t>(st.n));
    for (size_t j = 1; j <= st.n; ++j) {
        Shake256 xh; xh.update(st.sid); xh.update_u64_be(stage_id); xh.update_u64_be(j);
        for (size_t r = 0; r < st.n; ++r) xh.update_u64_le(st.C[r][j - 1]);
        auto h_j = sample_uniform_mod_stream(xh.digest(32), st.u, st.p);
        for (size_t idx = 0; idx < st.u; ++idx) {
            uint64_t acc = (st.t > 1) ? rvals[(st.t - 2) * st.u + idx] : s_p[idx];
            if (st.t > 1) {
                for (int ell = static_cast<int>(st.t) - 3; ell >= 0; --ell)
                    acc = add_mod(mul_mod(acc, j, st.p), rvals[static_cast<size_t>(ell) * st.u + idx], st.p);
                acc = add_mod(mul_mod(acc, j, st.p), s_p[idx], st.p);
            }
            rhs[idx][j - 1] = sub_mod(acc, h_j[idx], st.p);
        }
    }
    // M_i = rhs * C_inv (u x n)
    std::vector<std::vector<uint64_t>> M_i(st.u, std::vector<uint64_t>(st.n, 0));
    for (size_t idx = 0; idx < st.u; ++idx) {
        for (size_t c = 0; c < st.n; ++c) {
            uint64_t sum = 0;
            for (size_t k = 0; k < st.n; ++k)
                sum = add_mod(sum, mul_mod(rhs[idx][k], st.C_inv[k][c], st.p), st.p);
            M_i[idx][c] = sum;
        }
    }
    return M_i;
}

static inline std::vector<uint64_t> hashlmss_ps_gen(
    const HashLMSSState& st, size_t pid, uint64_t stage_id,
    const std::vector<std::vector<uint64_t>>& M_i) {
    Shake256 xh; xh.update(st.sid); xh.update_u64_be(stage_id); xh.update_u64_be(pid);
    for (size_t r = 0; r < st.n; ++r) xh.update_u64_le(st.C[r][pid - 1]);
    auto h_j = sample_uniform_mod_stream(xh.digest(32), st.u, st.p);
    std::vector<uint64_t> ps(st.u);
    for (size_t idx = 0; idx < st.u; ++idx) {
        uint64_t dot = 0;
        for (size_t k = 0; k < st.n; ++k)
            dot = add_mod(dot, mul_mod(M_i[idx][k], st.C[k][pid - 1], st.p), st.p);
        ps[idx] = add_mod(dot, h_j[idx], st.p);
    }
    return ps;
}

}  // namespace dplmvss
