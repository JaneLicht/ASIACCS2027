#pragma once
// Native C++17 DP-LMVSS (B-Fast: Multi-Receiver MLWE-KEM + XOF-DEM + Amortized BDLOP + Two-Tier Packing)
// Bit-for-bit aligned with asia_ccs_impl/dp_lmvss Python specification prototype.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "shake256.hpp"

namespace dplmvss {

static constexpr size_t RING_N = 256;
static constexpr uint64_t DEFAULT_P = 4503599627368993ULL;      // 52-bit prime, p == 33 (mod 64)
static constexpr uint64_t DEFAULT_PSI_32 = 2566065512935254ULL; // primitive 32nd root mod p
static constexpr uint32_t KEM_Q = 3329U;
static constexpr uint32_t KEM_ZETA = 17U;
static constexpr size_t KEM_D = 3;
static constexpr int KEM_ETA = 2;

using PolyP = std::array<uint64_t, RING_N>;
using PolyZ = std::array<int64_t, RING_N>;
using PolyK = std::array<uint16_t, RING_N>;

// ---------------------------------------------------------------------------
// 64-bit Modular Arithmetic via __uint128_t (zero overflow)
// ---------------------------------------------------------------------------

static inline uint64_t add_mod(uint64_t a, uint64_t b, uint64_t mod) {
    uint64_t s = a + b;
    return (s >= mod) ? (s - mod) : s;
}

static inline uint64_t sub_mod(uint64_t a, uint64_t b, uint64_t mod) {
    return (a >= b) ? (a - b) : (a + mod - b);
}

static inline uint64_t mul_mod(uint64_t a, uint64_t b, uint64_t mod) {
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) % mod);
}

static inline uint64_t pow_mod(uint64_t base, uint64_t exp, uint64_t mod) {
    uint64_t res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1ULL) res = mul_mod(res, base, mod);
        base = mul_mod(base, base, mod);
        exp >>= 1;
    }
    return res;
}

static inline uint64_t inv_mod(uint64_t a, uint64_t mod) {
    return pow_mod(a, mod - 2, mod);
}

static inline uint64_t signed_mod(int64_t v, uint64_t mod) {
    int64_t r = v % static_cast<int64_t>(mod);
    return static_cast<uint64_t>(r < 0 ? r + static_cast<int64_t>(mod) : r);
}

static inline size_t bit_reverse(size_t x, int bits) {
    size_t r = 0;
    for (int i = 0; i < bits; ++i) {
        r = (r << 1) | (x & 1U);
        x >>= 1;
    }
    return r;
}

static inline int bit_length_u128(unsigned __int128 x) {
    if (x == 0) return 0;
    uint64_t hi = static_cast<uint64_t>(x >> 64);
    if (hi != 0) return 128 - __builtin_clzll(hi);
    uint64_t lo = static_cast<uint64_t>(x);
    return 64 - __builtin_clzll(lo);
}

static inline uint64_t isqrt_floor_u128(unsigned __int128 n) {
    if (n == 0) return 0;
    int shift = (bit_length_u128(n) + 1) / 2;
    unsigned __int128 r = static_cast<unsigned __int128>(1) << shift;
    while (true) {
        unsigned __int128 nr = (r + n / r) >> 1;
        if (nr >= r) return static_cast<uint64_t>(r);
        r = nr;
    }
}

static inline uint64_t isqrt_ceil_u128(unsigned __int128 x) {
    if (x <= 1) return static_cast<uint64_t>(x);
    return isqrt_floor_u128(x - 1) + 1;
}

// ---------------------------------------------------------------------------
// Parameters
// ---------------------------------------------------------------------------

struct Params {
    size_t n = 8;
    size_t t = 5;
    size_t u = 768;
    size_t k = 3;
    uint64_t p = DEFAULT_P;
    uint64_t psi_32 = DEFAULT_PSI_32;
    std::vector<uint64_t> crt_moduli = {131101ULL, 131111ULL, 131113ULL};
    uint32_t ell = 16;
    double delta = 1.0;
    bool use_crt = true;
    size_t seed_bytes = 32;
    size_t kappa = 5;
    size_t d_hide = 11;
    int eta_com = 2;
    size_t tau_chal = 36;
    size_t dual_checks = 3;
    uint64_t alpha_rej = 11;

    uint64_t Q_ell() const { return (ell == 0) ? 1ULL : (1ULL << ell); }
    int64_t max_quant_int() const {
        return static_cast<int64_t>(std::floor(delta * static_cast<double>(Q_ell()) + 0.5));
    }
    uint64_t M_crt() const {
        uint64_t prod = 1;
        for (auto m : crt_moduli) {
            if (m < 2 || prod > p / m)
                throw std::invalid_argument("Require CRT moduli >= 2 and product <= p");
            if (std::gcd(prod, m) != 1)
                throw std::invalid_argument("CRT moduli must be pairwise coprime");
            prod *= m;
        }
        return prod;
    }
    uint64_t checked_packing_modulus() const {
        if (ell >= 64 || !std::isfinite(delta) || delta < 0)
            throw std::invalid_argument("Invalid quantization parameters");
        if (crt_moduli.empty() || (use_crt ? k != crt_moduli.size() : k != 1))
            throw std::invalid_argument("Invalid packing factor or modulus count");
        // The no-CRT benchmark keeps the full default list but uses only m_0.
        const uint64_t modulus = use_crt ? M_crt() : crt_moduli.front();
        if (modulus > p || modulus > INT64_MAX)
            throw std::invalid_argument("Packing modulus exceeds p or signed arithmetic range");
        const long double min_required = 2.0L * delta * Q_ell() + 1.0L;
        for (size_t j = 0; j < k; ++j)
            if (crt_moduli[j] <= min_required)
                throw std::invalid_argument("Require each packing modulus > 2*Delta*Q_ell + 1");
        return modulus;
    }
    size_t L() const { return (u + k - 1) / k; }
    size_t B_blk() const { return (L() + RING_N - 1) / RING_N; }
    size_t m_com() const { return kappa + B_blk() + d_hide; }
    size_t b_p() const {
        size_t bits = 0;
        uint64_t v = p;
        while (v > 0) { ++bits; v >>= 1; }
        return bits;
    }
    uint64_t B_r_sq_int() const {
        return static_cast<uint64_t>(
            (static_cast<unsigned __int128>(729) * m_com() * RING_N *
             static_cast<unsigned __int128>(eta_com)) /
            800);
    }
    uint64_t sigma_y_int() const {
        unsigned __int128 num = static_cast<unsigned __int128>(729) * alpha_rej * alpha_rej * n *
                                tau_chal * tau_chal * m_com() * RING_N *
                                static_cast<unsigned __int128>(eta_com);
        return isqrt_ceil_u128((num + 799) / 800);
    }
    unsigned __int128 B_z_sq_int() const {
        unsigned __int128 s = static_cast<unsigned __int128>(sigma_y_int());
        return (static_cast<unsigned __int128>(25) * s * s * m_com() * RING_N) / 16;
    }
    size_t z_bits() const {
        unsigned __int128 v = static_cast<unsigned __int128>(12) * sigma_y_int() - 1;
        size_t bits = 0;
        while (v > 0) { ++bits; v >>= 1; }
        return std::max<size_t>(16, bits + 1);
    }
    int64_t B_z_inf_int() const {
        return (1LL << (z_bits() - 1)) - 1;
    }
};

// ---------------------------------------------------------------------------
// Precomputed NTT Tables (R_p partial k_f=16 NTT & R_{3329} ML-KEM NTT)
// ---------------------------------------------------------------------------

struct PartialNTTTables {
    uint64_t p;
    std::array<uint64_t, 16> zetas;
    std::array<uint64_t, 16> zetas_inv;
    std::array<uint64_t, 16> base_roots;
    uint64_t inv16;

    void init(uint64_t p_in, uint64_t psi_32) {
        p = p_in;
        for (size_t k = 0; k < 16; ++k) {
            zetas[k] = pow_mod(psi_32, bit_reverse(k, 4), p);
            zetas_inv[k] = inv_mod(zetas[k], p);
            base_roots[k] = pow_mod(psi_32, 2 * bit_reverse(k, 4) + 1, p);
        }
        inv16 = inv_mod(16, p);
    }

    void ntt(PolyP& a) const {
        size_t k = 1;
        for (size_t len = 128; len >= 16; len >>= 1) {
            for (size_t start = 0; start < RING_N; start += 2 * len) {
                uint64_t zeta = zetas[k++];
                for (size_t j = start; j < start + len; ++j) {
                    uint64_t t = mul_mod(zeta, a[j + len], p);
                    a[j + len] = sub_mod(a[j], t, p);
                    a[j] = add_mod(a[j], t, p);
                }
            }
        }
    }

    void intt(PolyP& a) const {
        size_t k = 15;
        for (size_t len = 16; len <= 128; len <<= 1) {
            for (int start = static_cast<int>(RING_N - 2 * len); start >= 0;
                 start -= static_cast<int>(2 * len)) {
                uint64_t zeta_inv = zetas_inv[k--];
                size_t s = static_cast<size_t>(start);
                for (size_t j = s; j < s + len; ++j) {
                    uint64_t u = a[j];
                    uint64_t v = a[j + len];
                    a[j] = add_mod(u, v, p);
                    a[j + len] = mul_mod(sub_mod(u, v, p), zeta_inv, p);
                }
            }
        }
        for (size_t i = 0; i < RING_N; ++i) a[i] = mul_mod(a[i], inv16, p);
    }

    void basemul_acc(const PolyP& a, const PolyP& b, PolyP& acc) const {
        for (size_t s = 0; s < 16; ++s) {
            size_t off = s * 16;
            uint64_t root = base_roots[s];
            unsigned __int128 tmp[31];
            std::memset(tmp, 0, sizeof(tmp));
            for (size_t i = 0; i < 16; ++i) {
                uint64_t coeff_a = a[off + i];
                for (size_t j = 0; j < 16; ++j) {
                    tmp[i + j] += static_cast<unsigned __int128>(coeff_a) * b[off + j];
                }
            }
            for (size_t i = 0; i < 15; ++i) {
                uint64_t lo = static_cast<uint64_t>(tmp[i] % p);
                uint64_t hi = static_cast<uint64_t>(tmp[i + 16] % p);
                uint64_t prod = add_mod(lo, mul_mod(hi, root, p), p);
                acc[off + i] = add_mod(acc[off + i], prod, p);
            }
            uint64_t c15 = static_cast<uint64_t>(tmp[15] % p);
            acc[off + 15] = add_mod(acc[off + 15], c15, p);
        }
    }

    PolyP basemul(const PolyP& a, const PolyP& b) const {
        PolyP out{};
        basemul_acc(a, b, out);
        return out;
    }
};

struct KemNTTTables {
    std::array<uint16_t, 128> zetas;
    std::array<uint16_t, 128> zetas_inv;
    std::array<uint16_t, 128> base_roots;
    uint16_t inv128;

    KemNTTTables() {
        for (size_t k = 0; k < 128; ++k) {
            zetas[k] = static_cast<uint16_t>(pow_mod(KEM_ZETA, bit_reverse(k, 7), KEM_Q));
            zetas_inv[k] = static_cast<uint16_t>(inv_mod(zetas[k], KEM_Q));
            base_roots[k] = static_cast<uint16_t>(pow_mod(KEM_ZETA, 2 * bit_reverse(k, 7) + 1, KEM_Q));
        }
        inv128 = static_cast<uint16_t>(inv_mod(128, KEM_Q));
    }

    void ntt(PolyK& a) const {
        size_t k = 1;
        for (size_t len = 128; len >= 2; len >>= 1) {
            for (size_t start = 0; start < RING_N; start += 2 * len) {
                uint32_t zeta = zetas[k++];
                for (size_t j = start; j < start + len; ++j) {
                    uint32_t t = (zeta * a[j + len]) % KEM_Q;
                    uint32_t aj = a[j];
                    a[j + len] = static_cast<uint16_t>((aj + KEM_Q - t) % KEM_Q);
                    a[j] = static_cast<uint16_t>((aj + t) % KEM_Q);
                }
            }
        }
    }

    void intt(PolyK& a) const {
        size_t k = 127;
        for (size_t len = 2; len <= 128; len <<= 1) {
            for (int start = static_cast<int>(RING_N - 2 * len); start >= 0;
                 start -= static_cast<int>(2 * len)) {
                uint32_t zi = zetas_inv[k--];
                size_t s = static_cast<size_t>(start);
                for (size_t j = s; j < s + len; ++j) {
                    uint32_t u = a[j];
                    uint32_t v = a[j + len];
                    a[j] = static_cast<uint16_t>((u + v) % KEM_Q);
                    a[j + len] = static_cast<uint16_t>(((u + KEM_Q - v) * zi) % KEM_Q);
                }
            }
        }
        for (size_t i = 0; i < RING_N; ++i)
            a[i] = static_cast<uint16_t>((static_cast<uint32_t>(a[i]) * inv128) % KEM_Q);
    }

    void basemul_acc(const PolyK& a, const PolyK& b, PolyK& acc) const {
        for (size_t s = 0; s < 128; ++s) {
            size_t i = 2 * s;
            uint32_t a0 = a[i], a1 = a[i + 1];
            uint32_t b0 = b[i], b1 = b[i + 1];
            uint32_t p0 = (a0 * b0 + ((a1 * b1) % KEM_Q) * base_roots[s]) % KEM_Q;
            uint32_t p1 = (a0 * b1 + a1 * b0) % KEM_Q;
            acc[i] = static_cast<uint16_t>((acc[i] + p0) % KEM_Q);
            acc[i + 1] = static_cast<uint16_t>((acc[i + 1] + p1) % KEM_Q);
        }
    }
};

// ---------------------------------------------------------------------------
// Domain Separation & Deterministic Samplers (bit-for-bit identical to Python)
// ---------------------------------------------------------------------------

static inline void append_u32_be(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>((v >> 24) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 16) & 0xFF));
    buf.push_back(static_cast<uint8_t>((v >> 8) & 0xFF));
    buf.push_back(static_cast<uint8_t>(v & 0xFF));
}

static inline void append_u64_be(std::vector<uint8_t>& buf, uint64_t v) {
    for (int s = 56; s >= 0; s -= 8) buf.push_back(static_cast<uint8_t>((v >> s) & 0xFF));
}

static inline std::vector<uint8_t> domain_sep(
    const std::vector<uint8_t>& sid,
    const std::vector<uint8_t>& pp_hash,
    const std::string& tag,
    std::initializer_list<uint64_t> args) {
    std::vector<uint8_t> out;
    out.reserve(12 + sid.size() + pp_hash.size() + tag.size() + args.size() * 8);
    append_u32_be(out, static_cast<uint32_t>(sid.size()));
    out.insert(out.end(), sid.begin(), sid.end());
    append_u32_be(out, static_cast<uint32_t>(pp_hash.size()));
    out.insert(out.end(), pp_hash.begin(), pp_hash.end());
    append_u32_be(out, static_cast<uint32_t>(tag.size()));
    out.insert(out.end(), tag.begin(), tag.end());
    for (uint64_t v : args) append_u64_be(out, v);
    return out;
}

static inline std::vector<int64_t> sample_cbd_eta(const std::vector<uint8_t>& seed, size_t length, int eta = 2) {
    size_t total_bits = length * static_cast<size_t>(2 * eta);
    auto raw = Shake256::hash(seed, (total_bits + 7) / 8);
    std::vector<int64_t> out(length);
    size_t bit_pos = 0;
    for (size_t i = 0; i < length; ++i) {
        int a = 0, b = 0;
        for (int k = 0; k < eta; ++k) {
            a += (raw[bit_pos >> 3] >> (bit_pos & 7)) & 1;
            ++bit_pos;
        }
        for (int k = 0; k < eta; ++k) {
            b += (raw[bit_pos >> 3] >> (bit_pos & 7)) & 1;
            ++bit_pos;
        }
        out[i] = static_cast<int64_t>(a - b);
    }
    return out;
}

static inline std::vector<uint64_t> sample_uniform_mod_stream(
    const std::vector<uint8_t>& seed, size_t count, uint64_t mod) {
    size_t b_mod = 0;
    for (uint64_t tmp = mod; tmp > 0; tmp >>= 1) ++b_mod;
    size_t byte_len = (b_mod + 7) / 8;
    uint64_t mask = (b_mod == 64) ? ~0ULL : ((1ULL << b_mod) - 1ULL);
    std::vector<uint64_t> out;
    out.reserve(count);
    uint64_t block_idx = 0;
    size_t chunk_items = std::max<size_t>(64, count + 32);
    while (out.size() < count) {
        Shake256 xof;
        xof.update(seed);
        xof.update_u64_be(block_idx++);
        auto raw = xof.digest(chunk_items * byte_len);
        for (size_t off = 0; off < raw.size() && out.size() < count; off += byte_len) {
            uint64_t val = 0;
            for (size_t b = 0; b < byte_len; ++b)
                val |= static_cast<uint64_t>(raw[off + b]) << (8 * b);
            val &= mask;
            if (val < mod) out.push_back(val);
        }
    }
    return out;
}

static inline PolyZ sample_ternary_challenge(const std::vector<uint8_t>& seed, size_t tau = 36) {
    auto raw = Shake256::hash(seed, 8 + 512);
    uint64_t signs = 0;
    for (int b = 0; b < 8; ++b) signs |= static_cast<uint64_t>(raw[b]) << (8 * b);
    size_t pos = 8;
    PolyZ c{};
    for (size_t i = RING_N - tau; i < RING_N; ++i) {
        size_t j = 0;
        while (true) {
            if (pos >= raw.size()) {
                Shake256 xof;
                xof.update(seed);
                xof.update_u64_be(pos);
                raw = xof.digest(512);
                pos = 0;
            }
            j = raw[pos++];
            if (j <= i) break;
        }
        c[i] = c[j];
        c[j] = ((signs & 1ULL) == 0) ? 1 : -1;
        signs >>= 1;
    }
    return c;
}

struct ShakeBitStream {
    std::vector<uint8_t> seed;
    size_t chunk_bytes;
    uint64_t blk = 0;
    std::vector<uint8_t> buf;
    size_t pos = 0;
    uint64_t bit_buf = 0;
    int bit_cnt = 0;

    ShakeBitStream(std::vector<uint8_t> s, size_t chunk = 4096)
        : seed(std::move(s)), chunk_bytes(chunk) {}

    inline uint8_t next_byte() {
        if (pos >= buf.size()) {
            Shake256 xof;
            xof.update(seed);
            xof.update_u64_be(blk++);
            buf = xof.digest(chunk_bytes);
            pos = 0;
        }
        return buf[pos++];
    }

    inline unsigned __int128 next_bits(int nbits) {
        if (nbits <= 0) return 0;
        if (nbits <= 56) {
            while (bit_cnt < nbits) {
                bit_buf |= static_cast<uint64_t>(next_byte()) << bit_cnt;
                bit_cnt += 8;
            }
            uint64_t val = bit_buf & ((1ULL << nbits) - 1ULL);
            bit_buf >>= nbits;
            bit_cnt -= nbits;
            return static_cast<unsigned __int128>(val);
        }
        unsigned __int128 lo = next_bits(32);
        unsigned __int128 hi = next_bits(nbits - 32);
        return lo | (hi << 32);
    }

    inline int next_bit() {
        if (bit_cnt == 0) {
            bit_buf = next_byte();
            bit_cnt = 8;
        }
        int b = static_cast<int>(bit_buf & 1ULL);
        bit_buf >>= 1;
        --bit_cnt;
        return b;
    }

    static inline int bit_length_u128(unsigned __int128 x) {
        if (x == 0) return 0;
        uint64_t hi = static_cast<uint64_t>(x >> 64);
        if (hi != 0) return 128 - __builtin_clzll(hi);
        uint64_t lo = static_cast<uint64_t>(x);
        return 64 - __builtin_clzll(lo);
    }

    inline unsigned __int128 uniform_below(unsigned __int128 bound) {
        if (bound <= 1) return 0;
        int nbits = bit_length_u128(bound - 1);
        while (true) {
            unsigned __int128 val = next_bits(nbits);
            if (val < bound) return val;
        }
    }
};

static inline bool bernoulli_exp_unit(
    ShakeBitStream& stream, unsigned __int128 num, unsigned __int128 den) {
    if (num == 0) return true;
    unsigned __int128 k = 1;
    while (true) {
        if (stream.uniform_below(k * den) >= num) break;
        ++k;
    }
    return (k & 1U) == 1U;
}

static inline bool bernoulli_exp_exact(
    ShakeBitStream& stream, unsigned __int128 num, unsigned __int128 den) {
    unsigned __int128 q = num / den;
    unsigned __int128 r = num % den;
    for (unsigned __int128 i = 0; i < q; ++i) {
        if (!bernoulli_exp_unit(stream, 1, 1)) return false;
    }
    return bernoulli_exp_unit(stream, r, den);
}

static inline std::vector<int64_t> sample_discrete_gaussian_vec(
    const std::vector<uint8_t>& seed, size_t count, uint64_t sigma) {
    ShakeBitStream stream(seed, 4096);
    unsigned __int128 s = static_cast<unsigned __int128>(sigma);
    unsigned __int128 two_s2 = 2 * s * s;
    std::vector<int64_t> out;
    out.reserve(count);
    while (out.size() < count) {
        uint64_t k = 0;
        while (true) {
            k = 0;
            while (bernoulli_exp_unit(stream, 1, 2)) ++k;
            bool ok = true;
            uint64_t checks = k * (k > 0 ? (k - 1) : 0);
            for (uint64_t i = 0; i < checks; ++i) {
                if (!bernoulli_exp_unit(stream, 1, 2)) {
                    ok = false;
                    break;
                }
            }
            if (ok) break;
        }
        unsigned __int128 j = stream.uniform_below(s);
        unsigned __int128 num = j * (2 * static_cast<unsigned __int128>(k) * s + j);
        if (!bernoulli_exp_exact(stream, num, two_s2)) continue;
        int sign = stream.next_bit();
        if (sign == 1 && k == 0 && j == 0) continue;
        int64_t mag = static_cast<int64_t>(static_cast<unsigned __int128>(k) * s + j);
        out.push_back(sign == 1 ? -mag : mag);
    }
    return out;
}

static inline PolyZ poly_mul_exact_int(const PolyZ& c_sparse, const PolyZ& r_poly) {
    PolyZ res{};
    for (size_t i = 0; i < RING_N; ++i) {
        int64_t ci = c_sparse[i];
        if (ci == 0) continue;
        if (ci == 1) {
            for (size_t j = 0; j < RING_N - i; ++j) res[i + j] += r_poly[j];
            for (size_t j = RING_N - i; j < RING_N; ++j) res[i + j - RING_N] -= r_poly[j];
        } else if (ci == -1) {
            for (size_t j = 0; j < RING_N - i; ++j) res[i + j] -= r_poly[j];
            for (size_t j = RING_N - i; j < RING_N; ++j) res[i + j - RING_N] += r_poly[j];
        } else {
            for (size_t j = 0; j < RING_N - i; ++j) res[i + j] += ci * r_poly[j];
            for (size_t j = RING_N - i; j < RING_N; ++j) res[i + j - RING_N] -= ci * r_poly[j];
        }
    }
    return res;
}

// ---------------------------------------------------------------------------
// Data Structures
// ---------------------------------------------------------------------------

struct PublicParameters {
    Params params;
    std::vector<uint8_t> sid;
    std::vector<uint8_t> pp_hash;
    PartialNTTTables p_ntt;
    KemNTTTables k_ntt;
    std::array<std::array<PolyK, KEM_D>, KEM_D> A_kem_ntt;
    std::vector<std::vector<PolyP>> A1_rem_ntt; // kappa x (B_blk + d_hide)
    std::vector<std::vector<PolyP>> A2_rem_ntt; // B_blk x d_hide
    std::vector<std::vector<uint64_t>> H_rs;    // (n - t) x n
};

struct ParticipantKeyPair {
    size_t participant_id;
    std::array<PolyK, KEM_D> pk_ntt;
    std::array<PolyK, KEM_D> sk_ntt;
};

struct BDLOPCommitment {
    std::vector<PolyP> t1; // kappa
    std::vector<PolyP> t2; // B_blk
};

struct DualCodeProof {
    PolyZ c;
    std::vector<std::vector<PolyZ>> z_list; // n x m_com
    size_t attempts = 0;
};

struct StageDescriptor {
    uint64_t stage_id;
    std::vector<BDLOPCommitment> commitments;      // n
    bool has_proof = false;
    DualCodeProof proof;
    std::vector<std::array<PolyK, KEM_D>> kem_u;   // n x KEM_D
    std::vector<PolyK> kem_v;                      // n
    std::vector<std::vector<uint8_t>> dem_cts;     // n
};

struct PseudoShare {
    size_t participant_id;
    uint64_t stage_id;
    std::vector<PolyP> sigma_polys; // B_blk
    std::vector<PolyZ> r_polys;     // m_com
};

// ---------------------------------------------------------------------------
// Two-Tier Codec (IntCRT + exact rep_p + R_p blocks)
// ---------------------------------------------------------------------------

static inline int64_t round_half_away(double v) {
    return (v >= 0.0) ? static_cast<int64_t>(std::floor(v + 0.5))
                      : -static_cast<int64_t>(std::floor(-v + 0.5));
}

static inline int64_t center_mod(uint64_t r, uint64_t m) {
    r %= m;
    return (2 * r >= m) ? (static_cast<int64_t>(r) - static_cast<int64_t>(m))
                        : static_cast<int64_t>(r);
}

// CRT permits composite moduli. Extended Euclid needs only gcd(a, m) = 1.
static inline uint64_t crt_inverse(uint64_t a, uint64_t m) {
    if (m < 2) throw std::invalid_argument("Invalid CRT modulus");
    uint64_t r = m, next_r = a % m;
    __int128 t = 0, next_t = 1;
    while (next_r != 0) {
        const uint64_t q = r / next_r;
        const uint64_t rem = r % next_r;
        const __int128 coeff = t - q * next_t;
        r = next_r;
        next_r = rem;
        t = next_t;
        next_t = coeff;
    }
    if (r != 1) throw std::invalid_argument("Noninvertible CRT factor");
    return static_cast<uint64_t>(t < 0 ? t + m : t);
}

static inline std::vector<PolyP> encode_two_tier(const std::vector<double>& secret, const Params& params) {
    const uint64_t M = params.checked_packing_modulus();
    if (secret.size() != params.u) throw std::invalid_argument("Unexpected secret length");
    uint64_t Q = params.Q_ell();
    size_t L = params.L();
    size_t k = params.k;
    std::vector<int64_t> padded(k * L, 0);
    for (size_t i = 0; i < params.u; ++i) padded[i] = round_half_away(secret[i] * static_cast<double>(Q));

    std::vector<uint64_t> packed(L, 0);
    if (params.use_crt) {
        std::vector<uint64_t> Mj(k), Nj(k);
        for (size_t j = 0; j < k; ++j) {
            Mj[j] = M / params.crt_moduli[j];
            Nj[j] = crt_inverse(Mj[j], params.crt_moduli[j]);
        }
        for (size_t g = 0; g < L; ++g) {
            unsigned __int128 acc = 0;
            for (size_t j = 0; j < k; ++j) {
                uint64_t mj = params.crt_moduli[j];
                uint64_t r = signed_mod(padded[g * k + j], mj);
                acc += static_cast<unsigned __int128>(r) * Mj[j] * Nj[j];
            }
            packed[g] = static_cast<uint64_t>(acc % M);
        }
    } else {
        uint64_t m0 = params.crt_moduli[0];
        for (size_t g = 0; g < L; ++g) packed[g] = signed_mod(padded[g], m0);
    }

    size_t B = params.B_blk();
    std::vector<PolyP> polys(B);
    for (size_t beta = 0; beta < B; ++beta) {
        polys[beta].fill(0);
        size_t start = beta * RING_N;
        size_t end = std::min(L, start + RING_N);
        for (size_t idx = start; idx < end; ++idx) polys[beta][idx - start] = packed[idx] % params.p;
    }
    return polys;
}

static inline std::vector<double> decode_two_tier(
    const std::vector<PolyP>& polys, const Params& params, bool check_range = true) {
    const uint64_t M = params.checked_packing_modulus();
    if (polys.size() != params.B_blk())
        throw std::runtime_error("Unexpected polynomial block count");
    size_t L = params.L();
    std::vector<uint64_t> packed;
    packed.reserve(L);
    for (size_t beta = 0; beta < params.B_blk(); ++beta) {
        for (size_t i = 0; i < RING_N; ++i) {
            uint64_t c_mod = polys[beta][i] % params.p;
            if (packed.size() < L) {
                packed.push_back(c_mod);
            } else if (check_range && c_mod != 0) {
                throw std::runtime_error("Malicious dealer abort: non-zero unused tail coefficient");
            }
        }
    }
    std::vector<double> out(params.u, 0.0);
    double invQ = 1.0 / static_cast<double>(params.Q_ell());
    int64_t max_q = params.max_quant_int();
    size_t pos = 0;
    if (params.use_crt) {
        for (size_t g = 0; g < L; ++g) {
            uint64_t ag = packed[g];
            if (check_range && ag >= M)
                throw std::runtime_error("Malicious dealer abort: packed integer outside [0, M_crt)");
            for (size_t j = 0; j < params.k; ++j) {
                int64_t x = center_mod(ag % params.crt_moduli[j], params.crt_moduli[j]);
                if (pos < params.u) {
                    if (check_range && std::llabs(x) > max_q)
                        throw std::runtime_error("Malicious dealer abort: coordinate outside admissible grid");
                    out[pos++] = static_cast<double>(x) * invQ;
                } else if (check_range && x != 0) {
                    throw std::runtime_error("Malicious dealer abort: non-zero CRT padding slot");
                }
            }
        }
    } else {
        uint64_t m0 = params.crt_moduli[0];
        for (size_t g = 0; g < L; ++g) {
            uint64_t ag = packed[g];
            if (check_range && ag >= m0)
                throw std::runtime_error("Malicious dealer abort: unpacked integer outside [0, m_0)");
            int64_t x = center_mod(ag % m0, m0);
            if (pos < params.u) {
                if (check_range && std::llabs(x) > max_q)
                    throw std::runtime_error("Malicious dealer abort: coordinate outside admissible grid");
                out[pos++] = static_cast<double>(x) * invQ;
            } else if (check_range && x != 0) {
                throw std::runtime_error("Malicious dealer abort: non-zero padding slot");
            }
        }
    }
    return out;
}

// ---------------------------------------------------------------------------
// Bit-Packing, BDLOP, MLWE-KEM, RS Dual Code & Lagrange Weights
// ---------------------------------------------------------------------------

static inline std::vector<uint8_t> pack_bits(const std::vector<uint64_t>& vals, size_t bits_per_val) {
    size_t total_bits = vals.size() * bits_per_val;
    std::vector<uint8_t> out((total_bits + 7) / 8, 0);
    size_t bit_pos = 0;
    uint64_t mask = (bits_per_val == 64) ? ~0ULL : ((1ULL << bits_per_val) - 1ULL);
    for (uint64_t v : vals) {
        uint64_t val = v & mask;
        size_t rem = bits_per_val;
        while (rem > 0) {
            size_t bi = bit_pos >> 3;
            size_t bo = bit_pos & 7;
            size_t take = std::min(rem, 8 - bo);
            out[bi] |= static_cast<uint8_t>((val & ((1ULL << take) - 1ULL)) << bo);
            val >>= take;
            bit_pos += take;
            rem -= take;
        }
    }
    return out;
}

static inline std::vector<uint64_t> unpack_bits(const uint8_t* data, size_t count, size_t bits_per_val) {
    std::vector<uint64_t> out(count, 0);
    size_t bit_pos = 0;
    for (size_t i = 0; i < count; ++i) {
        uint64_t val = 0;
        size_t filled = 0;
        size_t rem = bits_per_val;
        while (rem > 0) {
            size_t bi = bit_pos >> 3;
            size_t bo = bit_pos & 7;
            size_t take = std::min(rem, 8 - bo);
            uint64_t chunk = (data[bi] >> bo) & ((1U << take) - 1U);
            val |= chunk << filled;
            filled += take;
            bit_pos += take;
            rem -= take;
        }
        out[i] = val;
    }
    return out;
}

static inline std::vector<uint8_t> pack_opening_plaintext(
    const std::vector<PolyP>& sigmas, const std::vector<PolyZ>& rs, const Params& params) {
    std::vector<uint64_t> sf;
    sf.reserve(params.B_blk() * RING_N);
    for (const auto& poly : sigmas)
        for (uint64_t v : poly) sf.push_back(v % params.p);
    std::vector<uint64_t> rf;
    rf.reserve(params.m_com() * RING_N);
    for (const auto& poly : rs)
        for (int64_t v : poly) rf.push_back(static_cast<uint64_t>(v + params.eta_com));
    auto b1 = pack_bits(sf, params.b_p());
    auto b2 = pack_bits(rf, 3);
    b1.insert(b1.end(), b2.begin(), b2.end());
    return b1;
}

static inline void unpack_opening_plaintext(
    const std::vector<uint8_t>& data, const Params& params,
    std::vector<PolyP>& sigmas, std::vector<PolyZ>& rs) {
    size_t n_s = params.B_blk() * RING_N;
    size_t n_r = params.m_com() * RING_N;
    size_t s_bytes = (n_s * params.b_p() + 7) / 8;
    auto sf = unpack_bits(data.data(), n_s, params.b_p());
    auto rf = unpack_bits(data.data() + s_bytes, n_r, 3);
    sigmas.resize(params.B_blk());
    for (size_t b = 0; b < params.B_blk(); ++b)
        for (size_t i = 0; i < RING_N; ++i) sigmas[b][i] = sf[b * RING_N + i];
    rs.resize(params.m_com());
    for (size_t m = 0; m < params.m_com(); ++m)
        for (size_t i = 0; i < RING_N; ++i)
            rs[m][i] = static_cast<int64_t>(rf[m * RING_N + i]) - params.eta_com;
}

static inline std::vector<uint64_t> lagrange_weights_at_zero(const std::vector<size_t>& pids, uint64_t p) {
    size_t t = pids.size();
    if (t == 0) throw std::runtime_error("Empty interpolation set");
    for (size_t id : pids)
        if (id == 0 || id >= p) throw std::runtime_error("Invalid interpolation point");
    std::vector<uint64_t> w(t);
    for (size_t i = 0; i < t; ++i) {
        uint64_t xi = pids[i];
        uint64_t num = 1, den = 1;
        for (size_t j = 0; j < t; ++j) {
            if (i == j) continue;
            uint64_t xj = pids[j];
            if (xi == xj) throw std::runtime_error("Duplicate participant_id in pseudo-shares");
            num = mul_mod(num, sub_mod(0, xj, p), p);
            den = mul_mod(den, sub_mod(xi, xj, p), p);
        }
        w[i] = mul_mod(num, inv_mod(den, p), p);
    }
    return w;
}

static inline std::vector<PolyP> bdlop_eval_A1(const PublicParameters& pp, const std::vector<PolyP>& r_mod) {
    const auto& pr = pp.params;
    size_t rem = pr.m_com() - pr.kappa;
    std::vector<PolyP> r_rem_ntt(rem);
    for (size_t c = 0; c < rem; ++c) {
        r_rem_ntt[c] = r_mod[pr.kappa + c];
        pp.p_ntt.ntt(r_rem_ntt[c]);
    }
    std::vector<PolyP> t1(pr.kappa);
    for (size_t row = 0; row < pr.kappa; ++row) {
        PolyP acc{};
        for (size_t c = 0; c < rem; ++c)
            pp.p_ntt.basemul_acc(pp.A1_rem_ntt[row][c], r_rem_ntt[c], acc);
        pp.p_ntt.intt(acc);
        for (size_t i = 0; i < RING_N; ++i) t1[row][i] = add_mod(r_mod[row][i], acc[i], pr.p);
    }
    return t1;
}

static inline std::vector<PolyP> bdlop_eval_A2(const PublicParameters& pp, const std::vector<PolyP>& r_mod) {
    const auto& pr = pp.params;
    size_t B = pr.B_blk();
    std::vector<PolyP> r_tail_ntt(pr.d_hide);
    for (size_t c = 0; c < pr.d_hide; ++c) {
        r_tail_ntt[c] = r_mod[pr.kappa + B + c];
        pp.p_ntt.ntt(r_tail_ntt[c]);
    }
    std::vector<PolyP> out(B);
    for (size_t row = 0; row < B; ++row) {
        PolyP acc{};
        for (size_t c = 0; c < pr.d_hide; ++c)
            pp.p_ntt.basemul_acc(pp.A2_rem_ntt[row][c], r_tail_ntt[c], acc);
        pp.p_ntt.intt(acc);
        for (size_t i = 0; i < RING_N; ++i)
            out[row][i] = add_mod(r_mod[pr.kappa + row][i], acc[i], pr.p);
    }
    return out;
}

// Fast fused A1 & A2 evaluation (only computes NTT of r_rem ONCE!)
static inline void bdlop_eval_A1_A2(
    const PublicParameters& pp, const std::vector<PolyP>& r_mod,
    std::vector<PolyP>& out_A1, std::vector<PolyP>& out_A2) {
    const auto& pr = pp.params;
    size_t B = pr.B_blk();
    size_t rem = B + pr.d_hide;
    std::vector<PolyP> r_rem_ntt(rem);
    for (size_t c = 0; c < rem; ++c) {
        r_rem_ntt[c] = r_mod[pr.kappa + c];
        pp.p_ntt.ntt(r_rem_ntt[c]);
    }
    out_A1.resize(pr.kappa);
    for (size_t row = 0; row < pr.kappa; ++row) {
        PolyP acc{};
        for (size_t c = 0; c < rem; ++c)
            pp.p_ntt.basemul_acc(pp.A1_rem_ntt[row][c], r_rem_ntt[c], acc);
        pp.p_ntt.intt(acc);
        for (size_t i = 0; i < RING_N; ++i) out_A1[row][i] = add_mod(r_mod[row][i], acc[i], pr.p);
    }
    out_A2.resize(B);
    for (size_t row = 0; row < B; ++row) {
        PolyP acc{};
        for (size_t c = 0; c < pr.d_hide; ++c)
            pp.p_ntt.basemul_acc(pp.A2_rem_ntt[row][c], r_rem_ntt[B + c], acc);
        pp.p_ntt.intt(acc);
        for (size_t i = 0; i < RING_N; ++i)
            out_A2[row][i] = add_mod(r_mod[pr.kappa + row][i], acc[i], pr.p);
    }
}

static inline std::vector<uint8_t> hash_commitments(const std::vector<BDLOPCommitment>& coms) {
    Shake256 xof;
    for (const auto& c : coms) {
        for (const auto& poly : c.t1)
            for (uint64_t v : poly) xof.update_u64_le(v);
        for (const auto& poly : c.t2)
            for (uint64_t v : poly) xof.update_u64_le(v);
    }
    return xof.digest(32);
}

static inline std::vector<std::vector<std::vector<uint64_t>>> derive_dual_check_scalars(
    const PublicParameters& pp, uint64_t stage_id, const std::vector<uint8_t>& com_hash) {
    const auto& pr = pp.params;
    size_t n = pr.n, n_mt = n - pr.t, B = pr.B_blk(), s_chk = pr.dual_checks;
    auto seed = domain_sep(pp.sid, pp.pp_hash, "dual_rho", {stage_id});
    seed.insert(seed.end(), com_hash.begin(), com_hash.end());
    auto rho_flat = sample_uniform_mod_stream(seed, s_chk * B * n_mt, pr.p);

    std::vector<std::vector<std::vector<uint64_t>>> h(
        s_chk, std::vector<std::vector<uint64_t>>(B, std::vector<uint64_t>(n, 0)));
    size_t idx = 0;
    for (size_t q = 0; q < s_chk; ++q) {
        for (size_t b = 0; b < B; ++b) {
            for (size_t r = 0; r < n_mt; ++r) {
                uint64_t rv = rho_flat[idx++];
                for (size_t j = 0; j < n; ++j)
                    h[q][b][j] = add_mod(h[q][b][j], mul_mod(rv, pp.H_rs[r][j], pr.p), pr.p);
            }
        }
    }
    return h;
}

static inline std::vector<uint8_t> hash_dual_scalars(
    const std::vector<std::vector<std::vector<uint64_t>>>& h_sc) {
    Shake256 xof;
    for (const auto& q_mat : h_sc)
        for (const auto& row : q_mat)
            for (uint64_t v : row) xof.update_u64_le(v);
    return xof.digest(32);
}

static inline PolyZ derive_challenge(
    const PublicParameters& pp, uint64_t stage_id, const std::vector<uint8_t>& com_hash,
    const std::vector<uint8_t>& rho_hash,
    const std::vector<std::vector<PolyP>>& w1_list, const std::vector<PolyP>& w_lin_list) {
    Shake256 xof;
    auto dom = domain_sep(pp.sid, pp.pp_hash, "sigma_chal", {stage_id});
    xof.update(dom);
    xof.update(com_hash);
    xof.update(rho_hash);
    for (const auto& w1_j : w1_list)
        for (const auto& poly : w1_j)
            for (uint64_t v : poly) xof.update_u64_le(v);
    for (const auto& w_q : w_lin_list)
        for (uint64_t v : w_q) xof.update_u64_le(v);
    return sample_ternary_challenge(xof.digest(32), pp.params.tau_chal);
}

// ---------------------------------------------------------------------------
// Core Protocol Functions: Setup, KeyGen, StageDeal, VerifyDeal, PseudoShareGen, VerifyPS, Reconstruct
// ---------------------------------------------------------------------------

static inline PublicParameters setup(const Params& params, const std::vector<uint8_t>& sid) {
    params.checked_packing_modulus();
    PublicParameters pp;
    pp.params = params;
    pp.sid = sid;
    pp.p_ntt.init(params.p, params.psi_32);

    // Matches Python _compute_pp_hash. Lengths and integers use unsigned 64-bit BE.
    static_assert(sizeof(double) == sizeof(uint64_t) && std::numeric_limits<double>::is_iec559,
                  "Parameter encoding requires IEEE 754 binary64");
    const double delta = params.delta == 0.0 ? 0.0 : params.delta; // Canonical +0.
    uint64_t delta_bits;
    std::memcpy(&delta_bits, &delta, sizeof(delta_bits));
    static constexpr char tag[] = "DP-LMVSS-PP-v2";
    Shake256 hx;
    hx.update(reinterpret_cast<const uint8_t*>(tag), sizeof(tag) - 1);
    hx.update_u64_be(sid.size());
    hx.update(sid);
    const uint64_t fields[] = {
        params.n, params.t, params.u, params.k, RING_N, params.p, params.psi_32,
        params.ell, delta_bits, static_cast<uint64_t>(params.max_quant_int()),
        params.use_crt, params.seed_bytes, KEM_Q, KEM_D, KEM_ETA, KEM_ZETA,
        params.kappa, params.d_hide, static_cast<uint64_t>(params.eta_com),
        params.tau_chal, params.dual_checks, params.alpha_rej, params.crt_moduli.size()
    };
    for (uint64_t field : fields) hx.update_u64_be(field);
    for (uint64_t m : params.crt_moduli) hx.update_u64_be(m);
    pp.pp_hash = hx.digest(32);

    // Expand A_kem_ntt
    for (size_t r = 0; r < KEM_D; ++r) {
        for (size_t c = 0; c < KEM_D; ++c) {
            auto seed = domain_sep(pp.sid, pp.pp_hash, "A_kem", {r, c});
            auto vals = sample_uniform_mod_stream(seed, RING_N, KEM_Q);
            for (size_t i = 0; i < RING_N; ++i) pp.A_kem_ntt[r][c][i] = static_cast<uint16_t>(vals[i]);
        }
    }

    // Expand BDLOP matrices in partial-NTT domain
    size_t B = params.B_blk();
    pp.A1_rem_ntt.assign(params.kappa, std::vector<PolyP>(B + params.d_hide));
    for (size_t r = 0; r < params.kappa; ++r) {
        for (size_t c = 0; c < B + params.d_hide; ++c) {
            auto seed = domain_sep(pp.sid, pp.pp_hash, "A1_bdlop", {r, c});
            auto vals = sample_uniform_mod_stream(seed, RING_N, params.p);
            for (size_t i = 0; i < RING_N; ++i) pp.A1_rem_ntt[r][c][i] = vals[i];
        }
    }
    pp.A2_rem_ntt.assign(B, std::vector<PolyP>(params.d_hide));
    for (size_t r = 0; r < B; ++r) {
        for (size_t c = 0; c < params.d_hide; ++c) {
            auto seed = domain_sep(pp.sid, pp.pp_hash, "A2_bdlop", {r, c});
            auto vals = sample_uniform_mod_stream(seed, RING_N, params.p);
            for (size_t i = 0; i < RING_N; ++i) pp.A2_rem_ntt[r][c][i] = vals[i];
        }
    }

    // Build RS dual parity-check matrix H_rs
    if (params.t < params.n) {
        std::vector<uint64_t> w(params.n);
        for (size_t j = 1; j <= params.n; ++j) {
            uint64_t denom = 1;
            for (size_t k = 1; k <= params.n; ++k) {
                if (k != j) denom = mul_mod(denom, sub_mod(j, k, params.p), params.p);
            }
            w[j - 1] = inv_mod(denom, params.p);
        }
        pp.H_rs.assign(params.n - params.t, std::vector<uint64_t>(params.n));
        for (size_t r = 0; r < params.n - params.t; ++r)
            for (size_t j = 1; j <= params.n; ++j)
                pp.H_rs[r][j - 1] = mul_mod(w[j - 1], pow_mod(j, r, params.p), params.p);
    }
    return pp;
}

static inline ParticipantKeyPair keygen(
    const PublicParameters& pp, size_t participant_id, const std::vector<uint8_t>& seed) {
    ParticipantKeyPair kp;
    kp.participant_id = participant_id;
    auto sk_seed = domain_sep(pp.sid, pp.pp_hash, "keygen", {participant_id});
    sk_seed.insert(sk_seed.end(), seed.begin(), seed.end());

    std::array<PolyK, KEM_D> e_ntt;
    for (size_t idx = 0; idx < KEM_D; ++idx) {
        auto s_in = sk_seed; s_in.push_back('s'); s_in.push_back(static_cast<uint8_t>(idx));
        auto e_in = sk_seed; e_in.push_back('e'); e_in.push_back(static_cast<uint8_t>(idx));
        auto sv = sample_cbd_eta(s_in, RING_N, KEM_ETA);
        auto ev = sample_cbd_eta(e_in, RING_N, KEM_ETA);
        for (size_t i = 0; i < RING_N; ++i) {
            kp.sk_ntt[idx][i] = static_cast<uint16_t>(signed_mod(sv[i], KEM_Q));
            e_ntt[idx][i] = static_cast<uint16_t>(signed_mod(ev[i], KEM_Q));
        }
        pp.k_ntt.ntt(kp.sk_ntt[idx]);
        pp.k_ntt.ntt(e_ntt[idx]);
    }
    for (size_t r = 0; r < KEM_D; ++r) {
        kp.pk_ntt[r] = e_ntt[r];
        for (size_t c = 0; c < KEM_D; ++c)
            pp.k_ntt.basemul_acc(pp.A_kem_ntt[r][c], kp.sk_ntt[c], kp.pk_ntt[r]);
    }
    return kp;
}

static inline std::vector<uint8_t> dem_xor(
    const PublicParameters& pp, uint64_t stage_id, size_t participant_id,
    const std::vector<uint8_t>& key32, const std::vector<uint8_t>& data) {
    auto ms = domain_sep(pp.sid, pp.pp_hash, "dem", {stage_id, participant_id});
    ms.insert(ms.end(), key32.begin(), key32.end());
    auto pad = Shake256::hash(ms, data.size());
    std::vector<uint8_t> out(data.size());
    for (size_t i = 0; i < data.size(); ++i) out[i] = data[i] ^ pad[i];
    return out;
}

static inline StageDescriptor stage_deal(
    const PublicParameters& pp,
    const std::vector<std::array<PolyK, KEM_D>>& pks_ntt,
    uint64_t stage_id,
    const std::vector<double>& secret_vec,
    const std::vector<uint8_t>& dealer_seed) {
    const auto& pr = pp.params;
    size_t n = pr.n, t = pr.t, B = pr.B_blk(), m_com = pr.m_com();
    uint64_t p = pr.p;

    // 1. Two-tier packing
    auto secret_polys = encode_two_tier(secret_vec, pr);

    // 2. Ring-SIMD (t, n) Shamir sharing at alpha_j = j
    std::vector<std::vector<PolyP>> sigma_all(n, std::vector<PolyP>(B));
    for (size_t beta = 0; beta < B; ++beta) {
        std::vector<PolyP> coeffs(t);
        coeffs[0] = secret_polys[beta];
        if (t > 1) {
            auto cseed = domain_sep(pp.sid, pp.pp_hash, "shamir", {stage_id, beta});
            cseed.insert(cseed.end(), dealer_seed.begin(), dealer_seed.end());
            auto rvals = sample_uniform_mod_stream(cseed, (t - 1) * RING_N, p);
            for (size_t ell = 1; ell < t; ++ell)
                for (size_t i = 0; i < RING_N; ++i)
                    coeffs[ell][i] = rvals[(ell - 1) * RING_N + i];
        }
        for (size_t j = 1; j <= n; ++j) {
            PolyP acc = coeffs[t - 1];
            for (int ell = static_cast<int>(t) - 2; ell >= 0; --ell) {
                const auto& cp = coeffs[static_cast<size_t>(ell)];
                for (size_t i = 0; i < RING_N; ++i)
                    acc[i] = add_mod(mul_mod(acc[i], j, p), cp[i], p);
            }
            sigma_all[j - 1][beta] = acc;
        }
    }

    // 3. Amortized Vector BDLOP Commitments (pure-integer squared l2 norm check)
    uint64_t B_r_sq = pr.B_r_sq_int();
    std::vector<std::vector<PolyZ>> r_all(n, std::vector<PolyZ>(m_com));
    std::vector<BDLOPCommitment> coms(n);
    for (size_t j = 1; j <= n; ++j) {
        auto rbase = domain_sep(pp.sid, pp.pp_hash, "bdlop_r", {stage_id, j});
        rbase.insert(rbase.end(), dealer_seed.begin(), dealer_seed.end());
        uint64_t ctr = 0;
        while (true) {
            auto rseed = rbase;
            append_u64_be(rseed, ctr++);
            auto flat = sample_cbd_eta(rseed, m_com * RING_N, pr.eta_com);
            uint64_t sq = 0;
            for (int64_t v : flat) sq += static_cast<uint64_t>(v * v);
            if (sq <= B_r_sq) {
                for (size_t m = 0; m < m_com; ++m)
                    for (size_t i = 0; i < RING_N; ++i) r_all[j - 1][m][i] = flat[m * RING_N + i];
                break;
            }
        }
        std::vector<PolyP> r_mod(m_com);
        for (size_t m = 0; m < m_com; ++m)
            for (size_t i = 0; i < RING_N; ++i) r_mod[m][i] = signed_mod(r_all[j - 1][m][i], p);

        std::vector<PolyP> a2r;
        bdlop_eval_A1_A2(pp, r_mod, coms[j - 1].t1, a2r);
        coms[j - 1].t2.resize(B);
        for (size_t b = 0; b < B; ++b)
            for (size_t i = 0; i < RING_N; ++i)
                coms[j - 1].t2[b][i] = add_mod(a2r[b][i], sigma_all[j - 1][b][i], p);
    }

    auto com_hash = hash_commitments(coms);

    // 4. Non-Interactive Dual-Code Sigma-Protocol
    StageDescriptor desc;
    desc.stage_id = stage_id;
    desc.commitments = std::move(coms);
    if (t < n) {
        desc.has_proof = true;
        auto h_sc = derive_dual_check_scalars(pp, stage_id, com_hash);
        auto rho_hash = hash_dual_scalars(h_sc);
        uint64_t sigma_y_int = pr.sigma_y_int();
        uint64_t alpha_int = pr.alpha_rej;
        unsigned __int128 B_z_sq = pr.B_z_sq_int();
        int64_t B_z_inf = pr.B_z_inf_int();
        __int128 sig2 = static_cast<__int128>(sigma_y_int) * static_cast<__int128>(sigma_y_int);
        __int128 alpha2 = static_cast<__int128>(alpha_int) * static_cast<__int128>(alpha_int);
        unsigned __int128 B_den = static_cast<unsigned __int128>(2 * alpha2 * sig2);
        __int128 M_base = static_cast<__int128>(24 * alpha_int + 1) * sig2;

        size_t attempt = 0;
        while (true) {
            ++attempt;
            std::vector<std::vector<PolyZ>> y_all(n, std::vector<PolyZ>(m_com));
            std::vector<std::vector<PolyP>> w1_list(n);
            std::vector<PolyP> w_lin_list(pr.dual_checks);
            for (auto& wq : w_lin_list) wq.fill(0);

            for (size_t j = 0; j < n; ++j) {
                auto ys = domain_sep(pp.sid, pp.pp_hash, "sigma_y", {stage_id, attempt, j + 1});
                ys.insert(ys.end(), dealer_seed.begin(), dealer_seed.end());
                auto y_flat = sample_discrete_gaussian_vec(ys, m_com * RING_N, sigma_y_int);
                std::vector<PolyP> y_mod(m_com);
                for (size_t m = 0; m < m_com; ++m) {
                    for (size_t i = 0; i < RING_N; ++i) {
                        int64_t yv = y_flat[m * RING_N + i];
                        y_all[j][m][i] = yv;
                        y_mod[m][i] = signed_mod(yv, p);
                    }
                }
                std::vector<PolyP> a2_yj;
                bdlop_eval_A1_A2(pp, y_mod, w1_list[j], a2_yj);
                for (size_t q = 0; q < pr.dual_checks; ++q) {
                    for (size_t b = 0; b < B; ++b) {
                        uint64_t hv = h_sc[q][b][j];
                        if (hv == 0) continue;
                        for (size_t i = 0; i < RING_N; ++i)
                            w_lin_list[q][i] = add_mod(w_lin_list[q][i], mul_mod(hv, a2_yj[b][i], p), p);
                    }
                }
            }

            PolyZ c_chal = derive_challenge(pp, stage_id, com_hash, rho_hash, w1_list, w_lin_list);

            std::vector<std::vector<PolyZ>> z_all(n, std::vector<PolyZ>(m_com));
            __int128 dot_zcR = 0, norm2_cR = 0;
            bool norm_ok = true;
            for (size_t j = 0; j < n && norm_ok; ++j) {
                unsigned __int128 sq_zj = 0;
                for (size_t m = 0; m < m_com && norm_ok; ++m) {
                    PolyZ cr = poly_mul_exact_int(c_chal, r_all[j][m]);
                    for (size_t i = 0; i < RING_N; ++i) {
                        int64_t zv = y_all[j][m][i] + cr[i];
                        if (std::llabs(zv) > B_z_inf) { norm_ok = false; break; }
                        z_all[j][m][i] = zv;
                        __int128 zv128 = static_cast<__int128>(zv);
                        __int128 cr128 = static_cast<__int128>(cr[i]);
                        sq_zj += static_cast<unsigned __int128>(zv128 * zv128);
                        dot_zcR += zv128 * cr128;
                        norm2_cR += cr128 * cr128;
                    }
                }
                if (sq_zj > B_z_sq) norm_ok = false;
            }
            if (!norm_ok) continue;

            __int128 A_num = M_base + alpha2 * (2 * dot_zcR - norm2_cR);
            auto us = domain_sep(pp.sid, pp.pp_hash, "sigma_u", {stage_id, attempt});
            us.insert(us.end(), dealer_seed.begin(), dealer_seed.end());
            bool accepted = (A_num <= 0);
            if (!accepted) {
                ShakeBitStream u_stream(us, 256);
                accepted = bernoulli_exp_exact(u_stream, static_cast<unsigned __int128>(A_num), B_den);
            }
            if (accepted) {
                desc.proof.c = c_chal;
                desc.proof.z_list = std::move(z_all);
                desc.proof.attempts = attempt;
                break;
            }
        }
    }

    // 5. Independent Per-Receiver Uncompressed K-PKE-768 + XOF-DEM
    std::vector<std::vector<uint8_t>> keys32(n);
    for (size_t j = 0; j < n; ++j) {
        auto ks = domain_sep(pp.sid, pp.pp_hash, "kem_key", {stage_id, j + 1});
        ks.insert(ks.end(), dealer_seed.begin(), dealer_seed.end());
        keys32[j] = Shake256::hash(ks, 32);
    }
    auto enc_seed = domain_sep(pp.sid, pp.pp_hash, "kem_enc", {stage_id});
    enc_seed.insert(enc_seed.end(), dealer_seed.begin(), dealer_seed.end());

    desc.kem_u.resize(n);
    desc.kem_v.resize(n);
    desc.dem_cts.resize(n);
    static constexpr uint16_t HALF_Q = (KEM_Q + 1) / 2;  // 1665
    for (size_t j = 0; j < n; ++j) {
        std::array<PolyK, KEM_D> r_ntt;
        std::array<PolyK, KEM_D> e0;
        for (size_t idx = 0; idx < KEM_D; ++idx) {
            auto rs = enc_seed; rs.push_back('r');
            append_u32_be(rs, static_cast<uint32_t>(j));
            rs.push_back(static_cast<uint8_t>(idx));
            auto es = enc_seed; es.push_back('e'); es.push_back('0');
            append_u32_be(es, static_cast<uint32_t>(j));
            es.push_back(static_cast<uint8_t>(idx));
            auto rv = sample_cbd_eta(rs, RING_N, KEM_ETA);
            auto ev = sample_cbd_eta(es, RING_N, KEM_ETA);
            for (size_t i = 0; i < RING_N; ++i) {
                r_ntt[idx][i] = static_cast<uint16_t>(signed_mod(rv[i], KEM_Q));
                e0[idx][i] = static_cast<uint16_t>(signed_mod(ev[i], KEM_Q));
            }
            pp.k_ntt.ntt(r_ntt[idx]);
        }
        for (size_t c = 0; c < KEM_D; ++c) {
            PolyK acc{};
            for (size_t r = 0; r < KEM_D; ++r) pp.k_ntt.basemul_acc(pp.A_kem_ntt[r][c], r_ntt[r], acc);
            pp.k_ntt.intt(acc);
            for (size_t i = 0; i < RING_N; ++i)
                desc.kem_u[j][c][i] = static_cast<uint16_t>((acc[i] + e0[c][i]) % KEM_Q);
        }

        PolyK acc{};
        for (size_t idx = 0; idx < KEM_D; ++idx) pp.k_ntt.basemul_acc(pks_ntt[j][idx], r_ntt[idx], acc);
        pp.k_ntt.intt(acc);
        auto ejs = enc_seed; ejs.push_back('e'); ejs.push_back('j');
        append_u32_be(ejs, static_cast<uint32_t>(j));
        auto ej = sample_cbd_eta(ejs, RING_N, KEM_ETA);
        for (size_t i = 0; i < RING_N; ++i) {
            uint16_t bit = (keys32[j][i >> 3] >> (i & 7)) & 1U;
            uint32_t val = acc[i] + static_cast<uint32_t>(signed_mod(ej[i], KEM_Q)) + (bit ? HALF_Q : 0U);
            desc.kem_v[j][i] = static_cast<uint16_t>(val % KEM_Q);
        }
        auto pt = pack_opening_plaintext(sigma_all[j], r_all[j], pr);
        desc.dem_cts[j] = dem_xor(pp, stage_id, j + 1, keys32[j], pt);
    }
    return desc;
}

static inline bool verify_deal(const PublicParameters& pp, const StageDescriptor& desc) {
    const auto& pr = pp.params;
    size_t n = pr.n, B = pr.B_blk(), m_com = pr.m_com();
    uint64_t p = pr.p;
    if (desc.commitments.size() != n || desc.kem_u.size() != n || desc.kem_v.size() != n || desc.dem_cts.size() != n) return false;
    if (pr.t == n) return !desc.has_proof;
    if (!desc.has_proof) return false;

    size_t weight = 0;
    for (int64_t v : desc.proof.c) {
        if (v < -1 || v > 1) return false;
        weight += static_cast<size_t>(v < 0 ? -v : v);
    }
    if (weight != pr.tau_chal) return false;

    auto com_hash = hash_commitments(desc.commitments);
    auto h_sc = derive_dual_check_scalars(pp, desc.stage_id, com_hash);
    auto rho_hash = hash_dual_scalars(h_sc);

    PolyP c_ntt;
    for (size_t i = 0; i < RING_N; ++i) c_ntt[i] = signed_mod(desc.proof.c[i], p);
    pp.p_ntt.ntt(c_ntt);

    unsigned __int128 B_z_sq = pr.B_z_sq_int();
    int64_t B_z_inf = pr.B_z_inf_int();
    std::vector<std::vector<PolyP>> w1_list(n, std::vector<PolyP>(pr.kappa));
    std::vector<PolyP> w_lin_list(pr.dual_checks);
    for (auto& wq : w_lin_list) wq.fill(0);

    for (size_t j = 0; j < n; ++j) {
        unsigned __int128 sq = 0;
        std::vector<PolyP> z_mod(m_com);
        for (size_t m = 0; m < m_com; ++m) {
            for (size_t i = 0; i < RING_N; ++i) {
                int64_t zv = desc.proof.z_list[j][m][i];
                if (std::llabs(zv) > B_z_inf) return false;
                __int128 zv128 = static_cast<__int128>(zv);
                sq += static_cast<unsigned __int128>(zv128 * zv128);
                z_mod[m][i] = signed_mod(zv, p);
            }
        }
        if (sq > B_z_sq) return false;

        std::vector<PolyP> a1_z, a2_z;
        bdlop_eval_A1_A2(pp, z_mod, a1_z, a2_z);

        for (size_t k_idx = 0; k_idx < pr.kappa; ++k_idx) {
            PolyP t1_ntt = desc.commitments[j].t1[k_idx];
            pp.p_ntt.ntt(t1_ntt);
            PolyP ct1 = pp.p_ntt.basemul(c_ntt, t1_ntt);
            pp.p_ntt.intt(ct1);
            for (size_t i = 0; i < RING_N; ++i) w1_list[j][k_idx][i] = sub_mod(a1_z[k_idx][i], ct1[i], p);
        }

        std::vector<PolyP> diff_t2(B);
        for (size_t b = 0; b < B; ++b) {
            PolyP t2_ntt = desc.commitments[j].t2[b];
            pp.p_ntt.ntt(t2_ntt);
            PolyP ct2 = pp.p_ntt.basemul(c_ntt, t2_ntt);
            pp.p_ntt.intt(ct2);
            for (size_t i = 0; i < RING_N; ++i) diff_t2[b][i] = sub_mod(a2_z[b][i], ct2[i], p);
        }
        for (size_t q = 0; q < pr.dual_checks; ++q) {
            for (size_t b = 0; b < B; ++b) {
                uint64_t hv = h_sc[q][b][j];
                if (hv == 0) continue;
                for (size_t i = 0; i < RING_N; ++i)
                    w_lin_list[q][i] = add_mod(w_lin_list[q][i], mul_mod(hv, diff_t2[b][i], p), p);
            }
        }
    }

    PolyZ expected_c = derive_challenge(pp, desc.stage_id, com_hash, rho_hash, w1_list, w_lin_list);
    return expected_c == desc.proof.c;
}

static inline bool verify_pseudo_share(
    const PublicParameters& pp, const StageDescriptor& desc, const PseudoShare& ps) {
    const auto& pr = pp.params;
    if (ps.stage_id != desc.stage_id || ps.participant_id < 1 || ps.participant_id > pr.n) return false;
    if (ps.r_polys.size() != pr.m_com() || ps.sigma_polys.size() != pr.B_blk()) return false;

    uint64_t B_r_sq = pr.B_r_sq_int();
    uint64_t sq = 0;
    std::vector<PolyP> r_mod(pr.m_com());
    for (size_t m = 0; m < pr.m_com(); ++m) {
        for (size_t i = 0; i < RING_N; ++i) {
            int64_t v = ps.r_polys[m][i];
            if (v < -pr.eta_com || v > pr.eta_com) return false;
            sq += static_cast<uint64_t>(v * v);
            r_mod[m][i] = signed_mod(v, pr.p);
        }
    }
    if (sq > B_r_sq) return false;

    std::vector<PolyP> calc_t1, a2r;
    bdlop_eval_A1_A2(pp, r_mod, calc_t1, a2r);
    const auto& com = desc.commitments[ps.participant_id - 1];
    if (calc_t1 != com.t1) return false;
    for (size_t b = 0; b < pr.B_blk(); ++b) {
        for (size_t i = 0; i < RING_N; ++i) {
            if (add_mod(a2r[b][i], ps.sigma_polys[b][i], pr.p) != com.t2[b][i]) return false;
        }
    }
    return true;
}

static inline PseudoShare pseudo_share_gen(
    const PublicParameters& pp, const ParticipantKeyPair& kp,
    const StageDescriptor& desc, bool verify_own = true) {
    size_t j = kp.participant_id;
    size_t j_idx = j - 1;

    // Per-receiver K-PKE-768 decapsulation
    PolyK acc{};
    for (size_t idx = 0; idx < KEM_D; ++idx) {
        PolyK u_ntt = desc.kem_u[j_idx][idx];
        pp.k_ntt.ntt(u_ntt);
        pp.k_ntt.basemul_acc(kp.sk_ntt[idx], u_ntt, acc);
    }
    pp.k_ntt.intt(acc);
    std::vector<uint8_t> key32(32, 0);
    for (size_t i = 0; i < RING_N; ++i) {
        uint32_t diff = (desc.kem_v[j_idx][i] + KEM_Q - acc[i]) % KEM_Q;
        if (diff >= 833U && diff <= 2496U) key32[i >> 3] |= static_cast<uint8_t>(1U << (i & 7));
    }

    auto pt = dem_xor(pp, desc.stage_id, j, key32, desc.dem_cts[j_idx]);
    PseudoShare ps;
    ps.participant_id = j;
    ps.stage_id = desc.stage_id;
    unpack_opening_plaintext(pt, pp.params, ps.sigma_polys, ps.r_polys);
    if (verify_own && !verify_pseudo_share(pp, desc, ps))
        throw std::runtime_error("Dealer complaint: BDLOP verification failed for P_" + std::to_string(j));
    return ps;
}

// A supplied vector is only a hint. Cache one independently computed result
// per thread, keyed by field and ordered, distinct interpolation points.
static inline const std::vector<uint64_t>& checked_lagrange_weights(
    const std::vector<size_t>& pids, uint64_t p, const std::vector<uint64_t>& supplied) {
    struct Cache {
        uint64_t modulus;
        std::vector<size_t> ids;
        std::vector<uint64_t> weights;
    };
    static thread_local Cache cache{};
    if (cache.weights.empty() || cache.modulus != p || cache.ids != pids)
        cache = Cache{p, pids, lagrange_weights_at_zero(pids, p)};
    if (supplied != cache.weights)
        throw std::runtime_error("Invalid precomputed Lagrange weights");
    return cache.weights;
}

static inline std::vector<double> reconstruct(
    const PublicParameters& pp, const StageDescriptor& desc,
    const std::vector<PseudoShare>& pseudo_shares, bool verify = true,
    const std::vector<uint64_t>* precomputed_weights = nullptr) {
    const auto& pr = pp.params;
    size_t t = pr.t, B = pr.B_blk();
    uint64_t p = pr.p;
    if (pseudo_shares.size() < t) throw std::runtime_error("Insufficient pseudo-shares");

    std::vector<size_t> pids(t);
    for (size_t l = 0; l < t; ++l) {
        pids[l] = pseudo_shares[l].participant_id;
        if (pids[l] == 0 || pids[l] > pr.n)
            throw std::runtime_error("Invalid participant_id in pseudo-shares");
        if (pseudo_shares[l].stage_id != desc.stage_id || pseudo_shares[l].sigma_polys.size() != B)
            throw std::runtime_error("Invalid pseudo-share stage or block count");
    }

    std::vector<uint64_t> local_w;
    const auto& w = precomputed_weights
        ? checked_lagrange_weights(pids, p, *precomputed_weights)
        : (local_w = lagrange_weights_at_zero(pids, p));

    if (verify) {
        for (size_t l = 0; l < t; ++l)
            if (!verify_pseudo_share(pp, desc, pseudo_shares[l]))
                throw std::runtime_error("Active cheater detected: P_" + std::to_string(pids[l]));
    }

    std::vector<PolyP> secret_polys(B);
    for (size_t b = 0; b < B; ++b) {
        secret_polys[b].fill(0);
        for (size_t l = 0; l < t; ++l) {
            uint64_t wl = w[l];
            const auto& sig = pseudo_shares[l].sigma_polys[b];
            for (size_t i = 0; i < RING_N; ++i)
                secret_polys[b][i] = add_mod(secret_polys[b][i], mul_mod(wl, sig[i], p), p);
        }
    }
    return decode_two_tier(secret_polys, pr);
}

}  // namespace dplmvss
