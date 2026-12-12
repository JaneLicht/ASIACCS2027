// Comprehensive C++17 Benchmark Suite for DP-LMVSS and 4 Fair Same-Machine Baselines.
// Outputs JSON to stdout (redirect to asia_ccs_impl/results/cpp_benchmark_results.json).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <vector>

#include "baselines.hpp"
#include "dp_lmvss.hpp"

using namespace dplmvss;
using Clock = std::chrono::steady_clock;

struct Stats {
    double median_ms;
    double mean_ms;
    double stdev_ms;
    double iqr_ms;
};

static Stats compute_stats(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    size_t k = samples.size();
    double med = (k % 2 == 1) ? samples[k / 2] : 0.5 * (samples[k / 2 - 1] + samples[k / 2]);
    double mean = std::accumulate(samples.begin(), samples.end(), 0.0) / static_cast<double>(k);
    double var = 0.0;
    for (double v : samples) var += (v - mean) * (v - mean);
    double sd = (k > 1) ? std::sqrt(var / static_cast<double>(k - 1)) : 0.0;
    double q1 = samples[k / 4];
    double q3 = samples[(3 * k) / 4];
    return {med, mean, sd, q3 - q1};
}

template <typename Fn>
static Stats bench_ms(Fn&& fn, size_t warmup, size_t reps) {
    for (size_t i = 0; i < warmup; ++i) fn();
    std::vector<double> samples;
    samples.reserve(reps);
    for (size_t i = 0; i < reps; ++i) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    return compute_stats(samples);
}

static void print_stats_json(const Stats& s) {
    std::cout << "{\"median_ms\": " << std::fixed << std::setprecision(4) << s.median_ms
              << ", \"mean_ms\": " << s.mean_ms
              << ", \"stdev_ms\": " << s.stdev_ms
              << ", \"iqr_ms\": " << s.iqr_ms << "}";
}

struct WireBytes {
    size_t sk_bytes;
    size_t pk_bytes;
    size_t com_bytes;
    size_t proof_bytes;
    size_t kem_bytes;
    size_t dem_bytes;
    size_t stage_pub_total;
    size_t ps_bytes;
};

static WireBytes calc_dplmvss_wire(const Params& pr) {
    size_t N = RING_N, n = pr.n, B = pr.B_blk(), b_p = pr.b_p();
    size_t poly_p = (N * b_p + 7) / 8;
    size_t sk = (KEM_D * N * 3 + 7) / 8;
    size_t pk = (KEM_D * N * 12 + 7) / 8;
    size_t com = n * (pr.kappa + B) * poly_p;
    size_t z_bits = pr.z_bits();
    size_t proof = (pr.t == n) ? 0 : (32 + (n * pr.m_com() * N * z_bits + 7) / 8);
    size_t kem = n * ((KEM_D * N * 12 + 7) / 8 + (N * 12 + 7) / 8);
    size_t opening = (B * N * b_p + 7) / 8 + (pr.m_com() * N * 3 + 7) / 8;
    size_t dem = n * opening;
    return {sk, pk, com, proof, kem, dem, com + proof + kem + dem, opening};
}

static std::vector<double> make_secret(size_t u) {
    std::vector<double> s(u);
    for (size_t i = 0; i < u; ++i)
        s[i] = -0.9 + 1.8 * static_cast<double>(i % 997) / 996.0;
    return s;
}

int main() {
    const size_t REPS = 30;
    const size_t WARMUP = 3;
    std::vector<uint8_t> sid(32, 0x42);

    std::cout << "{\n";

    // =========================================================================
    // 1. Core Operation Microbenchmarks (n=8, t=5, u=768, k=3, B_blk=1)
    // =========================================================================
    {
        Params pr; pr.n = 8; pr.t = 5; pr.u = 768; pr.k = 3; pr.use_crt = true;
        auto pp = setup(pr, sid);
        std::vector<ParticipantKeyPair> kps;
        std::vector<std::array<PolyK, KEM_D>> pks;
        for (size_t j = 1; j <= pr.n; ++j) {
            auto kpj = keygen(pp, j, std::vector<uint8_t>(32, static_cast<uint8_t>(j)));
            pks.push_back(kpj.pk_ntt);
            kps.push_back(std::move(kpj));
        }
        auto sec = make_secret(pr.u);
        auto enc_sec = encode_two_tier(sec, pr);
        auto desc = stage_deal(pp, pks, 1, sec, std::vector<uint8_t>(32, 9));
        auto ps0 = pseudo_share_gen(pp, kps[0], desc, true);

        PolyP a{}, b{};
        for (size_t i = 0; i < RING_N; ++i) { a[i] = (i * 1234567ULL + 7) % pr.p; b[i] = (i * 7654321ULL + 13) % pr.p; }
        PolyK ak{}, bk{};
        for (size_t i = 0; i < RING_N; ++i) { ak[i] = (i * 19 + 3) % KEM_Q; bk[i] = (i * 23 + 5) % KEM_Q; }
        std::vector<size_t> pids = {1, 2, 3, 4, 5};
        auto pre_w = lagrange_weights_at_zero(pids, pr.p);
        std::vector<PseudoShare> ps_t;
        for (size_t l = 0; l < 5; ++l) ps_t.push_back(pseudo_share_gen(pp, kps[l], desc, true));

        volatile uint64_t sink = 0;
        auto s_ntt_p = bench_ms([&]() {
            PolyP x = a, y = b;
            pp.p_ntt.ntt(x); pp.p_ntt.ntt(y);
            PolyP z = pp.p_ntt.basemul(x, y);
            pp.p_ntt.intt(z);
            sink ^= z[0];
        }, WARMUP, 200);

        auto s_ntt_k = bench_ms([&]() {
            PolyK x = ak, y = bk, z{};
            pp.k_ntt.ntt(x); pp.k_ntt.ntt(y);
            pp.k_ntt.basemul_acc(x, y, z);
            pp.k_ntt.intt(z);
            sink ^= z[0];
        }, WARMUP, 200);

        auto s_enc = bench_ms([&]() { auto p = encode_two_tier(sec, pr); sink ^= p[0][0]; }, WARMUP, 100);
        auto s_dec = bench_ms([&]() { auto d = decode_two_tier(enc_sec, pr); sink ^= static_cast<uint64_t>(d[0] * 1000); }, WARMUP, 100);
        auto s_keygen = bench_ms([&]() { auto k2 = keygen(pp, 1, std::vector<uint8_t>(32, 7)); sink ^= k2.pk_ntt[0][0]; }, WARMUP, 100);
        auto s_bdlop_ver = bench_ms([&]() { sink ^= verify_pseudo_share(pp, desc, ps0); }, WARMUP, 100);
        auto s_lag_w = bench_ms([&]() { auto w = lagrange_weights_at_zero(pids, pr.p); sink ^= w[0]; }, WARMUP, 200);
        auto s_rec_pre = bench_ms([&]() { auto r = reconstruct(pp, desc, ps_t, false, &pre_w); sink ^= static_cast<uint64_t>(r[0] * 1000); }, WARMUP, 100);
        auto s_rec_full = bench_ms([&]() { auto r = reconstruct(pp, desc, ps_t, false, nullptr); sink ^= static_cast<uint64_t>(r[0] * 1000); }, WARMUP, 100);

        std::cout << "  \"microbenchmarks\": {\n";
        std::cout << "    \"poly_mul_Rp_partial_ntt\": "; print_stats_json(s_ntt_p); std::cout << ",\n";
        std::cout << "    \"poly_mul_R3329_kem_ntt\": "; print_stats_json(s_ntt_k); std::cout << ",\n";
        std::cout << "    \"intcrt_encode_u768\": "; print_stats_json(s_enc); std::cout << ",\n";
        std::cout << "    \"intcrt_decode_u768\": "; print_stats_json(s_dec); std::cout << ",\n";
        std::cout << "    \"participant_keygen\": "; print_stats_json(s_keygen); std::cout << ",\n";
        std::cout << "    \"verify_single_pseudoshare_bdlop\": "; print_stats_json(s_bdlop_ver); std::cout << ",\n";
        std::cout << "    \"lagrange_weight_precomp_t5\": "; print_stats_json(s_lag_w); std::cout << ",\n";
        std::cout << "    \"reconstruct_unverified_precomp_w\": "; print_stats_json(s_rec_pre); std::cout << ",\n";
        std::cout << "    \"reconstruct_unverified_onthefly_w\": "; print_stats_json(s_rec_full); std::cout << "\n";
        std::cout << "  },\n";
        (void)sink;
    }

    // =========================================================================
    // 2. E1 & E2: Full DP-LMVSS (CRT vs No-CRT) + 4 Fair Baselines across u in {192, 768, 2304, 8192}
    // =========================================================================
    std::cout << "  \"comparison_u_sweep\": [\n";
    std::vector<size_t> u_list = {192, 768, 2304, 8192};
    for (size_t ui = 0; ui < u_list.size(); ++ui) {
        size_t u = u_list[ui];
        size_t n = 8, t = 5;
        auto sec = make_secret(u);
        std::vector<size_t> pids = {1, 2, 3, 4, 5};
        size_t reps_u = (u >= 8192) ? 15 : REPS;

        auto run_dplmvss_cfg = [&](bool use_crt) {
            Params pr; pr.n = n; pr.t = t; pr.u = u; pr.k = use_crt ? 3 : 1; pr.use_crt = use_crt;
            auto pp = setup(pr, sid);
            std::vector<ParticipantKeyPair> kps;
            std::vector<std::array<PolyK, KEM_D>> pks;
            for (size_t j = 1; j <= n; ++j) {
                auto kp = keygen(pp, j, std::vector<uint8_t>(32, static_cast<uint8_t>(j)));
                pks.push_back(kp.pk_ntt); kps.push_back(kp);
            }
            uint64_t stg = 1;
            StageDescriptor last_desc;
            auto s_deal = bench_ms([&]() {
                last_desc = stage_deal(pp, pks, stg++, sec, std::vector<uint8_t>(32, 0x55));
            }, WARMUP, reps_u);
            auto s_vdeal = bench_ms([&]() {
                if (!verify_deal(pp, last_desc)) throw std::runtime_error("verify_deal failed");
            }, WARMUP, reps_u);
            PseudoShare last_ps;
            auto s_ps1 = bench_ms([&]() {
                last_ps = pseudo_share_gen(pp, kps[0], last_desc, true);
            }, WARMUP, reps_u);
            std::vector<PseudoShare> ps_t;
            for (size_t l = 0; l < t; ++l) ps_t.push_back(pseudo_share_gen(pp, kps[l], last_desc, true));
            auto pre_w = lagrange_weights_at_zero(pids, pr.p);
            auto s_rec_ver = bench_ms([&]() {
                auto r = reconstruct(pp, last_desc, ps_t, true, &pre_w);
                if (r.empty()) throw std::runtime_error("empty");
            }, WARMUP, reps_u);
            auto s_rec_only = bench_ms([&]() {
                auto r = reconstruct(pp, last_desc, ps_t, false, &pre_w);
                if (r.empty()) throw std::runtime_error("empty");
            }, WARMUP, reps_u);
            auto wb = calc_dplmvss_wire(pr);
            std::cout << "{\"B_blk\": " << pr.B_blk() << ", \"L\": " << pr.L()
                      << ", \"deal\": "; print_stats_json(s_deal);
            std::cout << ", \"verify_deal\": "; print_stats_json(s_vdeal);
            std::cout << ", \"ps_1p\": "; print_stats_json(s_ps1);
            std::cout << ", \"recon_with_verify\": "; print_stats_json(s_rec_ver);
            std::cout << ", \"recon_only_precomp_w\": "; print_stats_json(s_rec_only);
            std::cout << ", \"wire\": {\"sk_B\": " << wb.sk_bytes << ", \"pk_B\": " << wb.pk_bytes
                      << ", \"com_B\": " << wb.com_bytes << ", \"proof_B\": " << wb.proof_bytes
                      << ", \"kem_B\": " << wb.kem_bytes << ", \"dem_B\": " << wb.dem_bytes
                      << ", \"stage_pub_B\": " << wb.stage_pub_total << ", \"ps_1p_B\": " << wb.ps_bytes << "}}";
        };

        // Baseline 1: XOF-Shift-MinQ (18-bit q0)
        auto xst = xof_setup(n, t, u, sid);
        XofStagePub xpub;
        uint64_t xstg = 1;
        auto s_xdeal = bench_ms([&]() { xpub = xof_stage_deal(xst, xstg++, sec, std::vector<uint8_t>(32, 0x33)); }, WARMUP, reps_u);
        std::vector<uint64_t> xps1;
        auto s_xps1 = bench_ms([&]() { xps1 = xof_ps_gen(xst, 1, xpub); }, WARMUP, reps_u);
        std::vector<std::vector<uint64_t>> xps_t;
        for (size_t l = 1; l <= t; ++l) xps_t.push_back(xof_ps_gen(xst, l, xpub));
        auto xpre_w = lagrange_weights_at_zero(pids, MIN_Q0);
        volatile double bsink = 0.0;
        auto s_xrec = bench_ms([&]() { auto r = xof_reconstruct(xst, pids, xps_t, &xpre_w); bsink += r[0]; }, WARMUP, reps_u);
        size_t xof_pub_B = (n * u * 18 + 7) / 8;
        size_t xof_ps_B = (u * 18 + 7) / 8;

        // Baseline 3: Shamir-Redist (18-bit q0)
        uint64_t sstg = 1;
        std::vector<std::vector<uint64_t>> sshares;
        auto s_shdeal = bench_ms([&]() { sshares = shamir_redist_deal(n, t, u, MIN_Q0, sstg++, sec, std::vector<uint8_t>(32, 0x44)); }, WARMUP, reps_u);
        std::vector<std::vector<uint64_t>> sh_sub(sshares.begin(), sshares.begin() + t);
        auto s_shrec = bench_ms([&]() { auto r = xof_reconstruct(xst, pids, sh_sub, &xpre_w); bsink += r[0]; }, WARMUP, reps_u);

        // Baseline 4: Hash-LMSS (52-bit p, linear projection)
        auto hst = hashlmss_setup(n, t, u, sid);
        std::vector<std::vector<uint64_t>> hM;
        uint64_t hstg = 1;
        auto s_hdeal = bench_ms([&]() { hM = hashlmss_stage_deal(hst, hstg++, sec, std::vector<uint8_t>(32, 0x66)); }, WARMUP, reps_u);
        std::vector<uint64_t> hps1;
        auto s_hps1 = bench_ms([&]() { hps1 = hashlmss_ps_gen(hst, 1, hstg - 1, hM); }, WARMUP, reps_u);
        std::vector<std::vector<uint64_t>> hps_t;
        for (size_t l = 1; l <= t; ++l) hps_t.push_back(hashlmss_ps_gen(hst, l, hstg - 1, hM));
        auto hpre_w = lagrange_weights_at_zero(pids, DEFAULT_P);
        auto s_hrec = bench_ms([&]() {
            std::vector<uint64_t> rec(u, 0);
            for (size_t l = 0; l < t; ++l)
                for (size_t i = 0; i < u; ++i) rec[i] = add_mod(rec[i], mul_mod(hpre_w[l], hps_t[l][i], DEFAULT_P), DEFAULT_P);
            auto d = dequantize_from_mod(rec, 16, DEFAULT_P); bsink += d[0];
        }, WARMUP, reps_u);
        (void)bsink;
        size_t h_sk_B = (n * 52 + 7) / 8;
        size_t h_pub_B = (n * u * 52 + 7) / 8;
        size_t h_ps_B = (u * 52 + 7) / 8;

        std::cout << "    {\"u\": " << u << ", \"n\": " << n << ", \"t\": " << t << ",\n";
        std::cout << "     \"dp_lmvss_crt\": "; run_dplmvss_cfg(true); std::cout << ",\n";
        std::cout << "     \"dp_lmvss_nocrt\": "; run_dplmvss_cfg(false); std::cout << ",\n";
        std::cout << "     \"xof_shift_minq\": {\"deal\": "; print_stats_json(s_xdeal);
        std::cout << ", \"ps_1p\": "; print_stats_json(s_xps1);
        std::cout << ", \"recon\": "; print_stats_json(s_xrec);
        std::cout << ", \"wire\": {\"sk_B\": 32, \"stage_pub_B\": " << xof_pub_B << ", \"ps_1p_B\": " << xof_ps_B << "}},\n";
        std::cout << "     \"shamir_redist_minq\": {\"deal\": "; print_stats_json(s_shdeal);
        std::cout << ", \"recon\": "; print_stats_json(s_shrec);
        std::cout << ", \"wire\": {\"priv_per_stage_B\": " << xof_pub_B << ", \"ps_1p_B\": " << xof_ps_B << "}},\n";
        std::cout << "     \"hash_lmss_52b\": {\"deal\": "; print_stats_json(s_hdeal);
        std::cout << ", \"ps_1p\": "; print_stats_json(s_hps1);
        std::cout << ", \"recon\": "; print_stats_json(s_hrec);
        std::cout << ", \"wire\": {\"sk_B\": " << h_sk_B << ", \"stage_pub_B\": " << h_pub_B << ", \"ps_1p_B\": " << h_ps_B << "}}\n";
        std::cout << "    }" << (ui + 1 < u_list.size() ? "," : "") << "\n";
    }
    std::cout << "  ],\n";

    // =========================================================================
    // 3. E3: Party Scalability Sweep n in {8, 16, 32, 64} (t = floor(2n/3), u = 768)
    // =========================================================================
    std::cout << "  \"scalability_n_sweep\": [\n";
    std::vector<size_t> n_list = {8, 16, 32, 64};
    for (size_t ni = 0; ni < n_list.size(); ++ni) {
        size_t n = n_list[ni];
        size_t t = (2 * n) / 3;
        size_t u = 768;
        Params pr; pr.n = n; pr.t = t; pr.u = u; pr.k = 3; pr.use_crt = true;
        auto pp = setup(pr, sid);
        auto sec = make_secret(u);
        std::vector<ParticipantKeyPair> kps;
        std::vector<std::array<PolyK, KEM_D>> pks;
        for (size_t j = 1; j <= n; ++j) {
            auto kp = keygen(pp, j, std::vector<uint8_t>(32, static_cast<uint8_t>(j)));
            pks.push_back(kp.pk_ntt); kps.push_back(kp);
        }
        size_t reps_n = (n >= 64) ? 10 : 20;
        uint64_t stg = 1;
        StageDescriptor desc;
        auto s_deal = bench_ms([&]() { desc = stage_deal(pp, pks, stg++, sec, std::vector<uint8_t>(32, 0x77)); }, 2, reps_n);
        auto s_vdeal = bench_ms([&]() { if (!verify_deal(pp, desc)) throw std::runtime_error("vd"); }, 2, reps_n);
        auto s_ps1 = bench_ms([&]() { auto p = pseudo_share_gen(pp, kps[0], desc, true); (void)p; }, 2, reps_n);
        std::vector<PseudoShare> ps_t;
        std::vector<size_t> pids;
        for (size_t l = 0; l < t; ++l) { ps_t.push_back(pseudo_share_gen(pp, kps[l], desc, true)); pids.push_back(l + 1); }
        auto pre_w = lagrange_weights_at_zero(pids, pr.p);
        auto s_rec_ver = bench_ms([&]() { auto r = reconstruct(pp, desc, ps_t, true, &pre_w); (void)r; }, 2, reps_n);
        auto wb = calc_dplmvss_wire(pr);

        std::cout << "    {\"n\": " << n << ", \"t\": " << t << ", \"u\": " << u
                  << ", \"deal\": "; print_stats_json(s_deal);
        std::cout << ", \"verify_deal\": "; print_stats_json(s_vdeal);
        std::cout << ", \"ps_1p\": "; print_stats_json(s_ps1);
        std::cout << ", \"recon_with_verify\": "; print_stats_json(s_rec_ver);
        std::cout << ", \"wire\": {\"sk_B\": " << wb.sk_bytes << ", \"stage_pub_B\": " << wb.stage_pub_total
                  << ", \"ps_1p_B\": " << wb.ps_bytes << "}}" << (ni + 1 < n_list.size() ? "," : "") << "\n";
    }
    std::cout << "  ],\n";

    // =========================================================================
    // 4. E4: Multi-Stage Cumulative Run m in {1, 10, 50} (n=8, t=5, u=768)
    // =========================================================================
    std::cout << "  \"multistage_m_sweep\": [\n";
    std::vector<size_t> m_list = {1, 10, 50};
    {
        Params pr; pr.n = 8; pr.t = 5; pr.u = 768; pr.k = 3; pr.use_crt = true;
        auto pp = setup(pr, sid);
        auto sec = make_secret(pr.u);
        std::vector<ParticipantKeyPair> kps;
        std::vector<std::array<PolyK, KEM_D>> pks;
        for (size_t j = 1; j <= pr.n; ++j) {
            auto kp = keygen(pp, j, std::vector<uint8_t>(32, static_cast<uint8_t>(j)));
            pks.push_back(kp.pk_ntt); kps.push_back(kp);
        }
        std::vector<size_t> pids = {1, 2, 3, 4, 5};
        auto pre_w = lagrange_weights_at_zero(pids, pr.p);
        auto wb = calc_dplmvss_wire(pr);

        for (size_t mi = 0; mi < m_list.size(); ++mi) {
            size_t m = m_list[mi];
            size_t trials = (m == 1) ? 10 : 1;
            double deal_ms = 0, vdeal_ms = 0, ps_all_ms = 0, rec_ms = 0, total_ms = 0;
            for (size_t tr = 0; tr < trials; ++tr) {
                auto t0 = Clock::now();
                for (size_t s = 1; s <= m; ++s) {
                    uint64_t sid_stage = tr * m + s;
                    auto a0 = Clock::now();
                    auto desc = stage_deal(pp, pks, sid_stage, sec, std::vector<uint8_t>(32, static_cast<uint8_t>(sid_stage & 0xFF)));
                    auto a1 = Clock::now();
                    if (!verify_deal(pp, desc)) throw std::runtime_error("vd");
                    auto a2 = Clock::now();
                    std::vector<PseudoShare> ps_t;
                    for (size_t l = 0; l < pr.t; ++l) ps_t.push_back(pseudo_share_gen(pp, kps[l], desc, true));
                    auto a3 = Clock::now();
                    auto r = reconstruct(pp, desc, ps_t, true, &pre_w);
                    auto a4 = Clock::now();
                    deal_ms += std::chrono::duration<double, std::milli>(a1 - a0).count();
                    vdeal_ms += std::chrono::duration<double, std::milli>(a2 - a1).count();
                    ps_all_ms += std::chrono::duration<double, std::milli>(a3 - a2).count();
                    rec_ms += std::chrono::duration<double, std::milli>(a4 - a3).count();
                    (void)r;
                }
                auto t1 = Clock::now();
                total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
            }
            deal_ms /= static_cast<double>(trials);
            vdeal_ms /= static_cast<double>(trials);
            ps_all_ms /= static_cast<double>(trials);
            rec_ms /= static_cast<double>(trials);
            total_ms /= static_cast<double>(trials);
            size_t shamir_priv_B = m * ((pr.n * pr.u * 18 + 7) / 8);
            std::cout << "    {\"m\": " << m
                      << ", \"deal_total_ms\": " << std::fixed << std::setprecision(3) << deal_ms
                      << ", \"vdeal_total_ms\": " << vdeal_ms
                      << ", \"ps_t_total_ms\": " << ps_all_ms
                      << ", \"recon_total_ms\": " << rec_ms
                      << ", \"e2e_total_ms\": " << total_ms
                      << ", \"dplmvss_sk_B\": " << wb.sk_bytes
                      << ", \"dplmvss_priv_channel_B\": 0"
                      << ", \"dplmvss_pub_total_B\": " << (m * wb.stage_pub_total)
                      << ", \"shamir_minq_priv_total_B\": " << shamir_priv_B
                      << "}" << (mi + 1 < m_list.size() ? "," : "") << "\n";
        }
    }
    std::cout << "  ]\n";
    std::cout << "}\n";
    return 0;
}
