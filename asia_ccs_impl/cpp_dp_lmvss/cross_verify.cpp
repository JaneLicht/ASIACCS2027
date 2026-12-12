// Bit-for-bit cross-verification tool between C++17 DP-LMVSS and Python DP-LMVSS.
#include <iomanip>
#include <iostream>
#include <sstream>

#include "dp_lmvss.hpp"

using namespace dplmvss;

static std::string to_hex(const std::vector<uint8_t>& b) {
    std::ostringstream oss;
    oss << std::hex << std::setfill('0');
    for (uint8_t v : b) oss << std::setw(2) << static_cast<int>(v);
    return oss.str();
}

int main() {
    // 1. Verify SHAKE256
    std::string msg = "DP-LMVSS-ASIACCS2027";
    auto h = Shake256::hash(reinterpret_cast<const uint8_t*>(msg.data()), msg.size(), 32);
    std::cout << "SHAKE256=" << to_hex(h) << "\n";

    // 2. Deterministic setup + keygen + stage_deal + verify_deal + pseudo_share_gen + reconstruct
    Params pr;
    pr.n = 5; pr.t = 3; pr.u = 192; pr.k = 3; pr.use_crt = true;
    std::vector<uint8_t> sid(32, 0xAA);
    auto pp = setup(pr, sid);
    std::cout << "PP_HASH=" << to_hex(pp.pp_hash) << "\n";

    std::vector<ParticipantKeyPair> kps;
    std::vector<std::array<PolyK, KEM_D>> pks;
    for (size_t j = 1; j <= pr.n; ++j) {
        auto kp = keygen(pp, j, std::vector<uint8_t>(32, static_cast<uint8_t>(j)));
        pks.push_back(kp.pk_ntt);
        kps.push_back(kp);
    }
    std::cout << "PK1_0_0=" << kps[0].pk_ntt[0][0] << "," << kps[0].pk_ntt[0][1] << "\n";

    std::vector<double> secret(192);
    for (size_t i = 0; i < 192; ++i) secret[i] = -0.75 + 1.5 * static_cast<double>(i) / 191.0;
    auto desc = stage_deal(pp, pks, 1, secret, std::vector<uint8_t>(32, 0x11));
    bool vd = verify_deal(pp, desc);
    auto com_h = hash_commitments(desc.commitments);
    std::cout << "COM_HASH=" << to_hex(com_h) << "\n";
    std::cout << "VERIFY_DEAL=" << (vd ? "1" : "0") << "\n";
    std::cout << "PROOF_ATTEMPTS=" << desc.proof.attempts << "\n";
    std::cout << "DEM0_HEX=" << to_hex(std::vector<uint8_t>(desc.dem_cts[0].begin(), desc.dem_cts[0].begin() + 16)) << "\n";

    std::vector<PseudoShare> ps_sub;
    for (size_t idx : {0UL, 2UL, 4UL}) {
        auto ps = pseudo_share_gen(pp, kps[idx], desc, true);
        if (!verify_pseudo_share(pp, desc, ps)) return 2;
        ps_sub.push_back(ps);
    }
    auto rec = reconstruct(pp, desc, ps_sub, true);
    double max_err = 0.0;
    for (size_t i = 0; i < 192; ++i) max_err = std::max(max_err, std::abs(rec[i] - secret[i]));
    std::cout << "MAX_ERR=" << std::setprecision(12) << max_err << "\n";

    // Active tamper test: flip 1 bit in sigma_polys[0][0]
    auto bad_ps = ps_sub[1];
    bad_ps.sigma_polys[0][0] = add_mod(bad_ps.sigma_polys[0][0], 1, pr.p);
    bool caught = !verify_pseudo_share(pp, desc, bad_ps);
    std::cout << "TAMPER_CAUGHT=" << (caught ? "1" : "0") << "\n";

    // Out-of-range secret domain check (malicious dealer constant term 65537 > Delta * 2^ell)
    bool range_caught = false;
    try {
        std::vector<PolyP> bad_polys(pr.B_blk());
        for (auto& bp : bad_polys) bp.fill(0);
        bad_polys[0][0] = 65537ULL;
        (void)decode_two_tier(bad_polys, pr, true);
    } catch (const std::runtime_error&) {
        range_caught = true;
    }
    std::cout << "RANGE_CAUGHT=" << (range_caught ? "1" : "0") << "\n";

    return (vd && caught && range_caught && max_err <= std::ldexp(1.0, -17)) ? 0 : 1;
}
