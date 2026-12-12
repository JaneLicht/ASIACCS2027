#include "dp_lmvss.hpp"
#include <iostream>

using namespace dplmvss;

template<class F> void must_reject(F f) {
    try { f(); }
    catch (const std::runtime_error&) { return; }
    throw std::logic_error("Reconstruction accepted invalid inputs");
}

int main() {
    Params pr;
    pr.n = 3; pr.t = 2; pr.u = 3;
    auto pp = setup(pr, std::vector<uint8_t>(32, 1));
    std::vector<ParticipantKeyPair> kps;
    std::vector<std::array<PolyK, KEM_D>> pks;
    for (size_t j = 1; j <= pr.n; ++j) {
        kps.push_back(keygen(pp, j, std::vector<uint8_t>(32, j)));
        pks.push_back(kps.back().pk_ntt);
    }
    std::vector<double> secret = {0.75, -0.25, 0.5};
    auto d = stage_deal(pp, pks, 1, secret, std::vector<uint8_t>(32, 4));
    if (!verify_deal(pp, d)) return 1;
    auto a = pseudo_share_gen(pp, kps[0], d);
    auto b = pseudo_share_gen(pp, kps[1], d);
    auto w = lagrange_weights_at_zero({1, 2}, pr.p);
    auto reversed = lagrange_weights_at_zero({2, 1}, pr.p);
    auto other = lagrange_weights_at_zero({1, 2}, 3329);
    must_reject([&] { lagrange_weights_at_zero({1, 1}, pr.p); });
    for (bool verify : {true, false}) {
        if (reconstruct(pp, d, {a, b}, verify) != secret ||
            reconstruct(pp, d, {a, b}, verify, &w) != secret) return 2;
        must_reject([&] { reconstruct(pp, d, {a, a}, verify); });
        must_reject([&] { reconstruct(pp, d, {a, a}, verify, &w); });
        for (auto bad : {std::vector<uint64_t>{0, 0}, std::vector<uint64_t>{1}, other})
            must_reject([&] { reconstruct(pp, d, {a, b}, verify, &bad); });
        must_reject([&] { reconstruct(pp, d, {b, a}, verify, &w); });
        if (reconstruct(pp, d, {b, a}, verify, &reversed) != secret) return 3;
        for (auto pid : {0, 4}) {
            auto invalid = a;
            invalid.participant_id = pid;
            must_reject([&] { reconstruct(pp, d, {invalid, b}, verify); });
        }
    }
    std::cout << "Reconstruction checks passed\n";
}
