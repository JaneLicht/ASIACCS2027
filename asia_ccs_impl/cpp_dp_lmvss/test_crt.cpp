// Standalone C++17 regression tests for Tier-1 CRT and the no-CRT baseline.
#include "dp_lmvss.hpp"
#include <iostream>

using namespace dplmvss;

static void check_roundtrip(Params params, const std::vector<double>& input) {
    params.u = input.size();
    const auto blocks = encode_two_tier(input, params);
    if (decode_two_tier(blocks, params) != input)
        throw std::runtime_error("Packing round trip failed");
    for (size_t i = 0; i < input.size(); ++i) {
        const auto group = i / params.k;
        const auto m = params.crt_moduli[i % params.k];
        const auto actual = blocks[group / RING_N][group % RING_N] % m;
        if (actual != signed_mod(round_half_away(input[i] * params.Q_ell()), m))
            throw std::runtime_error("Wrong CRT residue");
    }
}

template<typename F>
static void require_invalid(F operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("Invalid CRT configuration accepted");
}

int main() {
    Params params;
    const std::vector<double> input = {0.75, 0.75, 0.75, -1, 0, 1, -0.75};
    check_roundtrip(params, input);
    params.crt_moduli = {131074, 131111, 131113};
    if (crt_inverse(131111ULL * 131113, 131074) != 29067)
        throw std::runtime_error("Unexpected inverse modulo 131074");
    check_roundtrip(params, input);
    std::vector<double> many(772);
    for (size_t i = 0; i < many.size(); ++i) many[i] = input[i % input.size()];
    check_roundtrip(params, many);
    params.ell = 0;
    params.crt_moduli = {4, 9, 25};
    check_roundtrip(params, {-1, 1, 0, 1, -1, 1});
    params = Params{};
    params.use_crt = false;
    params.k = 1;
    check_roundtrip(params, input);

    params = Params{};
    params.u = 3;
    for (const auto& invalid : std::vector<std::vector<uint64_t>>{
             {}, {131101}, {0, 131111, 131113}, {131073, 131111, 131113},
             {131074, 131076, 131113}, {131101, 131111, 1000003},
             {131101, 131111, UINT64_MAX}}) {
        params.crt_moduli = invalid;
        require_invalid([&] { setup(params, std::vector<uint8_t>(32)); });
        require_invalid([&] { encode_two_tier({0, 0, 0}, params); });
        require_invalid([&] { decode_two_tier({PolyP{}}, params); });
    }
    require_invalid([] { crt_inverse(6, 9); });
    std::cout << "CRT regression tests passed\n";
}
