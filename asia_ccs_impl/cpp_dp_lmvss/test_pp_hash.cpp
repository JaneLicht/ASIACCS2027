// Shared vectors with dp_lmvss/tests/test_pp_hash.py.
#include "dp_lmvss.hpp"
#include <iomanip>
#include <sstream>

using namespace dplmvss;

static std::string digest(const Params& pr, size_t sid_size = 32) {
    const auto pp = setup(pr, std::vector<uint8_t>(sid_size, 0xAA));
    std::ostringstream out;
    out << std::hex << std::setfill('0');
    for (auto b : pp.pp_hash) out << std::setw(2) << static_cast<int>(b);
    return out.str();
}

int main() {
    Params pr;
    pr.n = 5; pr.t = 3; pr.u = 192;
    const auto base = digest(pr);
    if (base != "fddcb9b1a9638b40d93aa27f1fc737d0088dbcda0f65d1ea7ac5dac4f2654847") return 1;
    auto narrow = pr;
    narrow.delta = 0.5;
    const auto reduced = digest(narrow);
    if (reduced != "920eb68f6247b4394e790a37457b06de06b00be6926b1ebced37f8296c5b9c2b") return 2;
    narrow.delta = 0.5000001;
    if (digest(narrow) == reduced) return 3;
    auto checks = pr;
    ++checks.dual_checks;
    if (digest(checks) == base) return 4;
    auto alpha = pr;
    ++alpha.alpha_rej;
    if (digest(alpha) == base) return 5;
    auto seed = pr;
    seed.seed_bytes = 64;
    if (digest(seed, 64) == digest(pr, 64)) return 6;
}
