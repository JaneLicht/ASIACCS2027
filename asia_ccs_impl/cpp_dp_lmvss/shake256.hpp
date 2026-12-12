#pragma once
// Self-contained FIPS 202 SHAKE-256 implementation (zero external dependencies).

#include <cstdint>
#include <cstring>
#include <vector>

namespace dplmvss {

class Shake256 {
public:
    static constexpr size_t RATE = 136;  // 1088 bits = 136 bytes

    Shake256() { reset(); }

    void reset() {
        std::memset(st_, 0, sizeof(st_));
        pos_ = 0;
        finalized_ = false;
    }

    void update(const uint8_t* data, size_t len) {
        size_t i = 0;
        while (i < len) {
            size_t take = RATE - pos_;
            if (take > len - i) take = len - i;
            for (size_t k = 0; k < take; ++k) {
                reinterpret_cast<uint8_t*>(st_)[pos_ + k] ^= data[i + k];
            }
            pos_ += take;
            i += take;
            if (pos_ == RATE) {
                keccak_f1600(st_);
                pos_ = 0;
            }
        }
    }

    void update(const std::vector<uint8_t>& v) {
        if (!v.empty()) update(v.data(), v.size());
    }

    void update_u32_be(uint32_t v) {
        uint8_t b[4] = {
            static_cast<uint8_t>((v >> 24) & 0xFF),
            static_cast<uint8_t>((v >> 16) & 0xFF),
            static_cast<uint8_t>((v >> 8) & 0xFF),
            static_cast<uint8_t>(v & 0xFF)
        };
        update(b, 4);
    }

    void update_u64_be(uint64_t v) {
        uint8_t b[8] = {
            static_cast<uint8_t>((v >> 56) & 0xFF),
            static_cast<uint8_t>((v >> 48) & 0xFF),
            static_cast<uint8_t>((v >> 40) & 0xFF),
            static_cast<uint8_t>((v >> 32) & 0xFF),
            static_cast<uint8_t>((v >> 24) & 0xFF),
            static_cast<uint8_t>((v >> 16) & 0xFF),
            static_cast<uint8_t>((v >> 8) & 0xFF),
            static_cast<uint8_t>(v & 0xFF)
        };
        update(b, 8);
    }

    void update_u64_le(uint64_t v) {
        uint8_t b[8] = {
            static_cast<uint8_t>(v & 0xFF),
            static_cast<uint8_t>((v >> 8) & 0xFF),
            static_cast<uint8_t>((v >> 16) & 0xFF),
            static_cast<uint8_t>((v >> 24) & 0xFF),
            static_cast<uint8_t>((v >> 32) & 0xFF),
            static_cast<uint8_t>((v >> 40) & 0xFF),
            static_cast<uint8_t>((v >> 48) & 0xFF),
            static_cast<uint8_t>((v >> 56) & 0xFF)
        };
        update(b, 8);
    }

    void squeeze(uint8_t* out, size_t out_len) {
        if (!finalized_) {
            reinterpret_cast<uint8_t*>(st_)[pos_] ^= 0x1F;
            reinterpret_cast<uint8_t*>(st_)[RATE - 1] ^= 0x80;
            keccak_f1600(st_);
            pos_ = 0;
            finalized_ = true;
        }
        size_t i = 0;
        while (i < out_len) {
            if (pos_ == RATE) {
                keccak_f1600(st_);
                pos_ = 0;
            }
            size_t take = RATE - pos_;
            if (take > out_len - i) take = out_len - i;
            std::memcpy(out + i, reinterpret_cast<uint8_t*>(st_) + pos_, take);
            pos_ += take;
            i += take;
        }
    }

    std::vector<uint8_t> digest(size_t out_len) {
        std::vector<uint8_t> out(out_len);
        squeeze(out.data(), out_len);
        return out;
    }

    static std::vector<uint8_t> hash(const uint8_t* data, size_t len, size_t out_len) {
        Shake256 xof;
        xof.update(data, len);
        return xof.digest(out_len);
    }

    static std::vector<uint8_t> hash(const std::vector<uint8_t>& data, size_t out_len) {
        return hash(data.data(), data.size(), out_len);
    }

private:
    uint64_t st_[25];
    size_t pos_;
    bool finalized_;

    static inline uint64_t rotl64(uint64_t x, unsigned int s) {
        return (x << s) | (x >> (64U - s));
    }

    static void keccak_f1600(uint64_t st[25]) {
        static constexpr uint64_t RC[24] = {
            0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL,
            0x8000000080008000ULL, 0x000000000000808bULL, 0x0000000080000001ULL,
            0x8000000080008081ULL, 0x8000000000008009ULL, 0x000000000000008aULL,
            0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
            0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL,
            0x8000000000008003ULL, 0x8000000000008002ULL, 0x8000000000000080ULL,
            0x000000000000800aULL, 0x800000008000000aULL, 0x8000000080008081ULL,
            0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
        };
        static constexpr unsigned int RHO[24] = {
            1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
            27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44
        };
        static constexpr unsigned int PI[24] = {
            10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
            15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1
        };

        for (int round = 0; round < 24; ++round) {
            uint64_t bc[5];
            for (int i = 0; i < 5; ++i)
                bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
            for (int i = 0; i < 5; ++i) {
                uint64_t t = bc[(i + 4) % 5] ^ rotl64(bc[(i + 1) % 5], 1);
                for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
            }
            uint64_t t = st[1];
            for (int i = 0; i < 24; ++i) {
                unsigned int j = PI[i];
                bc[0] = st[j];
                st[j] = rotl64(t, RHO[i]);
                t = bc[0];
            }
            for (int j = 0; j < 25; j += 5) {
                for (int i = 0; i < 5; ++i) bc[i] = st[j + i];
                for (int i = 0; i < 5; ++i) st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
            }
            st[0] ^= RC[round];
        }
    }
};

}  // namespace dplmvss
