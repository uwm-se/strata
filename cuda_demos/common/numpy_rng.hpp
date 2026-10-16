// Host RNG matching NumPy 1.26 Generator(PCG64) / np.random.default_rng(seed).
// Used only to reproduce the Strata demos' initial conditions.
#pragma once

#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace numpy_rng {
namespace detail {

constexpr uint32_t kInitA = 0x43b0d7e5u;
constexpr uint32_t kMultA = 0x931e8875u;
constexpr uint32_t kInitB = 0x8b51f9ddu;
constexpr uint32_t kMultB = 0x58f38dedu;
constexpr uint32_t kMixL = 0xca01f9ddu;
constexpr uint32_t kMixR = 0x4973f715u;
constexpr uint32_t kXShift = 16u;

inline uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
    value ^= hash_const;
    hash_const *= kMultA;
    value *= hash_const;
    value ^= value >> kXShift;
    return value;
}

inline uint32_t mix(uint32_t x, uint32_t y) {
    uint32_t result = (kMixL * x - kMixR * y);
    result ^= result >> kXShift;
    return result;
}

struct U128 {
    uint64_t high;
    uint64_t low;
};

inline U128 u128(uint64_t high, uint64_t low) { return U128{high, low}; }

inline U128 add128(U128 a, U128 b) {
    U128 result;
    result.low = a.low + b.low;
    result.high = a.high + b.high + (result.low < a.low ? 1ull : 0ull);
    return result;
}

inline void mul64(uint64_t x, uint64_t y, uint64_t& hi, uint64_t& lo) {
    lo = x * y;
    uint64_t x0 = x & 0xffffffffull;
    uint64_t x1 = x >> 32;
    uint64_t y0 = y & 0xffffffffull;
    uint64_t y1 = y >> 32;
    uint64_t w0 = x0 * y0;
    uint64_t t = x1 * y0 + (w0 >> 32);
    uint64_t w1 = t & 0xffffffffull;
    uint64_t w2 = t >> 32;
    w1 += x0 * y1;
    hi = x1 * y1 + w2 + (w1 >> 32);
}

inline U128 mul128(U128 a, U128 b) {
    uint64_t h1 = a.high * b.low + a.low * b.high;
    U128 result;
    mul64(a.low, b.low, result.high, result.low);
    result.high += h1;
    return result;
}

inline uint64_t rotr64(uint64_t value, unsigned rot) {
    rot &= 63u;
    if (rot == 0) {
        return value;
    }
    return (value >> rot) | (value << (64u - rot));
}

constexpr uint64_t kMultHigh = 2549297995355413924ull;
constexpr uint64_t kMultLow = 4865540595714422341ull;

struct Pcg128 {
    U128 state{};
    U128 inc{};
    int has_uint32 = 0;
    uint32_t uinteger = 0;

    void step() {
        state = add128(mul128(state, u128(kMultHigh, kMultLow)), inc);
    }

    void seed(U128 initstate, U128 initseq) {
        state = u128(0, 0);
        inc.high = (initseq.high << 1) | (initseq.low >> 63);
        inc.low = (initseq.low << 1) | 1ull;
        step();
        state = add128(state, initstate);
        step();
        has_uint32 = 0;
        uinteger = 0;
    }

    uint64_t next_u64() {
        step();
        return rotr64(state.high ^ state.low, static_cast<unsigned>(state.high >> 58));
    }

    uint32_t next_u32() {
        if (has_uint32) {
            has_uint32 = 0;
            return uinteger;
        }
        uint64_t next = next_u64();
        has_uint32 = 1;
        uinteger = static_cast<uint32_t>(next >> 32);
        return static_cast<uint32_t>(next & 0xffffffffu);
    }
};

inline uint64_t smear_mask(uint64_t value) {
    value |= value >> 1;
    value |= value >> 2;
    value |= value >> 4;
    value |= value >> 8;
    value |= value >> 16;
    value |= value >> 32;
    return value;
}

inline uint32_t lemire_u32(Pcg128& rng, uint32_t rng_inclusive) {
    const uint32_t rng_excl = rng_inclusive + 1u;
    auto draw = [&](uint32_t& leftover) -> uint64_t {
        uint64_t x = rng.next_u32();
        uint64_t m = x * static_cast<uint64_t>(rng_excl);
        leftover = static_cast<uint32_t>(m & 0xffffffffu);
        return m;
    };
    uint32_t leftover = 0;
    uint64_t m = draw(leftover);
    if (leftover < rng_excl) {
        const uint32_t threshold = (0xffffffffu - rng_inclusive) % rng_excl;
        while (leftover < threshold) {
            m = draw(leftover);
        }
    }
    return static_cast<uint32_t>(m >> 32);
}

// NumPy random_bounded_uint64(bitgen, off, rng, mask=0, use_masked=false).
// Returns an integer in [off, off + rng] inclusive.
inline uint64_t bounded_u64(Pcg128& rng, uint64_t off, uint64_t span) {
    if (span == 0) {
        return off;
    }
    if (span <= 0xffffffffull) {
        if (span == 0xffffffffull) {
            return off + rng.next_u32();
        }
        return off + lemire_u32(rng, static_cast<uint32_t>(span));
    }
    const uint64_t rng_excl = span + 1ull;
    auto draw = [&](uint64_t& leftover, uint64_t& hi) {
        uint64_t x = rng.next_u64();
        uint64_t lo = 0;
        mul64(x, rng_excl, hi, lo);
        leftover = lo;
    };
    uint64_t leftover = 0;
    uint64_t hi = 0;
    draw(leftover, hi);
    if (leftover < rng_excl) {
        const uint64_t threshold = (0xffffffffffffffffull - span) % rng_excl;
        while (leftover < threshold) {
            draw(leftover, hi);
        }
    }
    return off + hi;
}

inline void shuffle_i64(Pcg128& rng, int64_t* data, int64_t n, int64_t first) {
    for (int64_t i = n - 1; i >= first; --i) {
        int64_t j = static_cast<int64_t>(bounded_u64(rng, 0, static_cast<uint64_t>(i)));
        int64_t temp = data[j];
        data[j] = data[i];
        data[i] = temp;
    }
}

}  // namespace detail

class Generator {
public:
    explicit Generator(uint64_t seed) {
        uint32_t pool[4] = {};
        uint32_t entropy[1] = {static_cast<uint32_t>(seed & 0xffffffffu)};
        if (seed > 0xffffffffull) {
            throw std::runtime_error("numpy_rng only seeds from a single uint32, matching the demo seeds");
        }
        mix_entropy(pool, entropy, 1);
        uint32_t words[8] = {};
        uint32_t hash_const = detail::kInitB;
        for (int i = 0; i < 8; ++i) {
            uint32_t data = pool[i & 3];
            data ^= hash_const;
            hash_const *= detail::kMultB;
            data *= hash_const;
            data ^= data >> detail::kXShift;
            words[i] = data;
        }
        auto pack = [&](int index) -> uint64_t {
            return static_cast<uint64_t>(words[index]) |
                   (static_cast<uint64_t>(words[index + 1]) << 32);
        };
        detail::U128 initstate = detail::u128(pack(0), pack(2));
        detail::U128 initseq = detail::u128(pack(4), pack(6));
        rng_.seed(initstate, initseq);
    }

    double random() {
        return static_cast<double>(rng_.next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    float random_f32() {
        return static_cast<float>(rng_.next_u32() >> 8) * (1.0f / 16777216.0f);
    }

    double uniform(double low, double high) { return low + (high - low) * random(); }

    // NumPy Generator.integers(low, high, dtype=int32), high exclusive.
    int32_t integers_i32(int32_t low, int32_t high) {
        if (high <= low) {
            throw std::runtime_error("integers high must be greater than low");
        }
        uint64_t span = static_cast<uint64_t>(high - low) - 1ull;
        return static_cast<int32_t>(static_cast<int64_t>(detail::bounded_u64(rng_, 0, span)) + low);
    }

    // NumPy Generator.choice(pop, size, replace=False) for the Floyd branch
    // used by the traffic demo (population <= 10000).
    std::vector<int64_t> choice_without_replacement(int64_t population, int64_t sample) {
        if (sample < 0 || sample > population) {
            throw std::runtime_error("invalid choice sample");
        }
        if (population > 10000 && sample > population / 50) {
            throw std::runtime_error("choice population is outside the Floyd branch these demos use");
        }
        std::vector<int64_t> idx(static_cast<size_t>(sample));
        uint64_t set_size = static_cast<uint64_t>(1.2 * static_cast<double>(sample));
        uint64_t mask = detail::smear_mask(set_size);
        set_size = mask + 1ull;
        std::vector<uint64_t> hash_set(static_cast<size_t>(set_size), ~uint64_t{0});
        for (int64_t j = population - sample; j < population; ++j) {
            uint64_t val = detail::bounded_u64(rng_, 0, static_cast<uint64_t>(j));
            uint64_t loc = val & mask;
            while (hash_set[loc] != ~uint64_t{0} && hash_set[loc] != val) {
                loc = (loc + 1ull) & mask;
            }
            int64_t out_index = j - population + sample;
            if (hash_set[loc] == ~uint64_t{0}) {
                hash_set[loc] = val;
                idx[static_cast<size_t>(out_index)] = static_cast<int64_t>(val);
            } else {
                loc = static_cast<uint64_t>(j) & mask;
                while (hash_set[loc] != ~uint64_t{0}) {
                    loc = (loc + 1ull) & mask;
                }
                hash_set[loc] = static_cast<uint64_t>(j);
                idx[static_cast<size_t>(out_index)] = j;
            }
        }
        if (sample > 1) {
            detail::shuffle_i64(rng_, idx.data(), sample, 1);
        }
        return idx;
    }

private:
    static void mix_entropy(uint32_t pool[4], const uint32_t* entropy, int entropy_len) {
        uint32_t hash_const = detail::kInitA;
        for (int i = 0; i < 4; ++i) {
            uint32_t value = (i < entropy_len) ? entropy[i] : 0u;
            pool[i] = detail::hashmix(value, hash_const);
        }
        for (int src = 0; src < 4; ++src) {
            for (int dst = 0; dst < 4; ++dst) {
                if (src != dst) {
                    pool[dst] = detail::mix(pool[dst], detail::hashmix(pool[src], hash_const));
                }
            }
        }
        for (int src = 4; src < entropy_len; ++src) {
            for (int dst = 0; dst < 4; ++dst) {
                pool[dst] = detail::mix(pool[dst], detail::hashmix(entropy[src], hash_const));
            }
        }
    }

    detail::Pcg128 rng_{};
};

}  // namespace numpy_rng
