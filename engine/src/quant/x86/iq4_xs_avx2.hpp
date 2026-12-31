// Shared by the AVX2 quant dots and expert rows. Only the activation bytes change order.
#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::quant::avx2::iq4 {

struct Pair {
    __m256i lo, hi;
};
struct Block {
    Pair pair[4];
};
static_assert(sizeof(Block) == 256);

// Each half of a YMM holds the same 16 positions of two consecutive 32-value groups.
inline __m256i load_halves(const uint8_t* p) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)p)),
                                   _mm_loadu_si128((const __m128i*)(p + 32)), 1);
}

inline Block pack(const uint8_t* qs) {
    Block b;
    for (int k = 0; k < 4; ++k) {
        const uint8_t* p = qs + 64 * k;
        b.pair[k] = {load_halves(p), load_halves(p + 16)};
    }
    return b;
}

// One scratch buffer per worker, rebuilt even if a token reuses the same address.
// d and bsums stay in the original Q8_K blocks. The 2048-value case uses 2 KiB per token.
inline const Block* prepare(const void* const* acts, int nt, int nb) {
    static_assert(sizeof(block_q8_K) == 292 && offsetof(block_q8_K, qs) == 4);
    static thread_local std::vector<Block> buf;
    const size_t count = (size_t)nt * nb;
    if (buf.size() < count) buf.resize(count);
    for (int t = 0; t < nt; ++t) {
        const auto* y = (const uint8_t*)acts[t];
        for (int i = 0; i < nb; ++i)
            buf[(size_t)t * nb + i] = pack(y + (size_t)i * sizeof(block_q8_K) + offsetof(block_q8_K, qs));
    }
    return buf.data();
}

// Keep even scales in the low 128 bits, odd scales in the high 128 bits. One lane-local
// shuffle per pair then supplies both signed int16 scales to both nibble products.
inline __m256i scales(const uint8_t* w) {
    uint32_t l;
    uint16_t h;
    std::memcpy(&l, w + 4, sizeof l);
    std::memcpy(&h, w + 2, sizeof h);
    const __m256i lo = _mm256_srlv_epi32(_mm256_set1_epi32((int)l), _mm256_setr_epi32(0, 8, 16, 24, 4, 12, 20, 28));
    const __m256i hi = _mm256_srlv_epi32(_mm256_set1_epi32(h), _mm256_setr_epi32(0, 4, 8, 12, 2, 6, 10, 14));
    const __m256i ls = _mm256_or_si256(_mm256_and_si256(lo, _mm256_set1_epi32(15)),
                                       _mm256_slli_epi32(_mm256_and_si256(hi, _mm256_set1_epi32(3)), 4));
    // Duplicate before subtracting so sign extension cannot affect the other word.
    const __m256i twice = _mm256_or_si256(ls, _mm256_slli_epi32(ls, 16));
    return _mm256_sub_epi16(twice, _mm256_set1_epi16(32));
}

struct Weights {
    __m256i lo, hi, scale;
};

inline Weights decode(const uint8_t* w, int k, __m256i table, __m256i sc) {
    const __m256i q = _mm256_loadu_si256((const __m256i*)(w + 8 + 32 * k));
    const __m256i mask = _mm256_set1_epi8(15);
    return {_mm256_shuffle_epi8(table, _mm256_and_si256(q, mask)),
            _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(q, 4), mask)),
            _mm256_shuffle_epi8(sc, _mm256_set1_epi32(0x03020100 + k * 0x04040404))};
}

// Keep the sign on the activation, including the original int8 wrap at -128.
inline __m256i products(__m256i w, __m256i a) {
    return _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(a, w));
}

// Merge even and odd groups while still in int32. Positions 0..15 give lanes 0..3,
// positions 16..31 give lanes 4..7, exactly as in the unpaired dot.
inline __m256i lanes(__m256i lo, __m256i hi) {
    const __m128i a = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
    // Opposite operand order keeps Clang from turning the two adds into a cross-lane permute.
    const __m128i b = _mm_add_epi32(_mm256_extracti128_si256(hi, 1), _mm256_castsi256_si128(hi));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
}

}  // namespace strata::quant::avx2::iq4
