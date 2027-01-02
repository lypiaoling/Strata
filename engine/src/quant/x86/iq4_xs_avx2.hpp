// Shared by the AVX2 quant dots and expert rows. Only the activation bytes change order.
#pragma once

#include "strata/quant/iq4_xs_avx2.hpp"

#include <immintrin.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata::quant::avx2::iq4 {

struct Pair {
    __m256i lo, hi;
};
using Block = Iq4PackedBlock;
static_assert(sizeof(Block) == 256);

inline __m256i load_lo(const Block& block, int k) {
    return _mm256_load_si256((const __m256i*)(block.bytes + 64 * k));
}

inline __m256i load_hi(const Block& block, int k) {
    return _mm256_load_si256((const __m256i*)(block.bytes + 64 * k + 32));
}

// Each half of a YMM holds the same 16 positions of two consecutive 32-value groups.
inline __m256i load_halves(const uint8_t* p) {
    return _mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)p)),
                                   _mm_loadu_si128((const __m128i*)(p + 32)), 1);
}

inline Block pack(const uint8_t* qs) {
    Block b;
    for (int k = 0; k < 4; ++k) {
        const uint8_t* p = qs + 64 * k;
        _mm256_store_si256((__m256i*)(b.bytes + 64 * k), load_halves(p));
        _mm256_store_si256((__m256i*)(b.bytes + 64 * k + 32), load_halves(p + 16));
    }
    return b;
}

inline void pack_token(const void* act, int nb, Block* dst) {
    static_assert(sizeof(block_q8_K) == 292 && offsetof(block_q8_K, qs) == 4);
    const auto* y = (const uint8_t*)act;
    for (int i = 0; i < nb; ++i)
        dst[i] = pack(y + (size_t)i * sizeof(block_q8_K) + offsetof(block_q8_K, qs));
}

// Scratch stays local to the worker on the fallback path. With shared packing,
// each token points straight into the caller's storage.
inline const Block* const* prepare(const void* const* acts, int nt, int nb, const Block* const* prepacked) {
    if (prepacked) return prepacked;
    static thread_local std::vector<Block> buf;
    static thread_local std::vector<const Block*> views;
    const size_t count = (size_t)nt * nb;
    if (buf.size() < count) buf.resize(count);
    views.resize(nt);
    for (int t = 0; t < nt; ++t) {
        auto* dst = buf.data() + (size_t)t * nb;
        pack_token(acts[t], nb, dst);
        views[t] = dst;
    }
    return views.data();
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
inline __m256i products_preabs(__m256i abs_w, __m256i w, __m256i a) {
    return _mm256_maddubs_epi16(abs_w, _mm256_sign_epi8(a, w));
}

inline __m256i products(__m256i w, __m256i a) {
    return products_preabs(_mm256_abs_epi8(w), w, a);
}

inline void accumulate(Pair& sum, const Weights& w, const Pair& a) {
    sum.lo = _mm256_add_epi32(sum.lo, _mm256_madd_epi16(products(w.lo, a.lo), w.scale));
    sum.hi = _mm256_add_epi32(sum.hi, _mm256_madd_epi16(products(w.hi, a.hi), w.scale));
}

// Merge even and odd groups while still in int32. Positions 0..15 give lanes 0..3,
// positions 16..31 give lanes 4..7, exactly as in the unpaired dot.
inline __m256i lanes(__m256i lo, __m256i hi) {
    const __m128i a = _mm_add_epi32(_mm256_castsi256_si128(lo), _mm256_extracti128_si256(lo, 1));
    // Opposite operand order keeps Clang from turning the two adds into a cross-lane permute.
    const __m128i b = _mm_add_epi32(_mm256_extracti128_si256(hi, 1), _mm256_castsi256_si128(hi));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(a), b, 1);
}

// One gate row and one up row share each pair of Q8_K loads. Keep the two
// halves of each dot separate until all four pairs have accumulated in int32.
inline void gate_up_lanes(const uint8_t* gate, const uint8_t* up, const Block& aq, __m256i table,
                          __m256i& gate_lanes, __m256i& up_lanes) {
    const __m256i gs = scales(gate), us = scales(up);
    Pair g = {}, u = {};
    for (int k = 0; k < 4; ++k) {
        const Pair a = {load_lo(aq, k), load_hi(aq, k)};
        accumulate(g, decode(gate, k, table, gs), a);
        // Keep the loads interleaved even after unrolling. Without this compiler
        // barrier Clang does all of gate first and spills the shared activations.
        std::atomic_signal_fence(std::memory_order_acq_rel);
        accumulate(u, decode(up, k, table, us), a);
    }
    gate_lanes = lanes(g.lo, g.hi);
    up_lanes = lanes(u.lo, u.hi);
}

struct GateUpAcc {
    __m256 gate, up;
};

// Leave the final reduction to the caller: the ordinary IQ rows and the
// singleton dot have different float trees.
template <class Prefetch>
inline GateUpAcc gate_up(int nb, const uint8_t* gate, const uint8_t* up, const uint8_t* y,
                         const Block* qs, Prefetch ahead) {
    const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_iq4nl));
    GateUpAcc acc = {};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* gb = gate + (size_t)i * sizeof(block_iq4_xs);
        const uint8_t* ub = up + (size_t)i * sizeof(block_iq4_xs);
        ahead(gb);
        ahead(ub);
        __m256i gl, ul;
        gate_up_lanes(gb, ub, qs[i], table, gl, ul);
        uint16_t dg, du;
        float da;
        std::memcpy(&dg, gb, sizeof dg);
        std::memcpy(&du, ub, sizeof du);
        std::memcpy(&da, y + (size_t)i * sizeof(block_q8_K), sizeof da);
        const __m128i dh = _mm_insert_epi16(_mm_cvtsi32_si128(dg), du, 1);
        const __m128 d = _mm_mul_ps(_mm_cvtph_ps(dh), _mm_set1_ps(da));
        acc.gate = _mm256_fmadd_ps(_mm256_broadcastss_ps(d), _mm256_cvtepi32_ps(gl), acc.gate);
        acc.up = _mm256_fmadd_ps(_mm256_broadcastss_ps(_mm_movehdup_ps(d)), _mm256_cvtepi32_ps(ul), acc.up);
    }
    return acc;
}

}  // namespace strata::quant::avx2::iq4
