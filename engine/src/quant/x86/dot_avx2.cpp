// src/quant/x86/dot_avx2.cpp - the AVX2 tier of the quant layer's dot kernels.
//
// What is here: the registration table of the Avx2 contract (the plain kernels `avx2::dot_<N>` come from x86_dots.inc, which is included below
// and is also each optimised kernel's bit oracle) and Strata's optimised kernels
//
//     dot_{q8_0_q8_0, q4_K_q8_K, q5_K_q8_K, q6_K_q8_K, iq3_xxs_q8_K, iq3_s_q8_K, iq4_xs_q8_K}_opt   one weight row x one activation row
//     dot_{q8_0_q8_0, q2_K_q8_K, q3_K_q8_K, q4_K_q8_K, q6_K_q8_K, iq3_xxs_q8_K, iq3_s_q8_K, iq4_xs_q8_K}_x4_avx2   four weight rows x one activation row
//     dot_{iq3_s_q8_K, q4_K_q8_K}_mt_avx2                                                              multi-token shared-decode row range
//
// All of them compute the same bits as the plain kernel of the same name.  What was measured on the plain kernels (probe_*.cpp / model_*.cpp in
// tests/clean_p2) and is reproduced here:
//   * The integer part of a block is exact and lands in 8 int32 lanes: lane l holds the products of elements 4l .. 4l+3 of every 32-element group
//     (Q6_K adds its bias term, -32 * scale * bsums, to lane t / 2 for sub-block t; Q4_K keeps 4 min lanes (sub-block pairs), Q5_K one min sum).
//   * The float part per block is acc[l] = fma(D, float(lane l), acc[l]) with D = float(d_w) * d_a (IQ3_XXS: times 0.25), blocks in order.
//   * Q5_K keeps its single min sum in a scalar float updated by ordinary C arithmetic (accm + dm * mtot), which the compiler fuses or not exactly as it
//     does in the plain kernel of the same translation unit (GCC / Clang fuse, MSVC does not): bit identity holds under either.
//   * The 8 float lanes are added as ((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7)); Q4_K / Q5_K subtract their min part (4 lanes added as
//     (m0 + m2) + (m1 + m3), or one float) from that sum.
//   * Where a kernel moves the sign of a weight (or of a grid sign) onto the activation with the usual abs / sign trick, an activation of -128
//     wraps; that is part of the bits and is kept (Q8_0, IQ4_XS, IQ3_XXS).  Q6_K / Q4_K / Q5_K weights are unsigned and have no such effect.
// The float chain acc = fma(D, lanes, acc) is sequential per row (it is the contract); the integer work of a block does not depend on it, so the
// blocks' integer parts overlap in the out-of-order core.
// Compiled with AVX2 + FMA + F16C only (no EVEX / ZMM instruction), MSVC-compatible intrinsics only.
#include "tier_common.hpp"
#include "iq4_xs_avx2.hpp"

#include "../generic.hpp"
#include "../registry.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/iq4_xs_avx2.hpp"

#include <atomic>
#include <cstddef>

#if defined(__GNUC__) || defined(__clang__)
#define D2_UNROLL4 _Pragma("GCC unroll 4")
#define D2_UNROLL8 _Pragma("GCC unroll 8")
#else
#define D2_UNROLL4
#define D2_UNROLL8
#endif

namespace strata::quant {
namespace avx2 {

#include "x86_helpers.inc"
#include "x86_dots.inc"

namespace d2_ {

// ---- small helpers ---------------------------------------------------------------------------------------------------------------------------

// ((v0 + v4) + (v2 + v6)) + ((v1 + v5) + (v3 + v7)): the lane order of the Avx2 contract
inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));   // (v0+v4, v1+v5, v2+v6, v3+v7)
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));                                    // (a0+a2, a1+a3, ..)
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}
// (m0 + m2) + (m1 + m3)
inline float tree4(__m128 a) {
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline float ldf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }
inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

// u8 x s8 products of 32 bytes -> int16 pair sums -> (times 16 x int16 scales) int32 lanes of 4 products
inline __m256i madd_group(__m256i u8, __m256i s8, __m256i scale16) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16); }

// a block's float accumulation step: acc += D * float(lanes), fused
inline __m256 acc_step(__m256 acc, float D, __m256i lanes) { return _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(lanes), acc); }

#ifndef D2_NO_PREFETCH
inline void prefetch2(const uint8_t* p) {
    _mm_prefetch((const char*)p, _MM_HINT_T0);
    _mm_prefetch((const char*)p + 64, _MM_HINT_T0);
}
#else
inline void prefetch2(const uint8_t*) {}
#endif

// Q4_K / Q5_K: return the eight min bytes and expand the scales to eight words.
inline __m128i unpack_scales_mins(const uint8_t* s12, __m128i& sc16) {
    const uint32_t u0 = ld32(s12), u1 = ld32(s12 + 4), u2 = ld32(s12 + 8);
    const uint32_t sc_lo = u0 & 0x3f3f3f3fu;
    const uint32_t m_lo = u1 & 0x3f3f3f3fu;
    const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
    const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
    sc16 = _mm_cvtepu8_epi16(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
    return _mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32)));
}

inline __m256i unpack_scales_mins_reg(const uint8_t* s12, __m128i& sc16) {
    return _mm256_cvtepu8_epi32(unpack_scales_mins(s12, sc16));
}

template <int J>
inline __m256i bcast_i16_lane(__m128i v) {
    if constexpr (J == 0) return _mm256_broadcastw_epi16(v);
    else return _mm256_broadcastw_epi16(_mm_bsrli_si128(v, 2 * J));
}

// the min products of a block: lane j = m_j * B_j with B_j = bsums[2j] + bsums[2j+1] added as 16-bit integers (8 x int32)
inline __m256i min_products(__m256i m32, const uint8_t* bsums) {
    const __m256i bs = ld256(bsums);
    return _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), m32);   // the high half of each pair is multiplied by 0
}
// Q4_K: the four min lanes m_{2k} B_{2k} + m_{2k+1} B_{2k+1} sit in the even lanes (the odd lanes hold unused values)
inline __m256i min_lanes4(__m256i mm, const uint8_t* bsums) {
    const __m256i p = min_products(mm, bsums);
    return _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
}
// (k0 + k2) + (k1 + k3) of the four min lanes held in the even lanes of v
inline float tree4_even(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));   // lanes 0+4, 1+5, 2+6, 3+7
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehl_ps(a, a)));                              // (0+4) + (2+6)
}

// ============================================================================================================================================
// Q8_0 x Q8_0 : 34-byte blocks of 32 elements
// ============================================================================================================================================
inline __m256i q8_0_lanes(const uint8_t* w, const uint8_t* y) {
    const __m256i x = ld256(w + 2);
    const __m256i ax = _mm256_sign_epi8(x, x);                   // |x| (128 for -128, read as unsigned)
    const __m256i sy = _mm256_sign_epi8(ld256(y + 2), x);        // y with the sign of x (a y of -128 under a negative x wraps)
    return _mm256_madd_epi16(_mm256_maddubs_epi16(ax, sy), _mm256_set1_epi16(1));
}

// ============================================================================================================================================
// Q4_K / Q5_K x Q8_K : 144 / 176-byte blocks of 256 elements; activation block 292 bytes (d float, qs[256], bsums[16] int16)
// ============================================================================================================================================
// Unpack a pair of 32-value groups once for the entire token tile. With many
// tokens keep only one integer vector per token live across pairs.
template <int G, int NT>
inline void q4_pair(const uint8_t* wq, __m128i sc16, const uint8_t* const* y, size_t yoff,
                    __m256i (&s0)[NT], __m256i (&s1)[NT]) {
    const __m256i lowmask = _mm256_set1_epi8(15);
    const __m256i q = ld256(wq + 32 * G);
    const __m256i lo = _mm256_and_si256(q, lowmask);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
    const __m256i sl = bcast_i16_lane<2 * G>(sc16);
    const __m256i sh = bcast_i16_lane<2 * G + 1>(sc16);
    for (int t = 0; t < NT; ++t) {
        const uint8_t* aq = y[t] + yoff + 4 + 64 * G;
        const __m256i p0 = madd_group(lo, ld256(aq), sl);
        const __m256i p1 = madd_group(hi, ld256(aq + 32), sh);
        if constexpr (NT <= 2) {
            s0[t] = _mm256_add_epi32(s0[t], p0);
            s1[t] = _mm256_add_epi32(s1[t], p1);
        } else {
            s0[t] = _mm256_add_epi32(s0[t], _mm256_add_epi32(p0, p1));
        }
    }
}

// the fifth bit of sub-block J: bit J of qh[l] for element l of the 32-group, moved to bit 4
template <int J>
inline __m256i q5_bit(__m256i qh) {
    const __m256i sh = (J <= 4) ? _mm256_slli_epi16(qh, 4 - (J <= 4 ? J : 4)) : _mm256_srli_epi16(qh, (J > 4 ? J : 4) - 4);
    return _mm256_and_si256(sh, _mm256_set1_epi8(0x10));
}

template <int G>
inline void q5_pair(const uint8_t* wq, __m256i qh, __m128i sc16, const uint8_t* aq, __m256i& s0, __m256i& s1) {
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i q = ld256(wq + 32 * G);
    const __m256i lo = _mm256_or_si256(_mm256_and_si256(q, lowmask), q5_bit<2 * G>(qh));
    const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask), q5_bit<2 * G + 1>(qh));
    s0 = _mm256_add_epi32(s0, madd_group(lo, ld256(aq + 64 * G), bcast_i16_lane<2 * G>(sc16)));
    s1 = _mm256_add_epi32(s1, madd_group(hi, ld256(aq + 64 * G + 32), bcast_i16_lane<2 * G + 1>(sc16)));
}

inline __m256i q5_K_lanes(const uint8_t* qh_p, const uint8_t* wq, __m128i sc16, const uint8_t* aq) {
    const __m256i qh = ld256(qh_p);
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    q5_pair<0>(wq, qh, sc16, aq, s0, s1);
    q5_pair<1>(wq, qh, sc16, aq, s0, s1);
    q5_pair<2>(wq, qh, sc16, aq, s0, s1);
    q5_pair<3>(wq, qh, sc16, aq, s0, s1);
    return _mm256_add_epi32(s0, s1);
}

// ============================================================================================================================================
// Q6_K x Q8_K : 210-byte blocks: ql[128], qh[64], scales[16] int8, d half
// ============================================================================================================================================
inline __m256i q6_K_lanes(const uint8_t* xb, const uint8_t* yb) {
    const uint8_t* ql = xb;
    const uint8_t* qh = xb + 128;
    alignas(32) int16_t sc16[16];
    const __m256i sc16v = _mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i*)(xb + 192)));
    _mm256_store_si256((__m256i*)sc16, sc16v);
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    const __m256i hmask = _mm256_set1_epi8(0x30);
    // scale pair (sc[s0], sc[s0+1]) broadcast as 32 bits, then word 0 to the low lane and word 1 to the high lane
    const __m256i pick = _mm256_set_epi8(3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0);
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL4
    for (int h = 0; h < 2; ++h) {
        const __m256i a = ld256(ql + 64 * h);          // low nibbles: group 0, high nibbles: group 2
        const __m256i b = ld256(ql + 64 * h + 32);     // low nibbles: group 1, high nibbles: group 3
        const __m256i hb = ld256(qh + 32 * h);         // two high bits for each of the four groups
        const __m256i q0 = _mm256_or_si256(_mm256_and_si256(a, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 4), hmask));
        const __m256i q1 = _mm256_or_si256(_mm256_and_si256(b, lowmask), _mm256_and_si256(_mm256_slli_epi16(hb, 2), hmask));
        const __m256i q2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), lowmask), _mm256_and_si256(hb, hmask));
        const __m256i q3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(b, 4), lowmask), _mm256_and_si256(_mm256_srli_epi16(hb, 2), hmask));
        const uint8_t* aq = yb + 4 + 128 * h;
        int32_t pr[4];
        std::memcpy(&pr[0], &sc16[8 * h + 0], 4);
        std::memcpy(&pr[1], &sc16[8 * h + 2], 4);
        std::memcpy(&pr[2], &sc16[8 * h + 4], 4);
        std::memcpy(&pr[3], &sc16[8 * h + 6], 4);
        s0 = _mm256_add_epi32(s0, madd_group(q0, ld256(aq), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[0]), pick)));
        s1 = _mm256_add_epi32(s1, madd_group(q1, ld256(aq + 32), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[1]), pick)));
        s0 = _mm256_add_epi32(s0, madd_group(q2, ld256(aq + 64), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[2]), pick)));
        s1 = _mm256_add_epi32(s1, madd_group(q3, ld256(aq + 96), _mm256_shuffle_epi8(_mm256_set1_epi32(pr[3]), pick)));
    }
    // bias: -32 * sum over sub-block pairs of scale_t * bsums_t, lane t / 2
    const __m256i bias = _mm256_madd_epi16(ld256(yb + 260), sc16v);
    return _mm256_sub_epi32(_mm256_add_epi32(s0, s1), _mm256_slli_epi32(bias, 5));
}

// ============================================================================================================================================
// IQ4_XS x Q8_K : 136-byte blocks: d half, scales_h u16, scales_l[4], qs[128]
// ============================================================================================================================================
inline __m256i iq4_xs_lanes(const uint8_t* xb, const iq4::Block& aq) {
    const __m256i table = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kvalues_iq4nl));
    const __m256i sc = iq4::scales(xb);
    iq4::Pair sum = {};
    D2_UNROLL4
    for (int k = 0; k < 4; ++k)
        iq4::accumulate(sum, iq4::decode(xb, k, table, sc), aq.pair[k]);
    return iq4::lanes(sum.lo, sum.hi);
}

struct Iq4Act {
    const uint8_t* y;
    const iq4::Block* qs;
};

GateUp iq4_xs_gu(int n, const uint8_t* gate, const uint8_t* up, const void* a) {
    const auto* act = (const Iq4Act*)a;
    const auto acc = iq4::gate_up(n / QK_K, gate, up, act->y, act->qs,
                                  [](const uint8_t* b) { prefetch2(b + 3 * sizeof(block_iq4_xs)); });
    return {tree8(acc.gate), tree8(acc.up)};
}

// The row-range caller prepares qs once. A standalone DotFn or DotX4Fn only
// has a standard Q8_K row, so form the pairs on load, once per block for all R rows.
template <int R, bool Packed>
inline void iq4_xs_dot(int n, float* out, const uint8_t* w0, size_t row_bytes, const void* a) {
    const auto* act = (const Iq4Act*)a;
    const uint8_t* y = Packed ? act->y : (const uint8_t*)a;
    const int nb = n / QK_K;
    __m256 acc[R] = {};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * sizeof(block_q8_K);
        const float da = ldf(yb);
        iq4::Block tmp;
        const iq4::Block* aq;
        if constexpr (Packed) {
            aq = act->qs + i;
        } else {
            tmp = iq4::pack(yb + offsetof(block_q8_K, qs));
            aq = &tmp;
        }
        D2_UNROLL4
        for (int r = 0; r < R; ++r) {
            const uint8_t* xb = w0 + r * row_bytes + (size_t)i * sizeof(block_iq4_xs);
            prefetch2(xb + (R == 1 ? 3 : 2) * sizeof(block_iq4_xs));
            acc[r] = acc_step(acc[r], h2f(ld16(xb)) * da, iq4_xs_lanes(xb, *aq));
        }
    }
    for (int r = 0; r < R; ++r) out[r] = tree8(acc[r]);
}

}  // namespace d2_

// ============================================================================================================================================
// the kernels
// ============================================================================================================================================
void dot_q8_0_q8_0_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 32;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 34;
        const uint8_t* yb = y + (size_t)i * 34;
        const float D = h2f(d2_::ld16(xb)) * h2f(d2_::ld16(yb));
        acc = d2_::acc_step(acc, D, d2_::q8_0_lanes(xb, yb));
    }
    *s = d2_::tree8(acc);
}

void dot_q8_0_q8_0_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 32;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 34;
        const float dy = h2f(d2_::ld16(yb));
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xb = w0 + r * row_bytes + (size_t)i * 34;
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * dy, d2_::q8_0_lanes(xb, yb));
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

namespace d2_ {
// The main integer lanes are identical for one row, x4 and multi-token rows.
template <int NT>
inline void q4_K_lanes(const uint8_t* xb, __m128i sc16, const uint8_t* const* y, size_t yoff, __m256i (&s0)[NT]) {
    __m256i s1[NT] = {};
    q4_pair<0>(xb + 16, sc16, y, yoff, s0, s1);
    q4_pair<1>(xb + 16, sc16, y, yoff, s0, s1);
    q4_pair<2>(xb + 16, sc16, y, yoff, s0, s1);
    q4_pair<3>(xb + 16, sc16, y, yoff, s0, s1);
    if constexpr (NT <= 2)
        for (int t = 0; t < NT; ++t) s0[t] = _mm256_add_epi32(s0[t], s1[t]);
}

// B[j] = bsums[2*j] + bsums[2*j+1], with the same int16 wrap as min_products.
inline __m128i q4_K_bsums(const uint8_t* yb) {
    const uint8_t* p = yb + offsetof(block_q8_K, bsums);
    return _mm_hadd_epi16(_mm_loadu_si128((const __m128i*)p), _mm_loadu_si128((const __m128i*)(p + 16)));
}

template <bool Unrolled = false>
inline void q4_K_one_block(const uint8_t* xb, const uint8_t* yb, __m128i sums, __m256& acc, __m128& accm) {
    // Convert dw and dm together. Finish the min step before the nibble decode
    // so neither the min vector nor the bsums need a register across all four pairs.
    const __m128 d = _mm_mul_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((int)ld32(xb))), _mm_set1_ps(ldf(yb)));
    __m128i sc16;
    const __m128i m = _mm_cvtepu8_epi16(unpack_scales_mins(xb + 4, sc16));
#ifndef D2_NO_MIN
    const __m128i mins = _mm_madd_epi16(m, sums);  // old even lanes 0,2,4,6 in order
    accm = _mm_fmadd_ps(_mm_shuffle_ps(d, d, _MM_SHUFFLE(1, 1, 1, 1)), _mm_cvtepi32_ps(mins), accm);
#endif
    // Compiler barriers only: keep the loads of the unrolled blocks in short
    // groups. Otherwise Clang schedules both decodes together and spills YMMs.
    if constexpr (Unrolled) std::atomic_signal_fence(std::memory_order_acq_rel);
    __m256i lanes[1] = {};
    q4_K_lanes(xb, sc16, &yb, 0, lanes);
    acc = _mm256_fmadd_ps(_mm256_broadcastss_ps(d), _mm256_cvtepi32_ps(lanes[0]), acc);
}

// n_ff = 512: both sets of eight sums fit in registers for the whole range.
inline void q4_K_rows_2(const uint8_t* w, size_t row_bytes, const uint8_t* y,
                        float* out, int r0, int r1, float scale) {
    const uint8_t* y1 = y + sizeof(block_q8_K);
    const __m128i b0 = q4_K_bsums(y), b1 = q4_K_bsums(y1);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t)r * row_bytes;
        prefetch2(row + 3 * sizeof(block_q4_K));
        prefetch2(row + 4 * sizeof(block_q4_K));
        __m256 acc = _mm256_setzero_ps();
        __m128 accm = _mm_setzero_ps();
        q4_K_one_block<true>(row, y, b0, acc, accm);
        std::atomic_signal_fence(std::memory_order_acq_rel);
        q4_K_one_block<true>(row + sizeof(block_q4_K), y1, b1, acc, accm);
        out[r] = (tree8(acc) - tree4(accm)) * scale;
    }
}

inline void q4_K_one_rows(int nb, const uint8_t* w, size_t row_bytes, const uint8_t* y,
                          float* out, int r0, int r1, float scale) {
    if (r0 >= r1) return;
    if (nb == 2) return q4_K_rows_2(w, row_bytes, y, out, r0, r1, scale);
    struct Sums { __m128i b; };
    static thread_local std::vector<Sums> sums;
    if ((int)sums.size() < nb) sums.resize(nb);
    for (int i = 0; i < nb; ++i) sums[i].b = q4_K_bsums(y + (size_t)i * sizeof(block_q8_K));
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t)r * row_bytes;
        __m256 acc = _mm256_setzero_ps();
        __m128 accm = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = row + (size_t)i * sizeof(block_q4_K);
            prefetch2(xb + 3 * sizeof(block_q4_K));
            q4_K_one_block(xb, y + (size_t)i * sizeof(block_q8_K), sums[i].b, acc, accm);
        }
        out[r] = (tree8(acc) - tree4(accm)) * scale;
    }
}

template <int NT>
inline void q4_K_block(const uint8_t* xb, const uint8_t* const* y, size_t yoff, __m256* acc, __m256* accm) {
    __m128i sc16;
    const __m256i m = unpack_scales_mins_reg(xb + 4, sc16);
    __m256i s0[NT] = {};
    q4_K_lanes(xb, sc16, y, yoff, s0);
    const float dw = h2f(ld16(xb)), dm = h2f(ld16(xb + 2));
    for (int t = 0; t < NT; ++t) {
        const uint8_t* yb = y[t] + yoff;
        const float da = ldf(yb);
        acc[t] = acc_step(acc[t], dw * da, s0[t]);
#ifndef D2_NO_MIN
        accm[t] = acc_step(accm[t], dm * da, min_lanes4(m, yb + offsetof(block_q8_K, bsums)));
#endif
    }
}

template <int NT>
void q4_K_mt_rows(int nb, const uint8_t* w, size_t row_bytes, const void* const* acts,
                  float* const* out, int r0, int r1, float scale) {
    const uint8_t* y[NT];
    for (int t = 0; t < NT; ++t) y[t] = (const uint8_t*)acts[t];
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t)r * row_bytes;
        __m256 acc[NT] = {}, accm[NT] = {};
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = row + (size_t)i * sizeof(block_q4_K);
            prefetch2(xb + 3 * sizeof(block_q4_K));
            q4_K_block<NT>(xb, y, (size_t)i * sizeof(block_q8_K), acc, accm);
        }
        for (int t = 0; t < NT; ++t) out[t][r] = (tree8(acc[t]) - tree4_even(accm[t])) * scale;
    }
}
}  // namespace d2_

void dot_q4_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / QK_K;
    __m256 acc = _mm256_setzero_ps();
    __m128 accm = _mm_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * sizeof(block_q4_K);
        const uint8_t* yb = y + (size_t)i * sizeof(block_q8_K);
        d2_::prefetch2(xb + 3 * sizeof(block_q4_K));
        d2_::q4_K_one_block(xb, yb, d2_::q4_K_bsums(yb), acc, accm);
    }
    *s = d2_::tree8(acc) - d2_::tree4(accm);
}

void dot_q4_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / QK_K;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256 accm[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * sizeof(block_q8_K);
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xb = w0 + r * row_bytes + (size_t)i * sizeof(block_q4_K);
            d2_::prefetch2(xb + 2 * sizeof(block_q4_K));
            d2_::q4_K_block<1>(xb, &yb, 0, &acc[r], &accm[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]) - d2_::tree4_even(accm[r]);
}

void dot_q4_K_q8_K_mt_avx2(int n, const void* w_base, size_t row_bytes, const void* const* acts, int nt,
                           float* const* out, int r0, int r1, float scale) {
    const auto* w = (const uint8_t*)w_base;
    const int nb = n / QK_K;
    while (nt >= 8) {
        d2_::q4_K_mt_rows<8>(nb, w, row_bytes, acts, out, r0, r1, scale);
        acts += 8;
        out += 8;
        nt -= 8;
    }
    switch (nt) {
        case 1: d2_::q4_K_one_rows(nb, w, row_bytes, (const uint8_t*)acts[0], out[0], r0, r1, scale); break;
        case 2: d2_::q4_K_mt_rows<2>(nb, w, row_bytes, acts, out, r0, r1, scale); break;
        case 3: d2_::q4_K_mt_rows<3>(nb, w, row_bytes, acts, out, r0, r1, scale); break;
        case 4: d2_::q4_K_mt_rows<4>(nb, w, row_bytes, acts, out, r0, r1, scale); break;
        case 5: d2_::q4_K_mt_rows<5>(nb, w, row_bytes, acts, out, r0, r1, scale); break;
        case 6: d2_::q4_K_mt_rows<6>(nb, w, row_bytes, acts, out, r0, r1, scale); break;
        case 7: d2_::q4_K_mt_rows<7>(nb, w, row_bytes, acts, out, r0, r1, scale); break;
    }
}

void dot_q5_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    float accm = 0.0f;
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 176;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 176);
        const float da = d2_::ldf(yb);
        __m128i sc16;
        const __m256i m = d2_::unpack_scales_mins_reg(xb + 4, sc16);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * da, d2_::q5_K_lanes(xb + 16, xb + 48, sc16, yb + 4));
        // the min part of Q5_K is one integer per block: sum_j m_j * (bsums[2j] + bsums[2j+1])
        const __m256i p = d2_::min_products(m, yb + 260);
        const __m128i v4 = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
        const __m128i v2 = _mm_add_epi32(v4, _mm_shuffle_epi32(v4, 0x4e));
        const int mtot = _mm_cvtsi128_si32(_mm_add_epi32(v2, _mm_shuffle_epi32(v2, 0xb1)));
        // plain C arithmetic on purpose: the plain kernel's scalar tail contracts into an fma exactly where the translation unit's flags allow it
        // (GCC / Clang here, not MSVC), and this must follow the same flags
        const float dm = h2f(d2_::ld16(xb + 2)) * da;
        accm = accm + dm * (float)mtot;
    }
    *s = d2_::tree8(acc) - accm;
}

void dot_q6_K_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 210;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 210);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb + 208)) * d2_::ldf(yb), d2_::q6_K_lanes(xb, yb));
    }
    *s = d2_::tree8(acc);
}

void dot_q6_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        const float da = d2_::ldf(yb);
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xb = w0 + r * row_bytes + (size_t)i * 210;
            d2_::prefetch2(xb + 2 * 210);
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb + 208)) * da, d2_::q6_K_lanes(xb, yb));
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

void dot_iq4_xs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    d2_::iq4_xs_dot<1, false>(n, s, (const uint8_t*)vx, 0, vy);
}

void dot_iq4_xs_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    d2_::iq4_xs_dot<4, false>(n, out, (const uint8_t*)w_base, row_bytes, a);
}

RowDots prepare_iq4_xs(int n, const void* const* acts, int nt, bool x4) {
    const int nb = n / QK_K;
    const iq4::Block* qs = iq4::prepare(acts, nt, nb);
    static thread_local std::vector<d2_::Iq4Act> views;
    static thread_local std::vector<const void*> inputs;
    views.resize(nt);
    inputs.resize(nt);
    for (int t = 0; t < nt; ++t) {
        views[t] = {(const uint8_t*)acts[t], qs + (size_t)t * nb};
        inputs[t] = &views[t];
    }
    const DotFn one = [](int n, float* s, const void* w, const void* a) {
        d2_::iq4_xs_dot<1, true>(n, s, (const uint8_t*)w, 0, a);
    };
    const DotX4Fn four = [](int n, float* s, const void* w, size_t rb, const void* a) {
        d2_::iq4_xs_dot<4, true>(n, s, (const uint8_t*)w, rb, a);
    };
    return {one, x4 ? four : nullptr, inputs.data(), nt == 1 ? d2_::iq4_xs_gu : nullptr};
}

namespace d2_ {

// 4-bit odd scale table (2*s + 1 for s in 0..15): memory-broadcast vpbroadcastw avoids 2 Port-5 uops (vmovd + vpbroadcastw) per group.
alignas(32) static const int16_t k_iq3_scales[16] = {
    1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31
};

// Hardware vpgatherdd is fast on Intel 12th-14th gen+ (Alder/Raptor/Meteor/Arrow Lake, which all report AVX-VNNI and are immune to Downfall/GDS)
// and slower than GPR loads on AMD Zen 2/3/4 or Downfall-mitigated Skylake-Rocket Lake.  STRATA_IQ3S_GATHER=0|1 overrides.
inline bool iq3_use_gather() noexcept {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_IQ3S_GATHER");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
        return caps().avx_vnni;
    }();
    return on;
}

inline __m256i iq3_xxs_lanes(const uint8_t* xb, const uint8_t* aq, bool use_gather) {
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL8
    for (int g = 0; g < 8; ++g) {
        const uint32_t wg = ld32(xb + 66 + 4 * g);
        const uint8_t* ip = xb + 2 + 8 * g;   // 8 grid points of 4 values (value k of a point in byte k of the 32-bit table entry)
        __m256i grid;
        if (use_gather) {
            const __m256i idx = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)ip));
            grid = _mm256_i32gather_epi32((const int*)iq3xxs_grid, idx, 4);
        } else {
            const __m128i g0 = _mm_set_epi32((int)iq3xxs_grid[ip[3]], (int)iq3xxs_grid[ip[2]], (int)iq3xxs_grid[ip[1]], (int)iq3xxs_grid[ip[0]]);
            const __m128i g1 = _mm_set_epi32((int)iq3xxs_grid[ip[7]], (int)iq3xxs_grid[ip[6]], (int)iq3xxs_grid[ip[5]], (int)iq3xxs_grid[ip[4]]);
            grid = _mm256_set_m128i(g1, g0);
        }
        // the signs of the four runs of 8 elements: ksigns64 spreads a sign byte to 8 bytes of 00 / ff
        const __m256i neg = _mm256_set_epi64x((long long)ksigns64[(wg >> 21) & 127], (long long)ksigns64[(wg >> 14) & 127],
                                              (long long)ksigns64[(wg >> 7) & 127], (long long)ksigns64[wg & 127]);
        const __m256i sy = _mm256_sub_epi8(_mm256_xor_si256(ld256(aq + 32 * g), neg), neg);   // -y where neg (a y of -128 wraps)
        const __m256i t = madd_group(grid, sy, _mm256_set1_epi16(k_iq3_scales[wg >> 28]));
        if (g & 1) s1 = _mm256_add_epi32(s1, t); else s0 = _mm256_add_epi32(s0, t);
    }
    return _mm256_add_epi32(s0, s1);
}

// ============================================================================================================================================
// IQ3_S x Q8_K : 110-byte blocks: d half (0), qs[64] (2), qh[8] (66), signs[32] (74), scales[4] (106)
// Eliminates the 32-byte store -> 4-byte load forwarding stall (`union index_t`) in x86_dots.inc::dot_iq3_s_q8_K.
// Bit-exact against avx2::dot_iq3_s_q8_K for all inputs (including -128 activation wrap).
// ============================================================================================================================================
inline __m256i iq3_s_sign_mask(const uint8_t* signs4, __m256i mask1, __m256i mask2) {
    const __m256i aux = _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32((int)ld32(signs4)), mask1), mask2);
    return _mm256_cmpeq_epi8(aux, mask2);
}

inline __m256i iq3_s_grid_gpr64(const uint8_t* qs, uint32_t qh_byte) {
    const uint32_t h0 = (qh_byte << 8) & 256u;
    const uint32_t h1 = (qh_byte << 7) & 256u;
    const uint32_t h2 = (qh_byte << 6) & 256u;
    const uint32_t h3 = (qh_byte << 5) & 256u;
    const uint32_t h4 = (qh_byte << 4) & 256u;
    const uint32_t h5 = (qh_byte << 3) & 256u;
    const uint32_t h6 = (qh_byte << 2) & 256u;
    const uint32_t h7 = (qh_byte << 1) & 256u;
    const uint64_t g01 = (uint64_t)iq3s_grid[qs[0] | h0] | ((uint64_t)iq3s_grid[qs[1] | h1] << 32);
    const uint64_t g23 = (uint64_t)iq3s_grid[qs[2] | h2] | ((uint64_t)iq3s_grid[qs[3] | h3] << 32);
    const uint64_t g45 = (uint64_t)iq3s_grid[qs[4] | h4] | ((uint64_t)iq3s_grid[qs[5] | h5] << 32);
    const uint64_t g67 = (uint64_t)iq3s_grid[qs[6] | h6] | ((uint64_t)iq3s_grid[qs[7] | h7] << 32);
    return _mm256_set_epi64x((long long)g67, (long long)g45, (long long)g23, (long long)g01);
}

inline __m256i iq3_s_lanes_gpr64(const uint8_t* xb, const uint8_t* aq, __m256i mask1, __m256i mask2) {
    const uint8_t* qs = xb + 2;
    const uint8_t* qh = xb + 66;
    const uint8_t* signs = xb + 74;
    const uint8_t* scales = xb + 106;
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    D2_UNROLL4
    for (int g = 0; g < 4; ++g) {
        const uint8_t sc = scales[g];
        const __m256i q2_0 = iq3_s_grid_gpr64(qs + 16 * g, qh[2 * g]);
        const __m256i q2_1 = iq3_s_grid_gpr64(qs + 16 * g + 8, qh[2 * g + 1]);
        const __m256i neg0 = iq3_s_sign_mask(signs + 8 * g, mask1, mask2);
        const __m256i neg1 = iq3_s_sign_mask(signs + 8 * g + 4, mask1, mask2);
        const __m256i q8s_0 = _mm256_sub_epi8(_mm256_xor_si256(neg0, ld256(aq + 64 * g)), neg0);
        const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(neg1, ld256(aq + 64 * g + 32)), neg1);
        s0 = _mm256_add_epi32(s0, madd_group(q2_0, q8s_0, _mm256_set1_epi16(k_iq3_scales[sc & 0xf])));
        s1 = _mm256_add_epi32(s1, madd_group(q2_1, q8s_1, _mm256_set1_epi16(k_iq3_scales[sc >> 4])));
    }
    return _mm256_add_epi32(s0, s1);
}

inline __m256i iq3_s_lanes_gather(const uint8_t* xb, const uint8_t* aq,
                                  __m256i mask1, __m256i mask2,
                                  __m256i idx_shift, __m256i idx_mask) {
    const uint8_t* qs = xb + 2;
    const uint8_t* signs = xb + 74;
    const uint8_t* scales = xb + 106;
    __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
    for (int half = 0; half < 2; ++half) {
        __m256i qhv = _mm256_set1_epi32((int)ld32(xb + 66 + 4 * half));
        for (int p = 0; p < 2; ++p) {
            const int g = 2 * half + p;
            const uint8_t sc = scales[g];
            const __m256i lo0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16 * g)));
            const __m256i hi0 = _mm256_and_si256(_mm256_sllv_epi32(qhv, idx_shift), idx_mask);
            const __m256i q2_0 = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_or_si256(lo0, hi0), 4);
            qhv = _mm256_srli_epi32(qhv, 8);

            const __m256i lo1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16 * g + 8)));
            const __m256i hi1 = _mm256_and_si256(_mm256_sllv_epi32(qhv, idx_shift), idx_mask);
            const __m256i q2_1 = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_or_si256(lo1, hi1), 4);
            if (p == 0) qhv = _mm256_srli_epi32(qhv, 8);

            const __m256i neg0 = iq3_s_sign_mask(signs + 8 * g, mask1, mask2);
            const __m256i neg1 = iq3_s_sign_mask(signs + 8 * g + 4, mask1, mask2);
            const __m256i q8s_0 = _mm256_sub_epi8(_mm256_xor_si256(neg0, ld256(aq + 64 * g)), neg0);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(neg1, ld256(aq + 64 * g + 32)), neg1);
            s0 = _mm256_add_epi32(s0, madd_group(q2_0, q8s_0, _mm256_set1_epi16(k_iq3_scales[sc & 0xf])));
            s1 = _mm256_add_epi32(s1, madd_group(q2_1, q8s_1, _mm256_set1_epi16(k_iq3_scales[sc >> 4])));
        }
    }
    return _mm256_add_epi32(s0, s1);
}

// Multi-token bit-exact IQ3_S row kernel: decodes each weight block's grid & sign masks ONCE for T tokens (T in 1..4).
template <int T, bool UseGather>
inline void iq3_s_row_mt_T(int nb, const uint8_t* STRATA_RESTRICT w, const uint8_t* const* STRATA_RESTRICT acts,
                           float* STRATA_RESTRICT out_t,
                           __m256i mask1, __m256i mask2, __m256i idx_shift, __m256i idx_mask) {
    __m256 acc[T];
    for (int t = 0; t < T; ++t) acc[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = w + (size_t)i * 110;
        prefetch2(xb + 3 * 110);
        const float dw = h2f(ld16(xb));
        const uint8_t* qs = xb + 2;
        const uint8_t* qh = xb + 66;
        const uint8_t* signs = xb + 74;
        const uint8_t* scales = xb + 106;
        __m256i sum[T];
        for (int t = 0; t < T; ++t) sum[t] = _mm256_setzero_si256();
        const size_t yoff = (size_t)i * 292;

        for (int half = 0; half < 2; ++half) {
            __m256i qhv = UseGather ? _mm256_set1_epi32((int)ld32(qh + 4 * half)) : _mm256_setzero_si256();
            for (int p = 0; p < 2; ++p) {
                const int g = 2 * half + p;
                const uint8_t sc = scales[g];

                __m256i q2_0;
                if constexpr (UseGather) {
                    const __m256i lo0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16 * g)));
                    const __m256i hi0 = _mm256_and_si256(_mm256_sllv_epi32(qhv, idx_shift), idx_mask);
                    q2_0 = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_or_si256(lo0, hi0), 4);
                    qhv = _mm256_srli_epi32(qhv, 8);
                } else {
                    q2_0 = iq3_s_grid_gpr64(qs + 16 * g, qh[2 * g]);
                }
                const __m256i neg0 = iq3_s_sign_mask(signs + 8 * g, mask1, mask2);
                const __m256i sc0 = _mm256_set1_epi16(k_iq3_scales[sc & 0xf]);
                for (int t = 0; t < T; ++t) {
                    const __m256i q8 = ld256(acts[t] + yoff + 4 + 64 * g);
                    const __m256i q8s = _mm256_sub_epi8(_mm256_xor_si256(neg0, q8), neg0);
                    sum[t] = _mm256_add_epi32(sum[t], madd_group(q2_0, q8s, sc0));
                }

                __m256i q2_1;
                if constexpr (UseGather) {
                    const __m256i lo1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(qs + 16 * g + 8)));
                    const __m256i hi1 = _mm256_and_si256(_mm256_sllv_epi32(qhv, idx_shift), idx_mask);
                    q2_1 = _mm256_i32gather_epi32((const int*)iq3s_grid, _mm256_or_si256(lo1, hi1), 4);
                    if (p == 0) qhv = _mm256_srli_epi32(qhv, 8);
                } else {
                    q2_1 = iq3_s_grid_gpr64(qs + 16 * g + 8, qh[2 * g + 1]);
                }
                const __m256i neg1 = iq3_s_sign_mask(signs + 8 * g + 4, mask1, mask2);
                const __m256i sc1 = _mm256_set1_epi16(k_iq3_scales[sc >> 4]);
                for (int t = 0; t < T; ++t) {
                    const __m256i q8 = ld256(acts[t] + yoff + 4 + 64 * g + 32);
                    const __m256i q8s = _mm256_sub_epi8(_mm256_xor_si256(neg1, q8), neg1);
                    sum[t] = _mm256_add_epi32(sum[t], madd_group(q2_1, q8s, sc1));
                }
            }
        }
        for (int t = 0; t < T; ++t) {
            acc[t] = acc_step(acc[t], dw * ldf(acts[t] + yoff), sum[t]);
        }
    }
    for (int t = 0; t < T; ++t) out_t[t] = tree8(acc[t]);
}

template <bool UseGather>
void iq3_s_mt_rows_impl(int n, const uint8_t* w0, size_t row_bytes, const void* const* acts, int nt,
                        float* const* out, int r0, int r1, float scale) {
    const int nb = n / 256;
    const __m256i mask1 = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                            0x0101010101010101LL, 0x0000000000000000LL);
    const __m256i mask2 = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i idx_mask = _mm256_set1_epi32(256);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* wr = w0 + (size_t)r * row_bytes;
        int t = 0;
        for (; t + 4 <= nt; t += 4) {
            const uint8_t* ap[4] = {(const uint8_t*)acts[t], (const uint8_t*)acts[t + 1],
                                    (const uint8_t*)acts[t + 2], (const uint8_t*)acts[t + 3]};
            float v[4];
            iq3_s_row_mt_T<4, UseGather>(nb, wr, ap, v, mask1, mask2, idx_shift, idx_mask);
            out[t + 0][r] = v[0] * scale;
            out[t + 1][r] = v[1] * scale;
            out[t + 2][r] = v[2] * scale;
            out[t + 3][r] = v[3] * scale;
        }
        const int rem = nt - t;
        if (rem == 3) {
            const uint8_t* ap[3] = {(const uint8_t*)acts[t], (const uint8_t*)acts[t + 1], (const uint8_t*)acts[t + 2]};
            float v[3];
            iq3_s_row_mt_T<3, UseGather>(nb, wr, ap, v, mask1, mask2, idx_shift, idx_mask);
            out[t + 0][r] = v[0] * scale;
            out[t + 1][r] = v[1] * scale;
            out[t + 2][r] = v[2] * scale;
        } else if (rem == 2) {
            const uint8_t* ap[2] = {(const uint8_t*)acts[t], (const uint8_t*)acts[t + 1]};
            float v[2];
            iq3_s_row_mt_T<2, UseGather>(nb, wr, ap, v, mask1, mask2, idx_shift, idx_mask);
            out[t + 0][r] = v[0] * scale;
            out[t + 1][r] = v[1] * scale;
        } else if (rem == 1) {
            const uint8_t* ap[1] = {(const uint8_t*)acts[t]};
            float v[1];
            iq3_s_row_mt_T<1, UseGather>(nb, wr, ap, v, mask1, mask2, idx_shift, idx_mask);
            out[t][r] = v[0] * scale;
        }
    }
}

}  // namespace d2_

// ============================================================================================================================================
// IQ3_XXS x Q8_K : 98-byte blocks: d half, 64 grid indices, 8 x uint32 (four 7-bit sign indices + a 4-bit scale)
// ============================================================================================================================================
void dot_iq3_xxs_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    const bool use_gather = d2_::iq3_use_gather();
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = x + (size_t)i * 98;
        const uint8_t* yb = y + (size_t)i * 292;
        d2_::prefetch2(xb + 3 * 98);
        acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb) * 0.25f, d2_::iq3_xxs_lanes(xb, yb + 4, use_gather));
    }
    *s = d2_::tree8(acc);
}

void dot_q2_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*)a;
    const uint8_t* STRATA_RESTRICT w0 = (const uint8_t*)w_base;
    const int nb = n / QK_K;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m256i sh0 = get_scale_shuffle_q3k(0);
    const __m256i sh1 = get_scale_shuffle_q3k(1);
    const __m256i sh2 = get_scale_shuffle_q3k(2);
    const __m256i sh3 = get_scale_shuffle_q3k(3);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const float dy = y[i].d;
        const __m256i bsums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const int8_t* q8 = y[i].qs;
        const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)(q8 +   0));
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)(q8 +  32));
        const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)(q8 +  64));
        const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)(q8 +  96));
        const __m256i q8_4 = _mm256_loadu_si256((const __m256i*)(q8 + 128));
        const __m256i q8_5 = _mm256_loadu_si256((const __m256i*)(q8 + 160));
        const __m256i q8_6 = _mm256_loadu_si256((const __m256i*)(q8 + 192));
        const __m256i q8_7 = _mm256_loadu_si256((const __m256i*)(q8 + 224));
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xp = w0 + r * row_bytes + (size_t)i * sizeof(block_q2_K);
            d2_::prefetch2(xp + 2 * sizeof(block_q2_K));
            const block_q2_K& xb = *(const block_q2_K*)xp;
            const float d = dy * h2f(xb.d);
            const float dmin = -dy * h2f(xb.dmin);
            const __m128i ms = _mm_loadu_si128((const __m128i*)xb.scales);
            const __m128i sc8 = _mm_and_si128(ms, m4);
            const __m128i mn8 = _mm_and_si128(_mm_srli_epi16(ms, 4), m4);
            const __m256i prod = _mm256_madd_epi16(_mm256_cvtepi8_epi16(mn8), bsums);
            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(dmin), _mm256_cvtepi32_ps(prod), acc[r]);

            const __m256i all_sc = _mm256_cvtepi8_epi16(sc8);
            const __m128i l_sc = _mm256_castsi256_si128(all_sc);
            const __m128i h_sc = _mm256_extracti128_si256(all_sc, 1);
            const __m256i sc_lo = MM256_SET_M128I(l_sc, l_sc);
            const __m256i sc_hi = MM256_SET_M128I(h_sc, h_sc);

            const __m256i qb0 = _mm256_loadu_si256((const __m256i*)(xb.qs));
            __m256i p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh0), _mm256_maddubs_epi16(_mm256_and_si256(qb0, m3), q8_0));
            __m256i p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh1), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 2), m3), q8_1));
            __m256i p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh2), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 4), m3), q8_2));
            __m256i p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh3), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 6), m3), q8_3));
            __m256i sumi = _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));

            const __m256i qb1 = _mm256_loadu_si256((const __m256i*)(xb.qs + 32));
            __m256i p4 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh0), _mm256_maddubs_epi16(_mm256_and_si256(qb1, m3), q8_4));
            __m256i p5 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh1), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 2), m3), q8_5));
            __m256i p6 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh2), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 4), m3), q8_6));
            __m256i p7 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh3), _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 6), m3), q8_7));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p4, p5), _mm256_add_epi32(p6, p7)));

            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]);
}

void dot_q3_K_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const block_q8_K* STRATA_RESTRICT y = (const block_q8_K*)a;
    const uint8_t* STRATA_RESTRICT w0 = (const uint8_t*)w_base;
    const int nb = n / QK_K;
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m128i m32 = _mm_set1_epi8(32);
    const __m256i b0 = _mm256_set1_epi8(1 << 0);
    const __m256i b1 = _mm256_set1_epi8(1 << 1);
    const __m256i b2 = _mm256_set1_epi8(1 << 2);
    const __m256i b3 = _mm256_set1_epi8(1 << 3);
    const __m256i b4 = _mm256_set1_epi8(1 << 4);
    const __m256i b5 = _mm256_set1_epi8(1 << 5);
    const __m256i b6 = _mm256_set1_epi8(1 << 6);
    const __m256i b7 = _mm256_set1_epi8((char)(1u << 7));
    const __m256i sh0 = get_scale_shuffle_q3k(0);
    const __m256i sh1 = get_scale_shuffle_q3k(1);
    const __m256i sh2 = get_scale_shuffle_q3k(2);
    const __m256i sh3 = get_scale_shuffle_q3k(3);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const float dy = y[i].d;
        const int8_t* q8 = y[i].qs;
        const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)(q8 +   0));
        const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)(q8 +  32));
        const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)(q8 +  64));
        const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)(q8 +  96));
        const __m256i q8_4 = _mm256_loadu_si256((const __m256i*)(q8 + 128));
        const __m256i q8_5 = _mm256_loadu_si256((const __m256i*)(q8 + 160));
        const __m256i q8_6 = _mm256_loadu_si256((const __m256i*)(q8 + 192));
        const __m256i q8_7 = _mm256_loadu_si256((const __m256i*)(q8 + 224));
        D2_UNROLL4
        for (int r = 0; r < 4; ++r) {
            const uint8_t* xp = w0 + r * row_bytes + (size_t)i * sizeof(block_q3_K);
            d2_::prefetch2(xp + 2 * sizeof(block_q3_K));
            const block_q3_K& xb = *(const block_q3_K*)xp;
            const float d = dy * h2f(xb.d);

            uint32_t aux[3];
            std::memcpy(aux, xb.scales, 12);
            __m128i sc128 = _mm_set_epi32(
                (int)(((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4)),
                (int)(((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4)),
                (int)((aux[1] & kmask2)        | (((aux[2] >> 2) & kmask1) << 4)),
                (int)((aux[0] & kmask2)        | (((aux[2] >> 0) & kmask1) << 4)));
            sc128 = _mm_sub_epi8(sc128, m32);
            const __m256i all_sc = _mm256_cvtepi8_epi16(sc128);
            const __m128i l_sc = _mm256_castsi256_si128(all_sc);
            const __m128i h_sc = _mm256_extracti128_si256(all_sc, 1);
            const __m256i sc_lo = MM256_SET_M128I(l_sc, l_sc);
            const __m256i sc_hi = MM256_SET_M128I(h_sc, h_sc);

            const __m256i hb = _mm256_loadu_si256((const __m256i*)xb.hmask);
            const __m256i qb0 = _mm256_loadu_si256((const __m256i*)(xb.qs));

            const __m256i h0 = _mm256_slli_epi16(_mm256_andnot_si256(hb, b0), 2);
            const __m256i h1 = _mm256_slli_epi16(_mm256_andnot_si256(hb, b1), 1);
            const __m256i h2 = _mm256_andnot_si256(hb, b2);
            const __m256i h3 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b3), 1);

            __m256i p0 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qb0, m3), q8_0), _mm256_maddubs_epi16(h0, q8_0));
            __m256i p1 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 2), m3), q8_1), _mm256_maddubs_epi16(h1, q8_1));
            __m256i p2 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 4), m3), q8_2), _mm256_maddubs_epi16(h2, q8_2));
            __m256i p3 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb0, 6), m3), q8_3), _mm256_maddubs_epi16(h3, q8_3));

            p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh0), p0);
            p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh1), p1);
            p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh2), p2);
            p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_lo, sh3), p3);
            __m256i sumi = _mm256_add_epi32(_mm256_add_epi32(p0, p1), _mm256_add_epi32(p2, p3));

            const __m256i qb1 = _mm256_loadu_si256((const __m256i*)(xb.qs + 32));
            const __m256i h4 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b4), 2);
            const __m256i h5 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b5), 3);
            const __m256i h6 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b6), 4);
            const __m256i h7 = _mm256_srli_epi16(_mm256_andnot_si256(hb, b7), 5);

            __m256i p4 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(qb1, m3), q8_4), _mm256_maddubs_epi16(h4, q8_4));
            __m256i p5 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 2), m3), q8_5), _mm256_maddubs_epi16(h5, q8_5));
            __m256i p6 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 4), m3), q8_6), _mm256_maddubs_epi16(h6, q8_6));
            __m256i p7 = _mm256_sub_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(qb1, 6), m3), q8_7), _mm256_maddubs_epi16(h7, q8_7));

            p4 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh0), p4);
            p5 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh1), p5);
            p6 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh2), p6);
            p7 = _mm256_madd_epi16(_mm256_shuffle_epi8(sc_hi, sh3), p7);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(_mm256_add_epi32(p4, p5), _mm256_add_epi32(p6, p7)));

            acc[r] = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), acc[r]);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8(acc[r]);
}

// ---- Q2_0 x Q8_0: Strata's native AVX2 kernel, bit-identical to the scalar reference.
// It is bit-identical to dot_q2_0_q8_0_generic, the entry it replaces: the integer sum of each 32-weight half is exact (computed 32 at a time),
// and the float steps are the generic ones, in the generic order, unfused (STRATA_NOFUSE; dot_generic.cpp is -ffp-contract=off).
// A 32-weight half is 8 bytes, byte b holding weights 4b..4b+3 in bits 0-1, 2-3, 4-5, 6-7 (00 = -1, 01 = 0, 10 = +1, 11 = +2).
// Per 128-bit lane (4 bytes = 16 weights): the bytes are repeated in each dword, dword t is shifted right by 2t and masked to 2 bits, which
// gives the weights in the order (t, b); the activations are shuffled into the same order.  sum((q - 1) * y) = sum(q * y) - sum(y).
void dot_q2_0_q8_0(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    assert(n % QK2_0 == 0);
    const int nb = n / QK2_0;
    const block_q2_0* STRATA_RESTRICT x = (const block_q2_0*) vx;
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const __m256i rep   = _mm256_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3,
                                           4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7, 4, 5, 6, 7);
    const __m256i shift = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i m3    = _mm256_set1_epi8(3);
    const __m256i yperm = _mm256_setr_epi8(0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15,
                                           0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
    const __m256i ones8  = _mm256_set1_epi8(1);
    const __m256i ones16 = _mm256_set1_epi16(1);

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d0 = h2f(x[i].d);
        float sumi = 0.0f;
        for (int k = 0; k < 2; k++) {
            const block_q8_0* STRATA_RESTRICT yb = &y[i * 2 + k];
            int64_t q8;
            std::memcpy(&q8, &x[i].qs[k * 8], 8);
            const __m128i q128 = _mm_cvtsi64_si128(q8);
            __m256i q = _mm256_shuffle_epi8(_mm256_set_m128i(q128, q128), rep);
            q = _mm256_and_si256(_mm256_srlv_epi32(q, shift), m3);                       // 0..3, order (t, b) per lane
            const __m256i yv = _mm256_shuffle_epi8(_mm256_loadu_si256((const __m256i*) yb->qs), yperm);
            const __m256i qy = _mm256_madd_epi16(_mm256_maddubs_epi16(q, yv), ones16);    // sum(q * y)
            const __m256i sy = _mm256_madd_epi16(_mm256_maddubs_epi16(ones8, yv), ones16); // sum(y)
            const int sumi_block = hsum_i32_8(_mm256_sub_epi32(qy, sy));
            { float t = h2f(yb->d) * (float) sumi_block; STRATA_NOFUSE(t); sumi += t; }
        }
        { float t = d0 * sumi; STRATA_NOFUSE(t); sumf += t; }
    }
    *s = sumf;
}

void dot_iq3_xxs_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    const bool use_gather = d2_::iq3_use_gather();
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int i = 0; i < nb; ++i) {
        const uint8_t* yb = y + (size_t)i * 292;
        const float da = d2_::ldf(yb);
        const uint8_t* aq = yb + 4;
        const uint8_t* xb = w0 + (size_t)i * 98;
        for (int r = 0; r < 4; ++r) {
            if (nb > 2) d2_::prefetch2(xb + 2 * 98);
            acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * da * 0.25f, d2_::iq3_xxs_lanes(xb, aq, use_gather));
            xb += row_bytes;
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

// ============================================================================================================================================
// IQ3_S x Q8_K : 110-byte blocks: d half, qs[64], qh[8], signs[32], scales[4]
// ============================================================================================================================================
void dot_iq3_s_q8_K_opt(int n, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT vx, const void* STRATA_RESTRICT vy) {
    const uint8_t* x = (const uint8_t*)vx;
    const uint8_t* y = (const uint8_t*)vy;
    const int nb = n / 256;
    const __m256i mask1 = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                            0x0101010101010101LL, 0x0000000000000000LL);
    const __m256i mask2 = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    __m256 acc = _mm256_setzero_ps();
    if (d2_::iq3_use_gather()) {
        const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
        const __m256i idx_mask = _mm256_set1_epi32(256);
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = x + (size_t)i * 110;
            const uint8_t* yb = y + (size_t)i * 292;
            d2_::prefetch2(xb + 3 * 110);
            acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb),
                                d2_::iq3_s_lanes_gather(xb, yb + 4, mask1, mask2, idx_shift, idx_mask));
        }
    } else {
        for (int i = 0; i < nb; ++i) {
            const uint8_t* xb = x + (size_t)i * 110;
            const uint8_t* yb = y + (size_t)i * 292;
            d2_::prefetch2(xb + 3 * 110);
            acc = d2_::acc_step(acc, h2f(d2_::ld16(xb)) * d2_::ldf(yb),
                                d2_::iq3_s_lanes_gpr64(xb, yb + 4, mask1, mask2));
        }
    }
    *s = d2_::tree8(acc);
}

void dot_iq3_s_q8_K_x4_avx2(int n, float out[4], const void* STRATA_RESTRICT w_base, size_t row_bytes, const void* STRATA_RESTRICT a) {
    const uint8_t* y = (const uint8_t*)a;
    const uint8_t* w0 = (const uint8_t*)w_base;
    const int nb = n / 256;
    const __m256i mask1 = _mm256_set_epi64x(0x0303030303030303LL, 0x0202020202020202LL,
                                            0x0101010101010101LL, 0x0000000000000000LL);
    const __m256i mask2 = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    if (d2_::iq3_use_gather()) {
        const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
        const __m256i idx_mask = _mm256_set1_epi32(256);
        for (int i = 0; i < nb; ++i) {
            const uint8_t* yb = y + (size_t)i * 292;
            const float da = d2_::ldf(yb);
            const uint8_t* aq = yb + 4;
            const uint8_t* xb = w0 + (size_t)i * 110;
            for (int r = 0; r < 4; ++r) {
                if (nb > 2) d2_::prefetch2(xb + 2 * 110);
                acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * da,
                                       d2_::iq3_s_lanes_gather(xb, aq, mask1, mask2, idx_shift, idx_mask));
                xb += row_bytes;
            }
        }
    } else {
        for (int i = 0; i < nb; ++i) {
            const uint8_t* yb = y + (size_t)i * 292;
            const float da = d2_::ldf(yb);
            const uint8_t* aq = yb + 4;
            const uint8_t* xb = w0 + (size_t)i * 110;
            for (int r = 0; r < 4; ++r) {
                if (nb > 2) d2_::prefetch2(xb + 2 * 110);
                acc[r] = d2_::acc_step(acc[r], h2f(d2_::ld16(xb)) * da,
                                       d2_::iq3_s_lanes_gpr64(xb, aq, mask1, mask2));
                xb += row_bytes;
            }
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = d2_::tree8(acc[r]);
}

void dot_iq3_s_q8_K_mt_avx2(int n, const void* w_base, size_t row_bytes, const void* const* acts, int nt,
                            float* const* out, int r0, int r1, float scale) {
    if (d2_::iq3_use_gather()) {
        d2_::iq3_s_mt_rows_impl<true>(n, (const uint8_t*)w_base, row_bytes, acts, nt, out, r0, r1, scale);
    } else {
        d2_::iq3_s_mt_rows_impl<false>(n, (const uint8_t*)w_base, row_bytes, acts, nt, out, r0, r1, scale);
    }
}

}  // namespace avx2

namespace {

#define ENTRY(W, A, N) {avx2::dot_##N, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N}
#define ENTRY_OPT(W, A, N) {avx2::dot_##N##_opt, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N}
#define ENTRY_X4(W, A, N) {avx2::dot_##N##_x4_avx2, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N "_x4"}
#define ENTRY_MT(W, A, N) {avx2::dot_##N##_mt_avx2, Type::W, Type::A, Arith::Avx2, Isa::Avx2, "avx2_" #N "_mt"}

const DotKernel kTable[] = {
    ENTRY(Q4_0, Q8_0, q4_0_q8_0),
    ENTRY(Q4_1, Q8_1, q4_1_q8_1),
    ENTRY(Q5_0, Q8_0, q5_0_q8_0),
    ENTRY(Q5_1, Q8_1, q5_1_q8_1),
    ENTRY(Q8_0, Q8_0, q8_0_q8_0),   // the plain kernel: the optimised one measures at the same latency floor (measured), so no slowdown risk
    ENTRY(IQ4_NL, Q8_0, iq4_nl_q8_0),
    ENTRY(MXFP4, Q8_0, mxfp4_q8_0),
    ENTRY(NVFP4, Q8_0, nvfp4_q8_0),
    ENTRY(Q2_K, Q8_K, q2_K_q8_K),
    ENTRY(Q3_K, Q8_K, q3_K_q8_K),
    ENTRY_OPT(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_OPT(Q5_K, Q8_K, q5_K_q8_K),
    ENTRY_OPT(Q6_K, Q8_K, q6_K_q8_K),
    ENTRY(IQ1_S, Q8_K, iq1_s_q8_K),
    ENTRY(IQ1_M, Q8_K, iq1_m_q8_K),
    ENTRY(IQ2_XXS, Q8_K, iq2_xxs_q8_K),
    ENTRY(IQ2_XS, Q8_K, iq2_xs_q8_K),
    ENTRY(IQ2_S, Q8_K, iq2_s_q8_K),
    ENTRY_OPT(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
    ENTRY_OPT(IQ3_S, Q8_K, iq3_s_q8_K),
    ENTRY_OPT(IQ4_XS, Q8_K, iq4_xs_q8_K),
    ENTRY(Q2_0, Q8_0, q2_0_q8_0),
};

const DotX4Kernel kX4Table[] = {
    ENTRY_X4(Q8_0, Q8_0, q8_0_q8_0),
    ENTRY_X4(Q2_K, Q8_K, q2_K_q8_K),
    ENTRY_X4(Q3_K, Q8_K, q3_K_q8_K),
    ENTRY_X4(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_X4(Q6_K, Q8_K, q6_K_q8_K),
    ENTRY_X4(IQ3_XXS, Q8_K, iq3_xxs_q8_K),
    ENTRY_X4(IQ3_S, Q8_K, iq3_s_q8_K),
    ENTRY_X4(IQ4_XS, Q8_K, iq4_xs_q8_K),
};

const DotMtKernel kMtTable[] = {
    ENTRY_MT(Q4_K, Q8_K, q4_K_q8_K),
    ENTRY_MT(IQ3_S, Q8_K, iq3_s_q8_K),
};

#undef ENTRY
#undef ENTRY_OPT
#undef ENTRY_X4
#undef ENTRY_MT

}  // namespace

DotTable avx2_dot_table() noexcept { return {kTable, (int)(sizeof kTable / sizeof kTable[0])}; }
DotX4Table avx2_dot_x4_table() noexcept { return {kX4Table, (int)(sizeof kX4Table / sizeof kX4Table[0])}; }
DotMtTable avx2_dot_mt_table() noexcept { return {kMtTable, (int)(sizeof kMtTable / sizeof kMtTable[0])}; }

}  // namespace strata::quant
