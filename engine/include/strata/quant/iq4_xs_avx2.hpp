// The native expert's AVX2 row loop can reuse one IQ4_XS activation across every row.
#pragma once

#include "strata/quant/dot.hpp"

namespace strata::quant::avx2 {

// One Q8_K block's 256 activation bytes in IQ4_XS lane order. The Q8_K scales
// stay with the original activations. Safe to allocate in baseline-ISA code.
struct alignas(32) Iq4PackedBlock {
    uint8_t bytes[256];
};

// Return both unscaled dots together. Scaling and SwiGLU stay in the caller.
struct GateUp {
    float gate, up;
};
using DotGuFn = GateUp (*)(int n, const uint8_t* gate, const uint8_t* up, const void* act);

// Keep the paired inputs together with the only dots that accept them. The public
// dot tables always take ordinary Q8_K. Scratch is valid until this thread prepares again.
struct RowDots {
    DotFn dot;
    DotX4Fn x4;
    const void* const* acts;
    DotGuFn gu = nullptr;
};

// If supplied, prepacked has one pointer to n/256 blocks per token, in acts order.
RowDots prepare_iq4_xs(int n, const void* const* acts, int nt, bool x4,
                      const Iq4PackedBlock* const* prepacked = nullptr);

}  // namespace strata::quant::avx2
