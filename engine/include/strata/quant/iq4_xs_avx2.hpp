// The native expert's AVX2 row loop can reuse one IQ4_XS activation across every row.
#pragma once

#include "strata/quant/dot.hpp"

namespace strata::quant::avx2 {

// Keep the paired inputs together with the only dots that accept them. The public
// dot tables always take ordinary Q8_K. Scratch is valid until this thread packs again.
struct RowDots {
    DotFn dot;
    DotX4Fn x4;
    const void* const* acts;
};

RowDots prepare_iq4_xs(int n, const void* const* acts, int nt, bool x4);

}  // namespace strata::quant::avx2
