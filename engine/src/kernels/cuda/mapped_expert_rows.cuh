#pragma once

// One warp pair plans up to 64 routes. The remaining threads publish the input
// only when at least one route needs the CPU. The id ring survives hit-only layers.
#if defined(_WIN32) && !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <cuda_runtime.h>

namespace {
using U64 = unsigned long long;
__global__ void plan_and_publish(const int* ids, int n, int k, const int* res, const unsigned char* base,
                                 const U64* off, U64 stride, int* plan, int cap, const float* x, int nx,
                                 float* host_x, int* host_ids, unsigned* seq, int ne, unsigned ring) {
    __shared__ U64 masks[256];
    __shared__ int prefix[64], warp_totals[2];
    const int t = threadIdx.x;
    masks[t] = 0;
    __syncthreads();
    const int expert = t < n ? ids[t] : -1;
    const int slot = res && (unsigned) expert < (unsigned) ne ? res[expert] : -1;
    if (t < n) host_ids[t] = expert;
    if (slot >= 0) atomicOr(&masks[expert], 1ull << t);
    const bool miss = __syncthreads_or(t < n && slot < 0);
    if (miss) {
        for (int i = t; i < nx; i += blockDim.x) host_x[i] = x[i];
    }
    // Publish all mapped writes before raising the doorbell.
    if (miss || t < n) __threadfence_system();
    if (t < 64) {
        const U64 bits = slot < 0 ? 0 : masks[expert];
        // The low half counts resident experts, the high half counts their routes.
        const int contribution = __ffsll(bits) - 1 == t ? 1 + (__popcll(bits) << 16) : 0;
        int sum = contribution;
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int prior = __shfl_up_sync(0xffffffffu, sum, d);
            if ((t & 31) >= d) sum += prior;
        }
        prefix[t] = sum - contribution;
        if ((t & 31) == 31) warp_totals[t / 32] = sum;
    }
    __syncthreads();
    if (t == 0) *reinterpret_cast<volatile unsigned*>(seq) = ring;

    int* starts = plan + 4;
    int* dst = starts + cap + 1;
    int* token = dst + cap;
    const int ptr_off = (6 + 3 * cap) & ~1;
    auto* ptr = reinterpret_cast<U64*>(plan + ptr_off);
    // Reuse the unused PCIe staging pointer array for per-route miss flags.
    if (t < n) plan[ptr_off + 2 * cap + t] = slot < 0;
    if (slot >= 0) {
        const U64 mask = masks[expert];
        const int first = __ffsll(mask) - 1;
        const int packed = prefix[first] + (first >= 32 ? warp_totals[0] : 0);
        const int start = packed >> 16;
        const int group = packed & 65535;
        const int pos = start + __popcll(mask & ((1ull << t) - 1));
        if (t == first) {
            starts[group] = start;
            ptr[group] = reinterpret_cast<U64>(base + (off ? off[slot] : stride * slot));
        }
        dst[pos] = t;
        token[pos] = t / k;
    }
    if (t == 0) {
        const int total = warp_totals[0] + warp_totals[1];
        const int groups = total & 65535, entries = total >> 16;
        starts[groups] = plan[ptr_off + 4 * cap] = entries;
        plan[0] = groups;
        plan[1] = entries;
        plan[2] = 0;
    }
}
}  // namespace

extern "C" void dispatch_resident_rows(const int* ids, int n, int k, const int* res, int ne, const void* base,
                                       const U64* off, long long stride, int* plan, long long cap, void* stream,
                                       const float* x, int nx, float* host_x, int* host_ids, unsigned* seq, unsigned ring) {
    if (n <= 0 || n > 64 || n > cap || k <= 0 || ne <= 0 || ne > 256) return;
    plan_and_publish<<<1, 256, 0, (cudaStream_t) stream>>>(
        ids, n, k, res, static_cast<const unsigned char*>(base), off, stride, plan, (int) cap,
        x, nx, host_x, host_ids, seq, ne, ring);
}

// The device plan stores one flag per route in the unused second pointer array.
// A layer without misses can advance without waiting for the CPU. The first
// layer joins the host unconditionally to keep input staging ordered.
namespace {
__global__ void collect_missing(const int* miss, const volatile unsigned* done, unsigned step,
                                float* parts, const float* host, int width) {
    const int r = blockIdx.x;
    const bool remote = miss[r] != 0;
    if (!threadIdx.x && (remote || (r == 0 && step == 1))) {
        while (*done < step) {
#if __CUDA_ARCH__ >= 700
            __nanosleep(32);
#endif
        }
        __threadfence_system();
    }
    __syncthreads();
    if (!remote) return;
    for (int i = threadIdx.x; i < width; i += blockDim.x) {
        parts[r * width + i] = host[r * width + i];
    }
}

// Host plans list resident destinations. Those rows have already been written
// directly to parts by the grouped kernels. Never overwrite a resident row.
__global__ void copy_nonresident(float4* parts, const float4* host, const int* dst, const int* count, int width) {
    const int r = blockIdx.x;
    __shared__ int copy;
    if (!threadIdx.x) {
        int cpu = 1;
        for (int j = 0; j < *count; ++j) cpu &= dst[j] != r;
        copy = cpu;
    }
    __syncthreads();
    if (copy) {
        for (int i = threadIdx.x; i < width; i += blockDim.x) parts[r * width + i] = host[r * width + i];
    }
}
}  // namespace

extern "C" void collect_mapped_rows(const int* plan, int cap, const unsigned* done, unsigned step,
                                    float* parts, const float* host, int n, int width, void* stream) {
    if (n <= 0 || n > cap || width <= 0) return;
    const int* miss = plan + ((6 + 3 * cap) & ~1) + 2 * cap;
    collect_missing<<<n, 256, 0, (cudaStream_t) stream>>>(miss, done, step, parts, host, width);
}

extern "C" void collect_host_plan(float* parts, const float* host, const int* dst, const int* count,
                                  int rows, int width, void* stream) {
    if (rows <= 0 || width <= 0 || (width & 3) != 0) return;
    copy_nonresident<<<rows, 128, 0, (cudaStream_t) stream>>>(
        reinterpret_cast<float4*>(parts), reinterpret_cast<const float4*>(host), dst, count, width / 4);
}
