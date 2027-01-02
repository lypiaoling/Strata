// src/kernels/cuda/peft_lora.cu - Sidecar PEFT LoRA loader, multi-LoRA chaining & optimized FP16 tiled CUDA kernels.
#include "strata/kernels/peft_lora.hpp"
#include "strata/kernels/bf16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 512;
constexpr int kTiledTok = 32;
constexpr int kMinInDim = 4096;
constexpr size_t kBlasWorkspaceBytes = 1u << 20;
constexpr int kMaxRank = 256;
constexpr int kMaxDevices = 64;
constexpr int kNumScratchSlots = 3;
constexpr int kCublasMinTok = 32;  // T <= 31 is faster with our register-tiled fused kernels

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

struct HostHook {
    int64_t layer = 0;
    PeftTarget target = PeftTarget::kQsaQ;
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
    std::vector<uint16_t> a_f16;      ///< [rank, in_dim] IEEE FP16 row-major
    std::vector<uint16_t> b_eff_t16;  ///< [rank, out_dim] IEEE FP16 row-major (transposed for coalesced B reads)
};

struct DevHook {
    int adapter_idx = 0;
    const __half* a_f16 = nullptr;      ///< [rank, in_dim] FP16 row-major
    const __half* b_eff_t16 = nullptr;  ///< [rank, out_dim] FP16 row-major
    int in_dim = 0;
    int out_dim = 0;
    int rank = 0;
};

struct DevStore {
    bool ready = false;
    int uploaded_adapters = 0;
    std::vector<void*> allocs;
    std::vector<std::vector<DevHook>> buckets;
    float* d_scales = nullptr;                   ///< [kPeftMaxAdapters]
    float* d_tmp[kNumScratchSlots] = {};         ///< each [kTiledTok * kMaxRank] FP32
    __half* d_tmp_f16 = nullptr;                 ///< [kChunkTok * kMaxRank] FP16 for cuBLAS GemmEx
    __half* d_x_f16 = nullptr;                   ///< [kChunkTok * max_in_dim] FP16 for cuBLAS GemmEx
    int max_in_dim = 0;
    cublasHandle_t blas = nullptr;
    void* blas_workspace = nullptr;

    // A short prefill can overlap a batch graph on the same GPU. Its tiled path and
    // its cuBLAS pack are mutually exclusive on the prompt stream, so reuse that
    // allocation instead of overwriting the graph's main-stream intermediate.
    float* prefill_tmp() const {
        static_assert(kChunkTok * kMinInDim * sizeof(__half) >= kTiledTok * kMaxRank * sizeof(float));
        return reinterpret_cast<float*>(d_x_f16);
    }

    void* alloc_dev(size_t bytes, std::string& err) {
        allocs.push_back(nullptr);
        if (const cudaError_t e = cudaMalloc(&allocs.back(), bytes); e != cudaSuccess) {
            allocs.pop_back();
            err = "peft_lora: cudaMalloc(" + std::to_string(bytes) + "): " + cudaGetErrorString(e);
            if (e == cudaErrorMemoryAllocation) (void) cudaGetLastError();
            return nullptr;
        }
        return allocs.back();
    }

    __half* upload_f16(const std::vector<uint16_t>& host, std::string& err) {
        const size_t bytes = host.size() * sizeof(uint16_t);
        void* p = alloc_dev(bytes, err);
        if (!p) return nullptr;
        if (cudaMemcpy(p, host.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "peft_lora: cudaMemcpy H2D failed";
            return nullptr;
        }
        return static_cast<__half*>(p);
    }

    void free_since(size_t mark) {
        while (allocs.size() > mark) {
            cudaFree(allocs.back());
            allocs.pop_back();
        }
    }

    void reset() {
        if (blas) {
            cublasDestroy(blas);
            blas = nullptr;
        }
        free_since(0);
        blas_workspace = nullptr;
        buckets.clear();
        d_scales = nullptr;
        for (int i = 0; i < kNumScratchSlots; ++i) d_tmp[i] = nullptr;
        d_tmp_f16 = nullptr;
        d_x_f16 = nullptr;
        max_in_dim = 0;
        uploaded_adapters = 0;
        ready = false;
    }
};

// Minimal zero-dependency JSON parser for safetensors header & adapter_config.json.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

uint64_t fnv1a_bytes(uint64_t h, const void* data, size_t n) {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

inline uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
}

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "peft_lora: cannot open " + path; return false; }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        err = "peft_lora: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) { err = "peft_lora: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "peft_lora: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__" || val.type != JsonVal::kObj) continue;
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_of->second.arr.size() != 2) {
            err = "peft_lora: malformed tensor entry '" + name + "'";
            return false;
        }
        const std::string& dtype = it_dt->second.str;
        const uint64_t off0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t) it_of->second.arr[1].num;
        if (off1 < off0) { err = "peft_lora: invalid offsets for " + name; return false; }
        const uint64_t nbytes = off1 - off0;
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            ht.shape.push_back(dim);
            nelem *= (uint64_t) dim;
        }
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) { err = "peft_lora: truncated tensor data for " + name; return false; }

        ht.data.resize((size_t) nelem);
        if (dtype == "F32") {
            if (nbytes != nelem * 4) { err = "peft_lora: F32 byte size mismatch for " + name; return false; }
            std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            if (nbytes != nelem * 2) { err = "peft_lora: BF16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
        } else if (dtype == "F16") {
            if (nbytes != nelem * 2) { err = "peft_lora: F16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = __half2float(*reinterpret_cast<const __half*>(&src[i]));
        } else {
            err = "peft_lora: unsupported dtype '" + dtype + "' for " + name;
            return false;
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

bool match_target_suffix(const std::string& mod, PeftTarget& out) {
    if (mod == "self_attn.q_proj") { out = PeftTarget::kQsaQ; return true; }
    if (mod == "self_attn.k_proj") { out = PeftTarget::kQsaK; return true; }
    if (mod == "self_attn.v_proj") { out = PeftTarget::kQsaV; return true; }
    if (mod == "self_attn.o_proj") { out = PeftTarget::kQsaO; return true; }
    if (mod == "linear_attn.in_proj_qkv") { out = PeftTarget::kGdnQkv; return true; }
    if (mod == "linear_attn.in_proj_z") { out = PeftTarget::kGdnZ; return true; }
    if (mod == "linear_attn.in_proj_a") { out = PeftTarget::kGdnA; return true; }
    if (mod == "linear_attn.in_proj_b") { out = PeftTarget::kGdnB; return true; }
    if (mod == "linear_attn.out_proj") { out = PeftTarget::kGdnOut; return true; }
    if (mod == "mlp.gate") { out = PeftTarget::kMoeGate; return true; }
    if (mod == "mlp.shared_expert.gate_proj") { out = PeftTarget::kShGate; return true; }
    if (mod == "mlp.shared_expert.up_proj") { out = PeftTarget::kShUp; return true; }
    if (mod == "mlp.shared_expert.down_proj") { out = PeftTarget::kShDown; return true; }
    return false;
}

bool parse_lora_a_key(const std::string& key, int64_t& layer_out, PeftTarget& tgt_out, std::string& mod_out,
                      std::string& key_b_out) {
    size_t pos_a = key.rfind(".lora_A.weight");
    std::string suffix_b = ".lora_B.weight";
    if (pos_a == std::string::npos) {
        pos_a = key.rfind(".lora_A.default.weight");
        suffix_b = ".lora_B.default.weight";
    }
    if (pos_a == std::string::npos) {
        pos_a = key.rfind(".lora_a.weight");
        suffix_b = ".lora_b.weight";
    }
    if (pos_a == std::string::npos) return false;

    const std::string stem = key.substr(0, pos_a);
    size_t lp = stem.rfind(".layers.");
    size_t num_start = 0;
    if (lp != std::string::npos) {
        num_start = lp + 8;
    } else if (stem.rfind("layers.", 0) == 0) {
        num_start = 7;
    } else {
        return false;
    }
    size_t dot = stem.find('.', num_start);
    if (dot == std::string::npos || dot == num_start) return false;
    const std::string lstr = stem.substr(num_start, dot - num_start);
    for (char c : lstr) {
        if (c < '0' || c > '9') return false;
    }
    layer_out = std::stoll(lstr);
    mod_out = stem.substr(dot + 1);
    if (!match_target_suffix(mod_out, tgt_out)) return false;
    key_b_out = stem + suffix_b;
    return true;
}

// ---- Optimized FP16 multi-token register-tiled CUDA kernels ----

// Step 1 (FP32 input): tmp[t, r] = scale * dot(x[t, :], A_f16[r, :])
// Loads each 8-element uint4 chunk of A_f16 ONCE across T_TILE tokens in registers!
template <int T_TILE>
__global__ void peft_lora_proj_a_f32_tiled_kernel(const float* __restrict__ x, int x_ld, const __half* __restrict__ a,
                                                  float* __restrict__ tmp, const float* __restrict__ d_scale,
                                                  int in_dim, int rank, int nt) {
    const float scale = *d_scale;
    if (scale == 0.0f) return;

    const int r = blockIdx.x;
    const int t0 = blockIdx.y * T_TILE;
    const int tn = (t0 + T_TILE <= nt) ? T_TILE : (nt - t0);
    const __half* ar = a + (size_t) r * (size_t) in_dim;

    float acc[T_TILE];
#pragma unroll
    for (int dt = 0; dt < T_TILE; ++dt) acc[dt] = 0.0f;

    const bool vec8 = ((in_dim & 7) == 0) && ((x_ld & 3) == 0);
    if (vec8) {
        const int n8 = in_dim >> 3;
        const uint4* a8 = reinterpret_cast<const uint4*>(ar);
        for (int idx = threadIdx.x; idx < n8; idx += blockDim.x) {
            const uint4 raw = a8[idx];
            const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
            const float2 w0 = __half22float2(h2[0]);
            const float2 w1 = __half22float2(h2[1]);
            const float2 w2 = __half22float2(h2[2]);
            const float2 w3 = __half22float2(h2[3]);
            const int col = idx << 3;
#pragma unroll
            for (int dt = 0; dt < T_TILE; ++dt) {
                if (dt < tn) {
                    const float4* x4 = reinterpret_cast<const float4*>(x + (size_t) (t0 + dt) * (size_t) x_ld + col);
                    const float4 xv0 = x4[0];
                    const float4 xv1 = x4[1];
                    float a_dt = acc[dt];
                    a_dt = fmaf(xv0.x, w0.x, a_dt);
                    a_dt = fmaf(xv0.y, w0.y, a_dt);
                    a_dt = fmaf(xv0.z, w1.x, a_dt);
                    a_dt = fmaf(xv0.w, w1.y, a_dt);
                    a_dt = fmaf(xv1.x, w2.x, a_dt);
                    a_dt = fmaf(xv1.y, w2.y, a_dt);
                    a_dt = fmaf(xv1.z, w3.x, a_dt);
                    a_dt = fmaf(xv1.w, w3.y, a_dt);
                    acc[dt] = a_dt;
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < in_dim; i += blockDim.x) {
            const float w = __half2float(ar[i]);
#pragma unroll
            for (int dt = 0; dt < T_TILE; ++dt) {
                if (dt < tn) acc[dt] = fmaf(x[(size_t) (t0 + dt) * (size_t) x_ld + i], w, acc[dt]);
            }
        }
    }

    __shared__ float smem[8][T_TILE];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int dt = 0; dt < T_TILE; ++dt) {
        float v = acc[dt];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) smem[warp][dt] = v;
    }
    __syncthreads();

    if (warp == 0 && lane < T_TILE) {
        const int dt = lane;
        if (dt < tn) {
            float sum = 0.0f;
            const int nwarps = (blockDim.x + 31) >> 5;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < nwarps) sum += smem[w][dt];
            }
            tmp[(size_t) (t0 + dt) * (size_t) rank + (size_t) r] = sum * scale;
        }
    }
}

// Step 1 (FP16 input): tmp[t, r] = scale * dot(x_f16[t, :], A_f16[r, :])
template <int T_TILE>
__global__ void peft_lora_proj_a_f16_tiled_kernel(const uint16_t* __restrict__ x, int x_ld, const __half* __restrict__ a,
                                                  float* __restrict__ tmp, const float* __restrict__ d_scale,
                                                  int in_dim, int rank, int nt) {
    const float scale = *d_scale;
    if (scale == 0.0f) return;

    const int r = blockIdx.x;
    const int t0 = blockIdx.y * T_TILE;
    const int tn = (t0 + T_TILE <= nt) ? T_TILE : (nt - t0);
    const __half* ar = a + (size_t) r * (size_t) in_dim;

    float acc[T_TILE];
#pragma unroll
    for (int dt = 0; dt < T_TILE; ++dt) acc[dt] = 0.0f;

    const bool vec8 = ((in_dim & 7) == 0) && ((x_ld & 7) == 0);
    if (vec8) {
        const int n8 = in_dim >> 3;
        const uint4* a8 = reinterpret_cast<const uint4*>(ar);
        for (int idx = threadIdx.x; idx < n8; idx += blockDim.x) {
            const uint4 raw = a8[idx];
            const __half2* wh = reinterpret_cast<const __half2*>(&raw);
            const float2 w0 = __half22float2(wh[0]);
            const float2 w1 = __half22float2(wh[1]);
            const float2 w2 = __half22float2(wh[2]);
            const float2 w3 = __half22float2(wh[3]);
            const int col = idx << 3;
#pragma unroll
            for (int dt = 0; dt < T_TILE; ++dt) {
                if (dt < tn) {
                    const uint4 xraw = *reinterpret_cast<const uint4*>(x + (size_t) (t0 + dt) * (size_t) x_ld + col);
                    const __half2* xh = reinterpret_cast<const __half2*>(&xraw);
                    const float2 x0 = __half22float2(xh[0]);
                    const float2 x1 = __half22float2(xh[1]);
                    const float2 x2 = __half22float2(xh[2]);
                    const float2 x3 = __half22float2(xh[3]);
                    float a_dt = acc[dt];
                    a_dt = fmaf(x0.x, w0.x, a_dt);
                    a_dt = fmaf(x0.y, w0.y, a_dt);
                    a_dt = fmaf(x1.x, w1.x, a_dt);
                    a_dt = fmaf(x1.y, w1.y, a_dt);
                    a_dt = fmaf(x2.x, w2.x, a_dt);
                    a_dt = fmaf(x2.y, w2.y, a_dt);
                    a_dt = fmaf(x3.x, w3.x, a_dt);
                    a_dt = fmaf(x3.y, w3.y, a_dt);
                    acc[dt] = a_dt;
                }
            }
        }
    } else {
        for (int i = threadIdx.x; i < in_dim; i += blockDim.x) {
            const float w = __half2float(ar[i]);
#pragma unroll
            for (int dt = 0; dt < T_TILE; ++dt) {
                if (dt < tn) {
                    const uint16_t xb = x[(size_t) (t0 + dt) * (size_t) x_ld + i];
                    acc[dt] = fmaf(__half2float(*reinterpret_cast<const __half*>(&xb)), w, acc[dt]);
                }
            }
        }
    }

    __shared__ float smem[8][T_TILE];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
#pragma unroll
    for (int dt = 0; dt < T_TILE; ++dt) {
        float v = acc[dt];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) smem[warp][dt] = v;
    }
    __syncthreads();

    if (warp == 0 && lane < T_TILE) {
        const int dt = lane;
        if (dt < tn) {
            float sum = 0.0f;
            const int nwarps = (blockDim.x + 31) >> 5;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < nwarps) sum += smem[w][dt];
            }
            tmp[(size_t) (t0 + dt) * (size_t) rank + (size_t) r] = sum * scale;
        }
    }
}

// Step 2: y[t, o] += sum_r tmp[t, r] * b_eff_t16[r, o]
// Coalesced reads of b_eff_t16[r, o] (each thread owns 2 outputs via half2 when aligned, or 1 output)!
// Loads b_eff_t16 ONCE across T_TILE tokens and reads tmp from shared memory!
template <int T_TILE>
__global__ void peft_lora_proj_b_add_tiled_kernel(const float* __restrict__ tmp, const __half* __restrict__ b_eff_t,
                                                  float* __restrict__ y, const float* __restrict__ d_scale, int y_ld,
                                                  int out_dim, int rank, int nt) {
    if (*d_scale == 0.0f) return;

    const int t0 = blockIdx.y * T_TILE;
    const int tn = (t0 + T_TILE <= nt) ? T_TILE : (nt - t0);

    // Stage tmp[t0..t0+tn-1, 0..rank-1] into shared memory if rank <= 64 (max 16*64*4 = 4 KB)
    __shared__ float s_tmp[T_TILE * 64];
    const bool use_smem = (rank <= 64);
    if (use_smem) {
        const int total = tn * rank;
        for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const int dt = idx / rank;
            const int r = idx - dt * rank;
            s_tmp[dt * rank + r] = tmp[(size_t) (t0 + dt) * (size_t) rank + (size_t) r];
        }
        __syncthreads();
    }

    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_dim) return;

    float acc[T_TILE];
#pragma unroll
    for (int dt = 0; dt < T_TILE; ++dt) acc[dt] = 0.0f;

    if (use_smem) {
        for (int r = 0; r < rank; ++r) {
            const float bw = __half2float(b_eff_t[(size_t) r * (size_t) out_dim + (size_t) o]);
#pragma unroll
            for (int dt = 0; dt < T_TILE; ++dt) {
                if (dt < tn) acc[dt] = fmaf(s_tmp[dt * rank + r], bw, acc[dt]);
            }
        }
    } else {
        for (int r = 0; r < rank; ++r) {
            const float bw = __half2float(b_eff_t[(size_t) r * (size_t) out_dim + (size_t) o]);
#pragma unroll
            for (int dt = 0; dt < T_TILE; ++dt) {
                if (dt < tn) acc[dt] = fmaf(tmp[(size_t) (t0 + dt) * (size_t) rank + (size_t) r], bw, acc[dt]);
            }
        }
    }

#pragma unroll
    for (int dt = 0; dt < T_TILE; ++dt) {
        if (dt < tn) y[(size_t) (t0 + dt) * (size_t) y_ld + (size_t) o] += acc[dt];
    }
}

__global__ void peft_f32_to_f16_rows_kernel(const float* __restrict__ src, int src_ld, __half* __restrict__ dst,
                                            int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int t = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    dst[idx] = __float2half(src[(size_t) t * (size_t) src_ld + (size_t) c]);
}

__global__ void peft_f16_pack_rows_kernel(const uint16_t* __restrict__ src, int src_ld, __half* __restrict__ dst,
                                          int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int t = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    const uint16_t v = src[(size_t) t * (size_t) src_ld + (size_t) c];
    dst[idx] = *reinterpret_cast<const __half*>(&v);
}

// ---- Global state ----

PeftLoraRegistry g_reg;
std::vector<std::vector<HostHook>> g_host_hooks;
std::vector<float> g_active_scales;
bool g_scales_dirty = false;   // a failed update may have reached only a subset of the GPUs
DevStore g_devs[kMaxDevices];

int cur_device() {
    int d = 0;
    if (cudaGetDevice(&d) != cudaSuccess || d < 0 || d >= kMaxDevices) d = 0;
    return d;
}

bool ensure_device_ready(DevStore& st, std::string& err) {
    // Nothing is published until every hook and the scale table have reached this GPU.
    struct Upload {
        DevStore& st;
        size_t mark;
        bool committed = false;
        ~Upload() {
            if (committed) return;
            if (st.ready) st.free_since(mark);
            else st.reset();
        }
    } upload{st, st.allocs.size()};

    int max_in_dim = std::max(st.max_in_dim, kMinInDim);
    for (size_t a = st.uploaded_adapters; a < g_host_hooks.size(); ++a)
        for (const HostHook& h : g_host_hooks[a]) max_in_dim = std::max(max_in_dim, h.in_dim);
    __half* x_f16 = st.d_x_f16;
    if (max_in_dim > st.max_in_dim) {
        x_f16 = static_cast<__half*>(st.alloc_dev((size_t) kChunkTok * max_in_dim * sizeof(__half), err));
        if (!x_f16) return false;
    }
    if (!st.ready) {
        st.d_scales = static_cast<float*>(st.alloc_dev((size_t) kPeftMaxAdapters * sizeof(float), err));
        if (!st.d_scales) return false;
        for (float*& tmp : st.d_tmp) {
            tmp = static_cast<float*>(st.alloc_dev((size_t) kTiledTok * kMaxRank * sizeof(float), err));
            if (!tmp) return false;
        }
        st.d_tmp_f16 = static_cast<__half*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(__half), err));
        if (!st.d_tmp_f16) return false;
        st.blas_workspace = st.alloc_dev(kBlasWorkspaceBytes, err);
        if (!st.blas_workspace) return false;
        auto setup = [&](cublasStatus_t status, const char* op) {
            if (status == CUBLAS_STATUS_SUCCESS) return true;
            err = std::string("peft_lora: ") + op + ": cuBLAS status " + std::to_string((int) status);
            return false;
        };
        if (!setup(cublasCreate(&st.blas), "cublasCreate")) {
            st.blas = nullptr;
            return false;
        }
        if (!setup(cublasSetWorkspace(st.blas, st.blas_workspace, kBlasWorkspaceBytes), "cublasSetWorkspace"))
            return false;
        // Warm up with the same fixed workspace used by prefill.
        const float one = 1.0f, zero = 0.0f;
        if (!setup(cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16, &one,
                               x_f16, CUDA_R_16F, 16, x_f16, CUDA_R_16F, 16,
                               &zero, st.d_tmp_f16, CUDA_R_16F, 16, CUBLAS_COMPUTE_32F,
                               CUBLAS_GEMM_DEFAULT_TENSOR_OP), "cublasGemmEx(warmup)")) return false;
        if (const cudaError_t e = cudaDeviceSynchronize(); e != cudaSuccess) {
            err = std::string("peft_lora: warmup sync: ") + cudaGetErrorString(e);
            return false;
        }
    }

    auto buckets = st.buckets;   // DevHook contains only metadata and device pointers.
    buckets.resize((size_t) g_reg.n_layers * (size_t) PeftTarget::kCount);
    for (int a = st.uploaded_adapters; a < (int) g_host_hooks.size(); ++a) {
        for (const HostHook& h : g_host_hooks[(size_t) a]) {
            DevHook dh;
            dh.adapter_idx = a;
            dh.in_dim = h.in_dim;
            dh.out_dim = h.out_dim;
            dh.rank = h.rank;
            dh.a_f16 = st.upload_f16(h.a_f16, err);
            if (!dh.a_f16) return false;
            dh.b_eff_t16 = st.upload_f16(h.b_eff_t16, err);
            if (!dh.b_eff_t16) return false;
            const size_t bidx = (size_t) h.layer * (size_t) PeftTarget::kCount + (size_t) h.target;
            buckets[bidx].push_back(dh);
        }
    }

    float sc[kPeftMaxAdapters] = {};
    for (size_t i = 0; i < g_active_scales.size() && i < (size_t) kPeftMaxAdapters; ++i) sc[i] = g_active_scales[i];
    if (cudaMemcpy(st.d_scales, sc, sizeof(sc), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaStreamSynchronize(nullptr) != cudaSuccess) {
        err = "peft_lora: failed to upload active scales";
        return false;
    }
    if (st.d_x_f16 && x_f16 != st.d_x_f16) {
        const auto old = std::find(st.allocs.begin(), st.allocs.end(), st.d_x_f16);
        if (const cudaError_t e = cudaFree(st.d_x_f16); e != cudaSuccess) {
            err = std::string("peft_lora: freeing old input scratch: ") + cudaGetErrorString(e);
            return false;
        }
        st.allocs.erase(old);
    }
    st.d_x_f16 = x_f16;
    st.max_in_dim = max_in_dim;
    st.buckets.swap(buckets);
    st.uploaded_adapters = (int) g_host_hooks.size();
    st.ready = true;
    upload.committed = true;
    return true;
}

// A failed accumulating GEMM cannot be replayed safely. Match prefill/gemm.cu's fail-fast contract.
void check_blas(cublasStatus_t status, const char* op) {
    if (status == CUBLAS_STATUS_SUCCESS) return;
    std::fprintf(stderr, "peft_lora: %s: cuBLAS status %d\n", op, (int) status);
    std::exit(1);
}

void bind_prefill_stream(DevStore& st, cudaStream_t cs) {
    check_blas(cublasSetStream(st.blas, cs), "cublasSetStream");
    // cublasSetStream resets the handle's workspace, even for the same stream.
    check_blas(cublasSetWorkspace(st.blas, st.blas_workspace, kBlasWorkspaceBytes), "cublasSetWorkspace");
}

void prefill_gemm(DevStore& st, const DevHook& dh, float scale, const __half* x, int x_ld,
                  float* y, int y_ld, int nt) {
    const float one = 1.0f, zero = 0.0f;
    check_blas(cublasGemmEx(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, dh.rank, nt, dh.in_dim, &scale,
                            dh.a_f16, CUDA_R_16F, dh.in_dim, x, CUDA_R_16F, x_ld,
                            &zero, st.d_tmp_f16, CUDA_R_16F, dh.rank, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP), "cublasGemmEx(A)");
    check_blas(cublasGemmEx(st.blas, CUBLAS_OP_N, CUBLAS_OP_N, dh.out_dim, nt, dh.rank, &one,
                            dh.b_eff_t16, CUDA_R_16F, dh.out_dim, st.d_tmp_f16, CUDA_R_16F, dh.rank,
                            &one, y, CUDA_R_32F, y_ld, CUBLAS_COMPUTE_32F,
                            CUBLAS_GEMM_DEFAULT_TENSOR_OP), "cublasGemmEx(B)");
}

void launch_tiled_f32(const float* xp, int x_ld, float* yp, int y_ld, const DevHook& dh, float* tmp, const float* d_sc,
                      int nt, cudaStream_t cs) {
    const unsigned b_thr = (dh.out_dim <= 2048) ? 64u : 128u;
    const unsigned b_blocks = (unsigned) ((dh.out_dim + (int) b_thr - 1) / (int) b_thr);
    const unsigned a_thr = 128u;
    if (nt == 1) {
        peft_lora_proj_a_f32_tiled_kernel<1><<<dim3((unsigned) dh.rank, 1), a_thr, 0, cs>>>(
            xp, x_ld, dh.a_f16, tmp, d_sc, dh.in_dim, dh.rank, nt);
        peft_lora_proj_b_add_tiled_kernel<1><<<dim3(b_blocks, 1), b_thr, 0, cs>>>(
            tmp, dh.b_eff_t16, yp, d_sc, y_ld, dh.out_dim, dh.rank, nt);
    } else {
        const unsigned ty = (unsigned) ((nt + 3) / 4);
        peft_lora_proj_a_f32_tiled_kernel<4><<<dim3((unsigned) dh.rank, ty), a_thr, 0, cs>>>(
            xp, x_ld, dh.a_f16, tmp, d_sc, dh.in_dim, dh.rank, nt);
        peft_lora_proj_b_add_tiled_kernel<4><<<dim3(b_blocks, ty), b_thr, 0, cs>>>(
            tmp, dh.b_eff_t16, yp, d_sc, y_ld, dh.out_dim, dh.rank, nt);
    }
}

void launch_tiled_f16(const uint16_t* xp, int x_ld, float* yp, int y_ld, const DevHook& dh, float* tmp,
                      const float* d_sc, int nt, cudaStream_t cs) {
    const unsigned b_thr = (dh.out_dim <= 2048) ? 64u : 128u;
    const unsigned b_blocks = (unsigned) ((dh.out_dim + (int) b_thr - 1) / (int) b_thr);
    const unsigned a_thr = 128u;
    if (nt == 1) {
        peft_lora_proj_a_f16_tiled_kernel<1><<<dim3((unsigned) dh.rank, 1), a_thr, 0, cs>>>(
            xp, x_ld, dh.a_f16, tmp, d_sc, dh.in_dim, dh.rank, nt);
        peft_lora_proj_b_add_tiled_kernel<1><<<dim3(b_blocks, 1), b_thr, 0, cs>>>(
            tmp, dh.b_eff_t16, yp, d_sc, y_ld, dh.out_dim, dh.rank, nt);
    } else {
        const unsigned ty = (unsigned) ((nt + 3) / 4);
        peft_lora_proj_a_f16_tiled_kernel<4><<<dim3((unsigned) dh.rank, ty), a_thr, 0, cs>>>(
            xp, x_ld, dh.a_f16, tmp, d_sc, dh.in_dim, dh.rank, nt);
        peft_lora_proj_b_add_tiled_kernel<4><<<dim3(b_blocks, ty), b_thr, 0, cs>>>(
            tmp, dh.b_eff_t16, yp, d_sc, y_ld, dh.out_dim, dh.rank, nt);
    }
}

}  // namespace

const PeftLoraRegistry& peft_lora() { return g_reg; }

bool peft_lora_load(const std::string& name, const std::string& path, float default_scale, int64_t n_layers,
                    std::string& summary, std::string& err) {
    if (name.empty()) { err = "peft_lora: adapter name cannot be empty"; return false; }
    if (name == "none" || name == "off" || name == "default" || name == "0") {
        err = "peft_lora: reserved adapter name '" + name + "'";
        return false;
    }
    for (char c : name) {
        if (c == ',' || c == ':' || c == '=' || c == ' ' || c == '\t') {
            err = "peft_lora: invalid character in adapter name '" + name + "'";
            return false;
        }
    }
    if (g_reg.find(name) >= 0) {
        err = "peft_lora: duplicate adapter name '" + name + "'";
        return false;
    }
    if ((int) g_reg.adapters.size() >= kPeftMaxAdapters) {
        err = "peft_lora: exceeded maximum adapter count (" + std::to_string(kPeftMaxAdapters) + ")";
        return false;
    }
    if (n_layers <= 0) { err = "peft_lora: invalid n_layers"; return false; }
    if (g_reg.is_loaded && g_reg.n_layers != n_layers) {
        err = "peft_lora: n_layers mismatch across loaded adapters";
        return false;
    }
    if (!std::isfinite(default_scale)) {
        err = "peft_lora: non-finite default_scale for '" + name + "'";
        return false;
    }

    namespace fs = std::filesystem;
    fs::path p(path);
    fs::path weights_path;
    fs::path config_path;
    if (fs::is_directory(p)) {
        weights_path = p / "adapter_model.safetensors";
        config_path = p / "adapter_config.json";
    } else {
        weights_path = p;
        if (fs::exists(p.parent_path() / "adapter_config.json")) {
            config_path = p.parent_path() / "adapter_config.json";
        }
    }
    if (!fs::exists(weights_path)) {
        err = "peft_lora: safetensors file not found at " + weights_path.string();
        return false;
    }

    float global_alpha = -1.0f;
    bool use_rslora = false;
    std::map<std::string, float> alpha_pattern;
    if (!config_path.empty() && fs::exists(config_path)) {
        std::ifstream cf(config_path);
        std::stringstream ss;
        ss << cf.rdbuf();
        JsonVal cfg;
        if (!parse_json(ss.str(), cfg) || cfg.type != JsonVal::kObj) {
            err = "peft_lora: failed to parse " + config_path.string();
            return false;
        }
        auto it_dora = cfg.obj.find("use_dora");
        if (it_dora != cfg.obj.end() && it_dora->second.type == JsonVal::kBool && it_dora->second.b) {
            err = "peft_lora: DoRA (use_dora=true) is not supported yet in " + config_path.string();
            return false;
        }
        auto it_fifo = cfg.obj.find("fan_in_fan_out");
        if (it_fifo != cfg.obj.end() && it_fifo->second.type == JsonVal::kBool && it_fifo->second.b) {
            err = "peft_lora: fan_in_fan_out=true is not supported yet in " + config_path.string();
            return false;
        }
        auto it_bias = cfg.obj.find("bias");
        if (it_bias != cfg.obj.end() && it_bias->second.type == JsonVal::kStr && it_bias->second.str != "none") {
            err = "peft_lora: LoRA bias='" + it_bias->second.str + "' is not supported yet";
            return false;
        }
        auto it_rs = cfg.obj.find("use_rslora");
        if (it_rs != cfg.obj.end() && it_rs->second.type == JsonVal::kBool) use_rslora = it_rs->second.b;
        auto it_al = cfg.obj.find("lora_alpha");
        if (it_al != cfg.obj.end() && it_al->second.type == JsonVal::kNum) global_alpha = (float) it_al->second.num;
        auto it_ap = cfg.obj.find("alpha_pattern");
        if (it_ap != cfg.obj.end() && it_ap->second.type == JsonVal::kObj) {
            for (const auto& [k, v] : it_ap->second.obj) {
                if (v.type == JsonVal::kNum) alpha_pattern[k] = (float) v.num;
            }
        }
    }

    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(weights_path.string(), tensors, err)) return false;

    std::vector<HostHook> hooks;
    int max_rank = 0;
    int unmatched_a = 0;
    uint64_t bytes_vram = 0;
    uint64_t digest = 14695981039346656037ull;

    for (const auto& [k, ta] : tensors) {
        const bool looks_like_a = k.find(".lora_A.") != std::string::npos || k.find(".lora_a.") != std::string::npos;
        if (!looks_like_a) continue;

        int64_t layer = -1;
        PeftTarget tgt = PeftTarget::kQsaQ;
        std::string mod, key_b;
        if (!parse_lora_a_key(k, layer, tgt, mod, key_b)) {
            ++unmatched_a;
            continue;
        }
        if (layer < 0 || layer >= n_layers) {
            err = "peft_lora: layer " + std::to_string(layer) + " out of range 0.." + std::to_string(n_layers - 1) +
                  " for " + k;
            return false;
        }
        auto itb = tensors.find(key_b);
        if (itb == tensors.end()) {
            err = "peft_lora: missing matching B tensor '" + key_b + "' for '" + k + "'";
            return false;
        }
        const HostTensor& tb = itb->second;
        if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
            err = "peft_lora: shape mismatch between " + k + " and " + key_b;
            return false;
        }
        const int rank = (int) ta.shape[0];
        const int in_dim = (int) ta.shape[1];
        const int out_dim = (int) tb.shape[0];
        if (rank <= 0 || rank > kMaxRank) {
            err = "peft_lora: rank " + std::to_string(rank) + " exceeds kMaxRank (" + std::to_string(kMaxRank) +
                  ") for " + k;
            return false;
        }

        float alpha = (global_alpha > 0.0f) ? global_alpha : (float) rank;
        for (const auto& [pat, val] : alpha_pattern) {
            if (k.find(pat) != std::string::npos || mod.find(pat) != std::string::npos) {
                alpha = val;
                break;
            }
        }
        const float static_scale = use_rslora ? (alpha / std::sqrt((float) rank)) : (alpha / (float) rank);

        HostHook hh;
        hh.layer = layer;
        hh.target = tgt;
        hh.in_dim = in_dim;
        hh.out_dim = out_dim;
        hh.rank = rank;

        // Qwen4 / Qwen3.8 GDN head permutation between HuggingFace grouped order and Strata/GGUF split order:
        // 32 V-heads (2 per K-head of 16, head_dim = 128): h_gguf = (h_hf % 2) * 16 + (h_hf / 2).
#if !defined(STRATA_GDN_PAIR_GROUPED)
        auto gdn_head_perm = [](int idx, int head_dim) -> int {
            const int h = idx / head_dim;
            const int d = idx % head_dim;
            const int h_dst = (h & 1) * 16 + (h >> 1);
            return h_dst * head_dim + d;
        };
        constexpr bool kPermGdnHeads = true;
#else
        auto gdn_head_perm = [](int idx, int) -> int { return idx; };
        constexpr bool kPermGdnHeads = false;
#endif

        // Convert A [rank, in_dim] -> FP16 row-major (permuting V-head columns for kGdnOut)
        hh.a_f16.resize(ta.data.size());
        const bool perm_a_gdn = kPermGdnHeads && (tgt == PeftTarget::kGdnOut && in_dim == 4096);
        if (perm_a_gdn) {
            for (int r = 0; r < rank; ++r) {
                for (int i = 0; i < in_dim; ++i) {
                    const int i_dst = gdn_head_perm(i, 128);
                    hh.a_f16[(size_t) r * (size_t) in_dim + (size_t) i_dst] =
                        f32_to_f16_bits(ta.data[(size_t) r * (size_t) in_dim + (size_t) i]);
                }
            }
        } else {
            for (size_t i = 0; i < ta.data.size(); ++i) hh.a_f16[i] = f32_to_f16_bits(ta.data[i]);
        }

        // Pre-fold static_scale and transpose B [out_dim, rank] -> B_eff_T [rank, out_dim] FP16 row-major
        // (permuting V/Z/a/b head rows for GDN projections to match Strata/GGUF head layout)
        hh.b_eff_t16.resize((size_t) rank * (size_t) out_dim);
        for (int o = 0; o < out_dim; ++o) {
            int o_dst = o;
            if (kPermGdnHeads) {
                if (tgt == PeftTarget::kGdnQkv && out_dim == 8192 && o >= 4096) {
                    o_dst = 4096 + gdn_head_perm(o - 4096, 128);
                } else if (tgt == PeftTarget::kGdnZ && out_dim == 4096) {
                    o_dst = gdn_head_perm(o, 128);
                } else if ((tgt == PeftTarget::kGdnA || tgt == PeftTarget::kGdnB) && out_dim == 32) {
                    o_dst = gdn_head_perm(o, 1);
                }
            }
            for (int r = 0; r < rank; ++r) {
                const float v = tb.data[(size_t) o * (size_t) rank + (size_t) r] * static_scale;
                hh.b_eff_t16[(size_t) r * (size_t) out_dim + (size_t) o_dst] = f32_to_f16_bits(v);
            }
        }

        max_rank = std::max(max_rank, rank);
        bytes_vram += (uint64_t) (hh.a_f16.size() + hh.b_eff_t16.size()) * sizeof(uint16_t);
        digest = fnv1a_bytes(digest, k.data(), k.size());
        digest = fnv1a_bytes(digest, hh.a_f16.data(), hh.a_f16.size() * sizeof(uint16_t));
        digest = fnv1a_bytes(digest, hh.b_eff_t16.data(), hh.b_eff_t16.size() * sizeof(uint16_t));
        hooks.push_back(std::move(hh));
    }

    if (hooks.empty()) {
        err = "peft_lora: no supported LoRA tensors matched in " + weights_path.string() +
              " (unmatched lora_A keys: " + std::to_string(unmatched_a) + ")";
        return false;
    }
    if (unmatched_a > 0) {
        std::fprintf(stderr, "strata peft_lora: warning: %d unsupported lora_A tensor(s) in %s were skipped\n",
                     unmatched_a, weights_path.string().c_str());
    }

    if (!g_reg.is_loaded) {
        g_reg.n_layers = n_layers;
        g_reg.target_mask.assign((size_t) n_layers * (size_t) PeftTarget::kCount, 0u);
        g_reg.is_loaded = true;
    }
    const int adapter_idx = (int) g_reg.adapters.size();
    PeftAdapterInfo info;
    info.name = name;
    info.path = weights_path.string();
    info.default_scale = default_scale;
    info.max_rank = max_rank;
    info.num_hooks = (int) hooks.size();
    info.bytes_vram = bytes_vram;
    info.digest = digest;
    // Preserve this metadata even when the legacy loader skips unsupported head tensors.
    info.targets_lm_head = std::any_of(tensors.begin(), tensors.end(), [](const auto& entry) {
        const std::string& key = entry.first;
        return key.rfind("lm_head.", 0) == 0 || key.find(".lm_head.") != std::string::npos;
    });

    g_reg.adapters.push_back(info);
    g_host_hooks.push_back(std::move(hooks));
    g_active_scales.push_back(default_scale);

    DevStore& st = g_devs[cur_device()];
    if (!ensure_device_ready(st, err)) {
        g_active_scales.pop_back();
        g_host_hooks.pop_back();
        g_reg.adapters.pop_back();
        if (adapter_idx == 0) g_reg = PeftLoraRegistry{};
        return false;
    }
    for (const HostHook& hh : g_host_hooks.back()) {
        const size_t bidx = (size_t) hh.layer * (size_t) PeftTarget::kCount + (size_t) hh.target;
        g_reg.target_mask[bidx] |= (1u << adapter_idx);
    }

    if (default_scale != 0.0f) g_reg.active_mask |= 1u << adapter_idx;

    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s (r=%d, %d hooks, %.2f MiB VRAM FP16, default_scale=%g)", name.c_str(), max_rank,
                  info.num_hooks, (double) bytes_vram / (1024.0 * 1024.0), (double) default_scale);
    summary = buf;
    return true;
}

bool peft_lora_replicate(std::string& err) {
    if (!g_reg.loaded()) return true;
    return ensure_device_ready(g_devs[cur_device()], err);
}

bool peft_lora_parse_spec(const std::string& spec, std::vector<float>& scales, std::string& err) {
    const int n = g_reg.count();
    scales.assign((size_t) n, 0.0f);
    if (spec.empty() || spec == "default") {
        for (int i = 0; i < n; ++i) scales[(size_t) i] = g_reg.adapters[(size_t) i].default_scale;
        return true;
    }
    if (spec == "none" || spec == "off" || spec == "0") {
        return true;
    }
    if (n == 0) {
        err = "no --lora adapters are loaded";
        return false;
    }
    size_t pos = 0;
    while (pos < spec.size()) {
        size_t comma = spec.find(',', pos);
        const std::string item =
            (comma == std::string::npos) ? spec.substr(pos) : spec.substr(pos, comma - pos);
        pos = (comma == std::string::npos) ? spec.size() : comma + 1;
        if (item.empty()) continue;
        size_t colon = item.rfind(':');
        std::string name = item;
        float sc = 1.0f;
        if (colon != std::string::npos) {
            name = item.substr(0, colon);
            const std::string sstr = item.substr(colon + 1);
            char* ep = nullptr;
            sc = std::strtof(sstr.c_str(), &ep);
            if (ep == sstr.c_str() || *ep != '\0' || !std::isfinite(sc)) {
                err = "invalid scale in lora spec '" + item + "'";
                return false;
            }
        }
        const int idx = g_reg.find(name);
        if (idx < 0) {
            err = "unknown lora adapter '" + name + "'";
            return false;
        }
        scales[(size_t) idx] = sc;
    }
    return true;
}

bool peft_lora_set_active(const std::vector<float>& scales, std::string& err) {
    if (!g_reg.loaded()) return true;
    if (scales.size() != g_reg.adapters.size() || scales.size() > kPeftMaxAdapters) {
        err = "peft_lora_set_active: scale vector length mismatch";
        return false;
    }
    if (!g_scales_dirty && scales == g_active_scales) return true;

    float sc[kPeftMaxAdapters] = {};
    uint32_t active_mask = 0;
    for (size_t i = 0; i < scales.size(); ++i) {
        if (!std::isfinite(scales[i])) {
            err = "peft_lora_set_active: non-finite scale";
            return false;
        }
        sc[i] = scales[i];
        if (sc[i] != 0.0f) active_mask |= 1u << i;
    }

    int saved_dev = 0;
    if (cudaGetDevice(&saved_dev) != cudaSuccess) {
        err = "peft_lora_set_active: cannot get current device";
        return false;
    }
    g_scales_dirty = true;
    for (int d = 0; d < kMaxDevices; ++d) {
        if (!g_devs[d].ready || !g_devs[d].d_scales) continue;
        if (cudaSetDevice(d) != cudaSuccess ||
            cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(g_devs[d].d_scales, sc, sizeof(sc), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaStreamSynchronize(nullptr) != cudaSuccess) {   // finish pageable H2D before nonblocking verify streams
            err = "peft_lora_set_active: failed updating device " + std::to_string(d);
            (void) cudaSetDevice(saved_dev);
            return false;
        }
    }
    if (cudaSetDevice(saved_dev) != cudaSuccess) {
        err = "peft_lora_set_active: cannot restore current device";
        return false;
    }
    g_active_scales = scales;
    g_reg.active_mask = active_mask;
    g_scales_dirty = false;
    return true;
}

const std::vector<float>& peft_lora_active_scales() { return g_active_scales; }

bool peft_lora_has_active(int64_t layer, PeftTarget target) {
    return g_reg.has_target(layer, target);
}

bool peft_lora_has_active_gdn(int64_t layer) {
    return g_reg.has_gdn(layer);
}

bool peft_lora_has_active_qsa(int64_t layer) {
    return g_reg.has_qsa(layer);
}

bool peft_lora_has_active_shared(int64_t layer) {
    return g_reg.has_shared(layer);
}

uint64_t peft_lora_cache_key(const std::vector<float>& scales) {
    bool any = false;
    for (float s : scales) {
        if (s != 0.0f) { any = true; break; }
    }
    if (!any || !g_reg.loaded()) return 0ull;
    uint64_t h = 0x504546544c4f5241ull;
    for (size_t i = 0; i < scales.size() && i < g_reg.adapters.size(); ++i) {
        if (scales[i] == 0.0f) continue;
        const uint64_t dg = g_reg.adapters[i].digest;
        uint32_t sbits = 0;
        std::memcpy(&sbits, &scales[i], sizeof(sbits));
        h = fnv1a_bytes(h, &dg, sizeof(dg));
        h = fnv1a_bytes(h, &sbits, sizeof(sbits));
    }
    return h == 0ull ? 1ull : h;
}

void peft_lora_free() {
    int saved_dev = 0;
    (void) cudaGetDevice(&saved_dev);
    for (int d = 0; d < kMaxDevices; ++d) {
        if (!g_devs[d].ready && g_devs[d].allocs.empty() && !g_devs[d].blas) continue;
        if (cudaSetDevice(d) == cudaSuccess) g_devs[d].reset();
    }
    (void) cudaSetDevice(saved_dev);
    g_reg = PeftLoraRegistry{};
    g_host_hooks.clear();
    g_active_scales.clear();
    g_scales_dirty = false;
}

void peft_lora_add(const float* x, int x_ld, float* y, int y_ld, int64_t layer, PeftTarget target, int n_tok,
                   void* stream, bool in_graph, int scratch_slot) {
    if (n_tok <= 0 || !g_reg.has_target(layer, target)) return;
    DevStore& st = g_devs[cur_device()];
    if (!st.ready) return;
    const size_t bidx = (size_t) layer * (size_t) PeftTarget::kCount + (size_t) target;
    const auto& hooks = st.buckets[bidx];
    if (hooks.empty()) return;

    const int slot = (scratch_slot >= 0 && scratch_slot < kNumScratchSlots) ? scratch_slot : 0;
    float* tmp = !in_graph && slot == 0 ? st.prefill_tmp() : st.d_tmp[slot];
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    // Prefill large chunks: FP16 Tensor-Core cublasGemmEx with FP32 accumulation
    if (!in_graph && n_tok >= kCublasMinTok && st.blas != nullptr && slot == 0) {
        bind_prefill_stream(st, cs);
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const float* xp = x + (size_t) t0 * (size_t) x_ld;
            float* yp = y + (size_t) t0 * (size_t) y_ld;
            int converted_dim = -1;
            for (const DevHook& dh : hooks) {
                const float s = (dh.adapter_idx < (int) g_active_scales.size())
                                    ? g_active_scales[(size_t) dh.adapter_idx]
                                    : 0.0f;
                if (s == 0.0f) continue;
                if (converted_dim != dh.in_dim) {
                    const size_t total = (size_t) nt * (size_t) dh.in_dim;
                    peft_f32_to_f16_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(
                        xp, x_ld, st.d_x_f16, dh.in_dim, nt);
                    converted_dim = dh.in_dim;
                }
                prefill_gemm(st, dh, s, st.d_x_f16, dh.in_dim, yp, y_ld, nt);
            }
        }
        return;
    }

    for (const DevHook& dh : hooks) {
        if ((g_reg.active_mask & (1u << dh.adapter_idx)) == 0u) continue;
        const float* d_sc = st.d_scales + dh.adapter_idx;
        for (int t0 = 0; t0 < n_tok; t0 += kTiledTok) {
            const int nt = std::min(kTiledTok, n_tok - t0);
            const float* xp = x + (size_t) t0 * (size_t) x_ld;
            float* yp = y + (size_t) t0 * (size_t) y_ld;
            launch_tiled_f32(xp, x_ld, yp, y_ld, dh, tmp, d_sc, nt, cs);
        }
    }
}

void peft_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int64_t layer, PeftTarget target,
                       int n_tok, void* stream, int scratch_slot) {
    if (n_tok <= 0 || !g_reg.has_target(layer, target)) return;
    DevStore& st = g_devs[cur_device()];
    if (!st.ready) return;
    const size_t bidx = (size_t) layer * (size_t) PeftTarget::kCount + (size_t) target;
    const auto& hooks = st.buckets[bidx];
    if (hooks.empty()) return;

    const int slot = (scratch_slot >= 0 && scratch_slot < kNumScratchSlots) ? scratch_slot : 0;
    float* tmp = slot == 0 ? st.prefill_tmp() : st.d_tmp[slot];
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr && slot == 0);
    if (use_blas) bind_prefill_stream(st, cs);
    const int chunk = use_blas ? kChunkTok : kTiledTok;

    for (int t0 = 0; t0 < n_tok; t0 += chunk) {
        const int nt = std::min(chunk, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            int packed_dim = -1;
            for (const DevHook& dh : hooks) {
                const float s = (dh.adapter_idx < (int) g_active_scales.size())
                                    ? g_active_scales[(size_t) dh.adapter_idx]
                                    : 0.0f;
                if (s == 0.0f) continue;
                const __half* x_ptr = reinterpret_cast<const __half*>(xp);
                int x_stride = x_ld;
                if (x_ld != dh.in_dim && packed_dim != dh.in_dim) {
                    const size_t total = (size_t) nt * (size_t) dh.in_dim;
                    peft_f16_pack_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(
                        xp, x_ld, st.d_x_f16, dh.in_dim, nt);
                    packed_dim = dh.in_dim;
                }
                if (x_ld != dh.in_dim) {
                    x_ptr = st.d_x_f16;
                    x_stride = dh.in_dim;
                }
                prefill_gemm(st, dh, s, x_ptr, x_stride, yp, y_ld, nt);
            }
        } else {
            for (const DevHook& dh : hooks) {
                const float s = (dh.adapter_idx < (int) g_active_scales.size())
                                    ? g_active_scales[(size_t) dh.adapter_idx]
                                    : 0.0f;
                if (s == 0.0f) continue;
                const float* d_sc = st.d_scales + dh.adapter_idx;
                launch_tiled_f16(xp, x_ld, yp, y_ld, dh, tmp, d_sc, nt, cs);
            }
        }
    }
}

}  // namespace strata::kernels
