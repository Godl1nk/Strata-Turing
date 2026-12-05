// engine/src/vision/vit_gpu_stream.cu - Opt-in layer-streamed CUDA vision tower embedded in `strata`.
// Reuses the caller's idle GPU scratch (e.g. PeerPrefill Dm_b[0..1] on GPU 1) with double-buffered
// async PCIe weight transfers from host RAM so zero permanent expert slots or VRAM are lost.
#include "strata/vision/vit_gpu_stream.hpp"

#include "gguf_lite.h"
#include "image_prep.h"
#include "vit_f16.h"
#include "vit_geometry.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::vision {

namespace {

using namespace strata_vit;

enum Kind { K_F32 = 0, K_F16 = 1, K_BF16 = 2, K_HF = 4 };

constexpr size_t kAlign = 256;
inline size_t align_up(size_t n) { return (n + kAlign - 1) & ~(kAlign - 1); }

__device__ __forceinline__ uint16_t f_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ uint16_t f_to_f16bits(float f) { return __half_as_ushort(__float2half_rn(f)); }

__device__ __forceinline__ void store_kind(void* out, size_t i, float v, int kind) {
    if (kind == K_F32) ((float*) out)[i] = v;
    else if (kind == K_F16) ((uint16_t*) out)[i] = f_to_f16bits(v);
    else if (kind == K_HF) ((uint16_t*) out)[i] = f_to_f16bits(f16_clamp(v));
    else ((uint16_t*) out)[i] = f_to_bf16(v);
}

__device__ float block_sum(float v) {
    __shared__ float red[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    v = lane < nw ? red[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void k_patch_post(float* __restrict__ x, const float* __restrict__ bias, const float* __restrict__ pos,
                             int G, int pw, int ph, int nbx, int D) {
    const int t = blockIdx.x, b = t / 4, r = t % 4;
    const int ty = 2 * (b / nbx) + r / 2, tx = 2 * (b % nbx) + r % 2;
    float sfx = (float) pw / G, sfy = (float) ph / G;
    if (pw > 1 && G > 1) sfx = (float) (pw - 1) / (G - 1);
    if (ph > 1 && G > 1) sfy = (float) (ph - 1) / (G - 1);
    const float fy = (float) ty / sfy, fx = (float) tx / sfx;
    int y0 = (int) floorf(fy), x0 = (int) floorf(fx), y1 = y0 + 1, x1 = x0 + 1;
    y0 = max(0, min(y0, G - 1)); y1 = max(0, min(y1, G - 1));
    x0 = max(0, min(x0, G - 1)); x1 = max(0, min(x1, G - 1));
    const float dy = fmaxf(0.0f, fminf(fy - (float) y0, 1.0f));
    const float dx = fmaxf(0.0f, fminf(fx - (float) x0, 1.0f));
    const float* a = pos + ((size_t) y0 * G + x0) * D;
    const float* bb = pos + ((size_t) y0 * G + x1) * D;
    const float* c = pos + ((size_t) y1 * G + x0) * D;
    const float* d = pos + ((size_t) y1 * G + x1) * D;
    float* xr = x + (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        xr[i] += bias[i] + (a[i] * (1 - dx) * (1 - dy) + bb[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy + d[i] * dx * dy);
}

__global__ void k_layernorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
                            float eps, int D, void* out, int kind) {
    const float* xr = x + (size_t) blockIdx.x * D;
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s) / (float) D;
    float v = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float d = xr[i] - mean; v += d * d; }
    const float scale = rsqrtf(block_sum(v) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        store_kind(out, (size_t) blockIdx.x * D + i, (xr[i] - mean) * scale * w[i] + b[i], kind);
}

// Precomputed 2D rotary table: rc/rs [ph][quarter], cc/cs [pw][quarter] (avoids powf + sincosf per layer)
__global__ void k_qkv_rope_tbl(const float* __restrict__ y, const float* __restrict__ bias,
                               const float* __restrict__ rc, const float* __restrict__ rs,
                               const float* __restrict__ cc, const float* __restrict__ cs_tbl,
                               int row0, int nbx, int heads, int hd, float qscale,
                               uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const int t = row0 + blockIdx.x, D = heads * hd, half = hd / 2, quarter = hd / 4;
    const int b = t / 4, r = t % 4;
    const int ty = 2 * (b / nbx) + r / 2, tx = 2 * (b % nbx) + r % 2;
    const float* yr = y + (size_t) blockIdx.x * 3 * D;
    const float* rcp = rc + (size_t) ty * quarter;
    const float* rsp = rs + (size_t) ty * quarter;
    const float* ccp = cc + (size_t) tx * quarter;
    const float* csp = cs_tbl + (size_t) tx * quarter;
    for (int i = threadIdx.x; i < 2 * heads * half; i += blockDim.x) {
        const int part = i / (heads * half), rem = i % (heads * half), h = rem / half, j = rem % half;
        const int base = part * D + h * hd;
        const float a = yr[base + j] + bias[base + j], c = yr[base + j + half] + bias[base + j + half];
        const float cs = j < quarter ? rcp[j] : ccp[j - quarter];
        const float sn = j < quarter ? rsp[j] : csp[j - quarter];
        uint16_t* dst = (part == 0 ? q : k) + (size_t) t * D + h * hd;
        const float sc = part == 0 ? qscale : 1.0f;
        dst[j] = f_to_f16bits((a * cs - c * sn) * sc);
        dst[j + half] = f_to_f16bits((a * sn + c * cs) * sc);
    }
    for (int e = threadIdx.x; e < D; e += blockDim.x) v[(size_t) t * D + e] = f_to_f16bits(yr[2 * D + e] + bias[2 * D + e]);
}

constexpr int kSoftmaxThreads = 256, kSoftmaxPer = 64;

template <int T, int PER>
__global__ void __launch_bounds__(T) k_softmax_rows(uint16_t* __restrict__ S, int n, int ld) {
    uint16_t* s = S + (size_t) blockIdx.x * ld;
    __shared__ float red[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    float v[PER];
    float m = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * T;
        v[k] = j < n ? __half2float(__ushort_as_half(s[j])) : -FLT_MAX;
        m = fmaxf(m, v[k]);
    }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = lane < nw ? red[lane] : -FLT_MAX;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * T;
        v[k] = j < n ? expf(v[k] - m) : 0.0f;
        sum += v[k];
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    sum = lane < nw ? red[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float inv = 1.0f / sum;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * T;
        if (j < n) s[j] = f_to_f16bits(v[k] * inv);
    }
}

__global__ void __launch_bounds__(kSoftmaxThreads) k_softmax_rows_long(uint16_t* __restrict__ S, int n, int ld) {
    uint16_t* s = S + (size_t) blockIdx.x * ld;
    __shared__ float red[32];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    float m = -FLT_MAX;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, __half2float(__ushort_as_half(s[j])));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = lane < nw ? red[lane] : -FLT_MAX;
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads();
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) sum += expf(__half2float(__ushort_as_half(s[j])) - m);
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    sum = lane < nw ? red[lane] : 0.0f;
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float inv = 1.0f / sum;
    for (int j = threadIdx.x; j < n; j += blockDim.x) s[j] = f_to_f16bits(expf(__half2float(__ushort_as_half(s[j])) - m) * inv);
}

static void launch_softmax_rows(uint16_t* S, int n, int ld, int rows, cudaStream_t s) {
    if (n <= 128) k_softmax_rows<64, 2><<<rows, 64, 0, s>>>(S, n, ld);
    else if (n <= 512) k_softmax_rows<64, 8><<<rows, 64, 0, s>>>(S, n, ld);
    else if (n <= 1024) k_softmax_rows<128, 8><<<rows, 128, 0, s>>>(S, n, ld);
    else if (n <= 4096) k_softmax_rows<256, 16><<<rows, 256, 0, s>>>(S, n, ld);
    else if (n <= kSoftmaxThreads * kSoftmaxPer) k_softmax_rows<256, 64><<<rows, 256, 0, s>>>(S, n, ld);
    else k_softmax_rows_long<<<rows, kSoftmaxThreads, 0, s>>>(S, n, ld);
}

__global__ void k_cast(const float* __restrict__ in, size_t n, void* out, int kind) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        store_kind(out, i, in[i], kind);
}

__global__ void k_add_bias_res(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ bias, int D) {
    const size_t base = (size_t) blockIdx.x * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) x[base + i] += y[base + i] + bias[i];
}

__global__ void k_bias_gelu_cast(const float* __restrict__ y, const float* __restrict__ bias, int n, void* out, int kind) {
    const size_t base = (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float x = y[base + i] + bias[i];
        const float g = 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
        store_kind(out, base + i, g, kind);
    }
}

__global__ void k_add_bias(float* __restrict__ y, const float* __restrict__ bias, int n) {
    const size_t base = (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[base + i] += bias[i];
}

// Host IEEE-754 float32 -> float16 round-to-nearest-even (exact match to __float2half_rn)
static inline uint16_t host_f32_to_f16(float f) {
    const __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

static inline cudaDataType_t dtype_of(Kind k) {
    return k == K_F32 ? CUDA_R_32F : (k == K_F16 || k == K_HF) ? CUDA_R_16F : CUDA_R_16BF;
}

static inline int blocks_for(size_t n, int per = 256) {
    return (int) std::min<size_t>((n + per - 1) / per, 65535);
}

struct DevGuard {
    int prev = 0;
    bool switched = false;
    explicit DevGuard(int dev) {
        if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) switched = true;
        }
    }
    ~DevGuard() {
        if (switched) (void) cudaSetDevice(prev);
    }
};

struct MatDesc {
    size_t rel_off = 0;   // byte offset relative to layer (or merger) slab start
    size_t bytes = 0;
    int rows = 0, cols = 0;
    Kind kind = K_HF;
};

struct LayerMeta {
    // offsets inside fixed_host / d_fixed (in bytes)
    size_t ln1_w = 0, ln1_b = 0, ln2_w = 0, ln2_b = 0;
    size_t qkv_b = 0, o_b = 0, up_b = 0, down_b = 0;
    // slice inside w_slab
    size_t slab_off = 0, slab_bytes = 0;
    MatDesc qkv, o, up, down;
};

}  // namespace

struct VitGpuStream::Impl {
    VitGeometry g;
    bool is_loaded = false;

    // Host fixed FP32 slab (patch_w, patch_b, pos, post_w/b, mm0/2_b, all layer norms & biases)
    std::vector<uint8_t> fixed_host;
    bool fixed_pinned = false;
    size_t off_patch_w = 0, off_patch_b = 0, off_pos = 0, off_post_w = 0, off_post_b = 0, off_mm0_b = 0, off_mm2_b = 0;

    // Host weight slab (all 27 layers' 4 matrices + merger mm0/mm2), 256-byte aligned, pinned via cudaHostRegister
    std::vector<uint8_t> w_slab;
    bool w_pinned = false;
    std::vector<LayerMeta> layers;
    size_t max_layer_bytes = 0;
    size_t merger_off = 0, merger_bytes = 0;
    MatDesc mm0, mm2;

    // Persistent CUDA handles created lazily on `dev` (0 weight/activation VRAM allocated)
    int dev = -1;
    cublasHandle_t blas = nullptr;
    cudaStream_t s_comp = nullptr, s_cp = nullptr;
    cudaEvent_t ev_fixed = nullptr, ev_mready = nullptr;
    cudaEvent_t ev_wready[2] = {}, ev_wdone[2] = {};

    ~Impl() {
        if (dev >= 0) {
            DevGuard dg(dev);
            if (s_comp) cudaStreamSynchronize(s_comp);
            if (s_cp) cudaStreamSynchronize(s_cp);
            if (ev_fixed) cudaEventDestroy(ev_fixed);
            if (ev_mready) cudaEventDestroy(ev_mready);
            for (int i = 0; i < 2; ++i) {
                if (ev_wready[i]) cudaEventDestroy(ev_wready[i]);
                if (ev_wdone[i]) cudaEventDestroy(ev_wdone[i]);
            }
            if (blas) cublasDestroy(blas);
            if (s_cp) cudaStreamDestroy(s_cp);
            if (s_comp) cudaStreamDestroy(s_comp);
        }
        if (w_pinned && !w_slab.empty()) (void) cudaHostUnregister(w_slab.data());
        if (fixed_pinned && !fixed_host.empty()) (void) cudaHostUnregister(fixed_host.data());
    }

    bool ensure_runtime(int target_dev, std::string& err) {
        if (dev == target_dev && blas && s_comp && s_cp) return true;
        if (dev >= 0 && dev != target_dev) {
            err = "VitGpuStream cannot change GPU device after initialization";
            return false;
        }
        dev = target_dev;
        if (cudaStreamCreateWithFlags(&s_comp, cudaStreamNonBlocking) != cudaSuccess ||
            cudaStreamCreateWithFlags(&s_cp, cudaStreamNonBlocking) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_fixed, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_mready, cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_wready[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_wready[1], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_wdone[0], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ev_wdone[1], cudaEventDisableTiming) != cudaSuccess) {
            err = std::string("VitGpuStream CUDA stream/event init failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(blas, s_comp) != CUBLAS_STATUS_SUCCESS) {
            err = "VitGpuStream cuBLAS init failed";
            return false;
        }
        // Pin host slabs now that a CUDA context is guaranteed active
        if (!fixed_pinned && !fixed_host.empty()) {
            if (cudaHostRegister(fixed_host.data(), fixed_host.size(), cudaHostRegisterPortable) == cudaSuccess)
                fixed_pinned = true;
            else
                (void) cudaGetLastError();
        }
        if (!w_pinned && !w_slab.empty()) {
            if (cudaHostRegister(w_slab.data(), w_slab.size(), cudaHostRegisterPortable) == cudaSuccess)
                w_pinned = true;
            else
                (void) cudaGetLastError();
        }
        return true;
    }

    size_t append_f32(const std::vector<float>& v) {
        const size_t off = align_up(fixed_host.size());
        const size_t bytes = v.size() * sizeof(float);
        fixed_host.resize(off + bytes);
        if (bytes > 0) std::memcpy(fixed_host.data() + off, v.data(), bytes);
        return off;
    }

    bool read_f32_append(const Gguf& gg, const std::string& name, size_t& out_off, std::string& err) {
        const GgufTensorInfo* t = gg.tensor(name);
        if (!t) { err = "mmproj lacks tensor " + name; return false; }
        std::vector<float> tmp((size_t) t->nelem());
        if (!gg.read_f32(*t, tmp.data(), err)) return false;
        out_off = append_f32(tmp);
        return true;
    }

    bool read_mat_append(const Gguf& gg, const std::string& name, size_t base_off, MatDesc& md, std::string& err) {
        const GgufTensorInfo* t = gg.tensor(name);
        if (!t || t->ne.size() != 2) { err = "mmproj lacks matrix " + name; return false; }
        md.cols = (int) t->ne[0];
        md.rows = (int) t->ne[1];
        const size_t n = (size_t) t->nelem();
        const size_t off = align_up(w_slab.size());
        md.rel_off = off - base_off;
        if (t->type == GT_F16 || t->type == GT_BF16) {
            std::vector<uint16_t> raw(n);
            if (!gg.read_raw(*t, raw.data(), err)) return false;
            if (t->type == GT_F16) {
                md.kind = K_F16;
            } else {
                // Match VitGpu K_HF rule: keep as F16 if every weight is within F16 finite range (+-65504)
                bool ovf = false;
                for (size_t i = 0; i < n; ++i) {
                    const uint32_t u = (uint32_t) raw[i] << 16;
                    float fv;
                    std::memcpy(&fv, &u, 4);
                    if (std::fabs(fv) > 65504.0f) { ovf = true; break; }
                }
                if (!ovf) {
                    md.kind = K_HF;
                    for (size_t i = 0; i < n; ++i) {
                        const uint32_t u = (uint32_t) raw[i] << 16;
                        float fv;
                        std::memcpy(&fv, &u, 4);
                        raw[i] = host_f32_to_f16(fv);
                    }
                } else {
                    md.kind = K_BF16;
                }
            }
            md.bytes = n * sizeof(uint16_t);
            w_slab.resize(off + md.bytes);
            std::memcpy(w_slab.data() + off, raw.data(), md.bytes);
            return true;
        }
        std::vector<float> tmp(n);
        if (!gg.read_f32(*t, tmp.data(), err)) return false;
        md.kind = K_F32;
        md.bytes = n * sizeof(float);
        w_slab.resize(off + md.bytes);
        std::memcpy(w_slab.data() + off, tmp.data(), md.bytes);
        return true;
    }

    bool gemm(const void* wp, int w_rows, int w_cols, Kind wk, const void* A, int M, float* y, std::string& err) {
        const float alpha = 1.0f, beta = 0.0f;
        const cudaDataType_t ta = dtype_of(wk);
        const cublasStatus_t s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, w_rows, M, w_cols, &alpha,
                                              wp, ta, w_cols, A, ta, w_cols, &beta, y, CUDA_R_32F, w_rows,
                                              CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (s != CUBLAS_STATUS_SUCCESS) {
            err = "VitGpuStream cublasGemmEx failed (" + std::to_string((int) s) + ")";
            return false;
        }
        return true;
    }

    bool bgemm(bool tA, bool tB, int M, int N, int K,
               const void* A, cudaDataType_t t_a, int ldA, long long sA,
               const void* B, cudaDataType_t t_b, int ldB, long long sB,
               void* C, cudaDataType_t t_c, int ldC, long long sC, int batch, std::string& err) {
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t s = cublasGemmStridedBatchedEx(
            blas, tA ? CUBLAS_OP_T : CUBLAS_OP_N, tB ? CUBLAS_OP_T : CUBLAS_OP_N, M, N, K, &alpha,
            A, t_a, ldA, sA, B, t_b, ldB, sB, &beta, C, t_c, ldC, sC, batch,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (s != CUBLAS_STATUS_SUCCESS) {
            err = "VitGpuStream cublasGemmStridedBatchedEx failed (" + std::to_string((int) s) + ")";
            return false;
        }
        return true;
    }
};

VitGpuStream::VitGpuStream() : impl_(new Impl()) {}
VitGpuStream::~VitGpuStream() = default;
bool VitGpuStream::loaded() const { return impl_->is_loaded; }

bool VitGpuStream::load(const std::string& mmproj_path, std::string& err) {
    Impl& m = *impl_;
    if (m.is_loaded) return true;
    const auto t0 = std::chrono::steady_clock::now();
    Gguf gg;
    VitGeometry geo;
    if (!gg.open(mmproj_path, err) || !vit_geometry_from_gguf(gg, geo, err) || !vit_geometry_supported(geo, err)) {
        err = "VitGpuStream load " + mmproj_path + ": " + err;
        return false;
    }
    if (geo.head_dim > 96 || geo.head_dim % 4 != 0) {
        err = "VitGpuStream: unsupported head_dim " + std::to_string(geo.head_dim);
        return false;
    }
    m.g = geo;
    m.fixed_host.clear();
    m.fixed_host.reserve(20u << 20);
    m.w_slab.clear();
    m.w_slab.reserve(920u << 20);

    // Patch embedding weights (sum two temporal taps, keep FP32)
    {
        const GgufTensorInfo* t0_info = gg.tensor("v.patch_embd.weight");
        if (!t0_info) { err = "mmproj lacks v.patch_embd.weight"; return false; }
        std::vector<float> w0((size_t) t0_info->nelem());
        if (!gg.read_f32(*t0_info, w0.data(), err)) return false;
        if (geo.patch_taps == 2) {
            const GgufTensorInfo* t1_info = gg.tensor("v.patch_embd.weight.1");
            std::vector<float> w1(w0.size());
            if (!t1_info || !gg.read_f32(*t1_info, w1.data(), err)) {
                if (err.empty()) err = "mmproj lacks v.patch_embd.weight.1";
                return false;
            }
            for (size_t i = 0; i < w0.size(); ++i) w0[i] += w1[i];
        }
        m.off_patch_w = m.append_f32(w0);
    }
    if (!m.read_f32_append(gg, "v.patch_embd.bias", m.off_patch_b, err) ||
        !m.read_f32_append(gg, "v.position_embd.weight", m.off_pos, err) ||
        !m.read_f32_append(gg, "v.post_ln.weight", m.off_post_w, err) ||
        !m.read_f32_append(gg, "v.post_ln.bias", m.off_post_b, err) ||
        !m.read_f32_append(gg, "mm.0.bias", m.off_mm0_b, err) ||
        !m.read_f32_append(gg, "mm.2.bias", m.off_mm2_b, err))
        return false;

    m.layers.assign((size_t) geo.layers, LayerMeta{});
    m.max_layer_bytes = 0;
    for (int il = 0; il < geo.layers; ++il) {
        LayerMeta& L = m.layers[(size_t) il];
        const std::string p = "v.blk." + std::to_string(il) + ".";
        if (!m.read_f32_append(gg, p + "ln1.weight", L.ln1_w, err) ||
            !m.read_f32_append(gg, p + "ln1.bias", L.ln1_b, err) ||
            !m.read_f32_append(gg, p + "ln2.weight", L.ln2_w, err) ||
            !m.read_f32_append(gg, p + "ln2.bias", L.ln2_b, err) ||
            !m.read_f32_append(gg, p + "attn_qkv.bias", L.qkv_b, err) ||
            !m.read_f32_append(gg, p + "attn_out.bias", L.o_b, err) ||
            !m.read_f32_append(gg, p + "ffn_up.bias", L.up_b, err) ||
            !m.read_f32_append(gg, p + "ffn_down.bias", L.down_b, err))
            return false;
        L.slab_off = align_up(m.w_slab.size());
        m.w_slab.resize(L.slab_off);
        if (!m.read_mat_append(gg, p + "attn_qkv.weight", L.slab_off, L.qkv, err) ||
            !m.read_mat_append(gg, p + "attn_out.weight", L.slab_off, L.o, err) ||
            !m.read_mat_append(gg, p + "ffn_up.weight", L.slab_off, L.up, err) ||
            !m.read_mat_append(gg, p + "ffn_down.weight", L.slab_off, L.down, err))
            return false;
        L.slab_bytes = align_up(m.w_slab.size() - L.slab_off);
        m.w_slab.resize(L.slab_off + L.slab_bytes);
        m.max_layer_bytes = std::max(m.max_layer_bytes, L.slab_bytes);
    }

    m.merger_off = align_up(m.w_slab.size());
    m.w_slab.resize(m.merger_off);
    if (!m.read_mat_append(gg, "mm.0.weight", m.merger_off, m.mm0, err) ||
        !m.read_mat_append(gg, "mm.2.weight", m.merger_off, m.mm2, err))
        return false;
    m.merger_bytes = align_up(m.w_slab.size() - m.merger_off);
    m.w_slab.resize(m.merger_off + m.merger_bytes);
    m.fixed_host.resize(align_up(m.fixed_host.size()));
    m.is_loaded = true;

    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::fprintf(stderr, "strata vision-stream: loaded %s (%d layers, width %d, %.1f MiB host weights + %.1f MiB fixed) in %.2f s\n",
                 geo.projector.c_str(), geo.layers, geo.width,
                 (double) m.w_slab.size() / 1048576.0, (double) m.fixed_host.size() / 1048576.0, s);
    return true;
}

bool VitGpuStream::encode_file(const std::string& img_path, const std::string& out_sve_path,
                               int min_tokens, int max_tokens,
                               int device, void* buf0, size_t bytes0, void* buf1, size_t bytes1,
                               int& n_out, int& nx_out, int& ny_out, double& ms_out, std::string& err) {
    Impl& m = *impl_;
    if (!m.is_loaded) { err = "VitGpuStream not loaded"; return false; }
    if (!buf0 || !buf1 || bytes0 == 0 || bytes1 == 0) { err = "VitGpuStream: no idle GPU scratch available"; return false; }
    const auto t_start = std::chrono::steady_clock::now();

    // 1. Decode + resize image on CPU (exact same code as strata-vision)
    ImageU8 src;
    PreparedImage img;
    if (!image_load_file(img_path, src, err)) { err = "cannot read the image " + img_path; return false; }
    if (!prepare_image(src, m.g, min_tokens, max_tokens, img, err)) {
        err = "the image could not be preprocessed (" + err + ")";
        return false;
    }
    const VitGeometry& g = m.g;
    const int n_expect = (img.w / g.align()) * (img.h / g.align());
    if (max_tokens > 0 && n_expect > max_tokens + max_tokens / 8) {
        err = "the picture became " + std::to_string(n_expect) + " image tokens, over the limit of " + std::to_string(max_tokens);
        return false;
    }

    const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn;
    const int pw = img.w / P, ph = img.h / P, N = pw * ph, nbx = pw / 2;
    const int nx = pw / 2, ny = ph / 2, M = N / 4;
    const int K0 = 3 * P * P;
    const int quarter = HD / 4;

    static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
    auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pt[10] = {};
    double pmark = prof ? pclock() : 0.0;
    const double prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

    DevGuard dg(device);
    if (!m.ensure_runtime(device, err)) return false;

    auto stage = [&](int idx) {
        if (!prof) return;
        (void) cudaStreamSynchronize(m.s_comp);
        const double now = pclock();
        pt[idx] += now - pmark;
        pmark = now;
    };

    // 2. Carve buf1: [8 MiB cuBLAS ws] [fixed FP32 tables] [2D RoPE cos/sin] [weight double-buffer / merger]
    constexpr size_t kBlasWs = 8u << 20;
    const size_t rope_floats = (size_t) (ph + pw) * (size_t) quarter * 2;
    const size_t rope_bytes = align_up(rope_floats * sizeof(float));
    const size_t fixed_bytes = m.fixed_host.size();
    const size_t need_weights = std::max(2 * m.max_layer_bytes, m.merger_bytes);
    const size_t need_b1 = kBlasWs + fixed_bytes + rope_bytes + need_weights;
    if (need_b1 > bytes1) {
        err = "VitGpuStream: buf1 too small (" + std::to_string(bytes1 >> 20) + " MiB < " + std::to_string((need_b1 + (1 << 20) - 1) >> 20) + " MiB)";
        return false;
    }
    uint8_t* p1 = (uint8_t*) buf1;
    void* blas_ws = p1; p1 += kBlasWs;
    uint8_t* d_fixed = p1; p1 += fixed_bytes;
    float* d_rope = (float*) p1; p1 += rope_bytes;
    uint8_t* wslot[2] = {p1, p1 + m.max_layer_bytes};
    uint8_t* d_merger = p1;

    if (cublasSetWorkspace(m.blas, blas_ws, kBlasWs) != CUBLAS_STATUS_SUCCESS) {
        err = "VitGpuStream: cublasSetWorkspace failed";
        return false;
    }

    // 3. Carve buf0: activations + score buffer d_S (shrink R from 512 -> 256 if needed)
    const size_t Np = ((size_t) N + (N > 16384 ? 63 : 7)) & ~(size_t) (N > 16384 ? 63 : 7);
    const size_t ctx_elems = std::max({(size_t) N * D, (size_t) N * K0, (size_t) M * (size_t) g.out_dim});
    const size_t max_y_cols = (size_t) std::max({3 * D, F, g.merger_hidden});
    const size_t max_f_cols = (size_t) std::max(F, g.merger_hidden);
    int R = std::min(N, 512);
    auto calc_act_bytes = [&](int r_chunk) -> size_t {
        size_t off = 0;
        off += align_up((size_t) N * D * sizeof(float));             // d_x
        off += align_up(ctx_elems * sizeof(float));                  // d_ctx / d_out
        off += align_up((size_t) r_chunk * max_y_cols * sizeof(float)); // d_y
        off += align_up((size_t) r_chunk * D * sizeof(uint16_t));    // d_a
        off += align_up((size_t) r_chunk * max_f_cols * sizeof(uint16_t)); // d_f16
        off += align_up((size_t) N * D * sizeof(uint16_t));          // d_q16
        off += align_up((size_t) N * D * sizeof(uint16_t));          // d_k16
        off += align_up((size_t) N * D * sizeof(uint16_t));          // d_v16
        return off;
    };
    size_t act_bytes = calc_act_bytes(R);
    const size_t min_s_bytes = (size_t) H * Np * std::min<size_t>((size_t) N, 16) * sizeof(uint16_t);
    if (act_bytes + min_s_bytes > bytes0 && R > 256) {
        R = 256;
        act_bytes = calc_act_bytes(R);
    }
    if (act_bytes + min_s_bytes > bytes0) {
        err = "VitGpuStream: image too large for idle GPU scratch (" + std::to_string(N) + " patches, need " +
              std::to_string((act_bytes + min_s_bytes) >> 20) + " MiB > " + std::to_string(bytes0 >> 20) + " MiB)";
        return false;
    }

    uint8_t* p0 = (uint8_t*) buf0;
    auto take0 = [&](size_t bytes) -> void* {
        void* r = p0;
        p0 += align_up(bytes);
        return r;
    };
    float* d_x = (float*) take0((size_t) N * D * sizeof(float));
    float* d_ctx = (float*) take0(ctx_elems * sizeof(float));
    float* d_y = (float*) take0((size_t) R * max_y_cols * sizeof(float));
    uint16_t* d_a = (uint16_t*) take0((size_t) R * D * sizeof(uint16_t));
    uint16_t* d_f16 = (uint16_t*) take0((size_t) R * max_f_cols * sizeof(uint16_t));
    uint16_t* d_q16 = (uint16_t*) take0((size_t) N * D * sizeof(uint16_t));
    uint16_t* d_k16 = (uint16_t*) take0((size_t) N * D * sizeof(uint16_t));
    uint16_t* d_v16 = (uint16_t*) take0((size_t) N * D * sizeof(uint16_t));
    const size_t rem0 = bytes0 - (size_t) (p0 - (uint8_t*) buf0);
    const size_t sp_cap = std::min<size_t>(rem0 / sizeof(uint16_t), std::min<size_t>((size_t) H * N * Np, (size_t) 16 << 20));
    uint16_t* d_S = (uint16_t*) p0;

    // 4. Kick off async H2D of fixed tables + layer 0 on s_cp WHILE CPU builds patch matrix + 2D RoPE table!
    if (cudaMemcpyAsync(d_fixed, m.fixed_host.data(), fixed_bytes, cudaMemcpyHostToDevice, m.s_cp) != cudaSuccess ||
        cudaEventRecord(m.ev_fixed, m.s_cp) != cudaSuccess) {
        err = std::string("VitGpuStream: fixed H2D failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (!m.layers.empty()) {
        if (cudaMemcpyAsync(wslot[0], m.w_slab.data() + m.layers[0].slab_off, m.layers[0].slab_bytes,
                            cudaMemcpyHostToDevice, m.s_cp) != cudaSuccess ||
            cudaEventRecord(m.ev_wready[0], m.s_cp) != cudaSuccess) {
            err = std::string("VitGpuStream: layer 0 H2D failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }

    // Build patch matrix [N][K0] and 2D RoPE cos/sin table on CPU (overlaps fixed + layer 0 DMA)
    std::vector<float> pm((size_t) N * K0);
    {
        const size_t plane = (size_t) img.w * img.h;
        for (int t = 0; t < N; ++t) {
            const int b = t / 4, r = t % 4, py = 2 * (b / nbx) + r / 2, px = 2 * (b % nbx) + r % 2;
            float* a = &pm[(size_t) t * K0];
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < P; ++ky)
                    std::memcpy(a + (size_t) c * P * P + (size_t) ky * P,
                                &img.chw[c * plane + (size_t) (py * P + ky) * img.w + (size_t) px * P],
                                (size_t) P * sizeof(float));
        }
    }
    std::vector<float> rope_host(rope_floats);
    {
        const float theta_scale = powf(g.rope_theta, -2.0f / (float) (HD / 2));
        std::vector<float> freq((size_t) quarter);
        for (int j = 0; j < quarter; ++j) freq[(size_t) j] = powf(theta_scale, (float) j);
        float* h_rc = rope_host.data();
        float* h_rs = h_rc + (size_t) ph * quarter;
        float* h_cc = h_rs + (size_t) ph * quarter;
        float* h_cs = h_cc + (size_t) pw * quarter;
        for (int p = 0; p < ph; ++p)
            for (int j = 0; j < quarter; ++j) {
                const float a = (float) p * freq[(size_t) j];
                h_rc[(size_t) p * quarter + j] = cosf(a);
                h_rs[(size_t) p * quarter + j] = sinf(a);
            }
        for (int p = 0; p < pw; ++p)
            for (int j = 0; j < quarter; ++j) {
                const float a = (float) p * freq[(size_t) j];
                h_cc[(size_t) p * quarter + j] = cosf(a);
                h_cs[(size_t) p * quarter + j] = sinf(a);
            }
    }
    const float* d_rc = d_rope;
    const float* d_rs = d_rc + (size_t) ph * quarter;
    const float* d_cc = d_rs + (size_t) ph * quarter;
    const float* d_cs = d_cc + (size_t) pw * quarter;

    if (cudaMemcpyAsync(d_ctx, pm.data(), pm.size() * sizeof(float), cudaMemcpyHostToDevice, m.s_comp) != cudaSuccess ||
        cudaMemcpyAsync(d_rope, rope_host.data(), rope_host.size() * sizeof(float), cudaMemcpyHostToDevice, m.s_comp) != cudaSuccess) {
        err = std::string("VitGpuStream: input H2D failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    stage(0);

    // Wait for fixed tables (patch_w, patch_b, pos, biases) before patch embedding
    (void) cudaStreamWaitEvent(m.s_comp, m.ev_fixed, 0);
    auto fptr = [&](size_t off) -> const float* { return (const float*) (d_fixed + off); };

    if (!m.gemm(fptr(m.off_patch_w), D, K0, K_F32, d_ctx, N, d_x, err)) return false;
    k_patch_post<<<N, 256, 0, m.s_comp>>>(d_x, fptr(m.off_patch_b), fptr(m.off_pos), g.pos_grid, pw, ph, nbx, D);
    stage(1);

    // 5. Streamed 27-layer loop (double-buffered H2D on s_cp overlapped with compute on s_comp)
    const float kq_scale = 1.0f / sqrtf((float) HD);
    const int QC = (int) std::max<size_t>(1, std::min<size_t>((size_t) N, sp_cap / ((size_t) H * Np)));
    const int n_layers = (int) m.layers.size();

    for (int il = 0; il < n_layers; ++il) {
        const LayerMeta& L = m.layers[(size_t) il];
        const int cur = il & 1, nxt = (il + 1) & 1;

        // Prefetch next layer into wslot[nxt] while current layer computes
        if (il + 1 < n_layers) {
            if (il >= 1) (void) cudaStreamWaitEvent(m.s_cp, m.ev_wdone[nxt], 0);
            const LayerMeta& Ln = m.layers[(size_t) (il + 1)];
            if (cudaMemcpyAsync(wslot[nxt], m.w_slab.data() + Ln.slab_off, Ln.slab_bytes,
                                cudaMemcpyHostToDevice, m.s_cp) != cudaSuccess ||
                cudaEventRecord(m.ev_wready[nxt], m.s_cp) != cudaSuccess) {
                err = std::string("VitGpuStream: layer H2D failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }

        // Wait for current layer weights to land
        (void) cudaStreamWaitEvent(m.s_comp, m.ev_wready[cur], 0);
        const uint8_t* wp = wslot[cur];

        // LN1 + QKV + RoPE
        for (int r0 = 0; r0 < N; r0 += R) {
            const int rows = std::min(R, N - r0);
            k_layernorm<<<rows, 256, 0, m.s_comp>>>(d_x + (size_t) r0 * D, fptr(L.ln1_w), fptr(L.ln1_b), g.eps, D, d_a, (int) L.qkv.kind);
            if (!m.gemm(wp + L.qkv.rel_off, L.qkv.rows, L.qkv.cols, L.qkv.kind, d_a, rows, d_y, err)) return false;
            k_qkv_rope_tbl<<<rows, 256, 0, m.s_comp>>>(d_y, fptr(L.qkv_b), d_rc, d_rs, d_cc, d_cs,
                                                       r0, nbx, H, HD, kq_scale, d_q16, d_k16, d_v16);
        }
        stage(2);

        // Attention: batched QK^T -> softmax -> PV
        for (int q0 = 0; q0 < N; q0 += QC) {
            const int qc = std::min(QC, N - q0);
            if (!m.bgemm(true, false, N, qc, HD,
                         d_k16, CUDA_R_16F, D, HD,
                         d_q16 + (size_t) q0 * D, CUDA_R_16F, D, HD,
                         d_S, CUDA_R_16F, (int) Np, (long long) qc * (long long) Np, H, err))
                return false;
            launch_softmax_rows(d_S, N, (int) Np, H * qc, m.s_comp);
            if (!m.bgemm(false, false, HD, qc, N,
                         d_v16, CUDA_R_16F, D, HD,
                         d_S, CUDA_R_16F, (int) Np, (long long) qc * (long long) Np,
                         d_ctx + (size_t) q0 * D, CUDA_R_32F, D, HD, H, err))
                return false;
        }
        stage(3);

        // O-proj + residual
        for (int r0 = 0; r0 < N; r0 += R) {
            const int rows = std::min(R, N - r0);
            k_cast<<<blocks_for((size_t) rows * D), 256, 0, m.s_comp>>>(d_ctx + (size_t) r0 * D, (size_t) rows * D, d_a, (int) L.o.kind);
            if (!m.gemm(wp + L.o.rel_off, L.o.rows, L.o.cols, L.o.kind, d_a, rows, d_y, err)) return false;
            k_add_bias_res<<<rows, 256, 0, m.s_comp>>>(d_x + (size_t) r0 * D, d_y, fptr(L.o_b), D);
        }
        stage(4);

        // FFN: LN2 -> up -> GELU -> down + residual
        for (int r0 = 0; r0 < N; r0 += R) {
            const int rows = std::min(R, N - r0);
            k_layernorm<<<rows, 256, 0, m.s_comp>>>(d_x + (size_t) r0 * D, fptr(L.ln2_w), fptr(L.ln2_b), g.eps, D, d_a, (int) L.up.kind);
            if (!m.gemm(wp + L.up.rel_off, L.up.rows, L.up.cols, L.up.kind, d_a, rows, d_y, err)) return false;
            k_bias_gelu_cast<<<rows, 256, 0, m.s_comp>>>(d_y, fptr(L.up_b), F, d_f16, (int) L.down.kind);
            if (!m.gemm(wp + L.down.rel_off, L.down.rows, L.down.cols, L.down.kind, d_f16, rows, d_y, err)) return false;
            k_add_bias_res<<<rows, 256, 0, m.s_comp>>>(d_x + (size_t) r0 * D, d_y, fptr(L.down_b), D);
        }
        (void) cudaEventRecord(m.ev_wdone[cur], m.s_comp);
        stage(5);
    }

    // 6. Stream merger weights into d_merger (reusing wslot[0..1] after last layer finishes)
    if (n_layers >= 1) (void) cudaStreamWaitEvent(m.s_cp, m.ev_wdone[(n_layers - 1) & 1], 0);
    if (n_layers >= 2) (void) cudaStreamWaitEvent(m.s_cp, m.ev_wdone[(n_layers - 2) & 1], 0);
    if (cudaMemcpyAsync(d_merger, m.w_slab.data() + m.merger_off, m.merger_bytes,
                        cudaMemcpyHostToDevice, m.s_cp) != cudaSuccess ||
        cudaEventRecord(m.ev_mready, m.s_cp) != cudaSuccess) {
        err = std::string("VitGpuStream: merger H2D failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    (void) cudaStreamWaitEvent(m.s_comp, m.ev_mready, 0);

    float* d_out = d_ctx;
    const int RM = std::max(1, R / 4);
    for (int r0 = 0; r0 < M; r0 += RM) {
        const int rows = std::min(RM, M - r0);
        k_layernorm<<<rows * 4, 256, 0, m.s_comp>>>(d_x + (size_t) r0 * 4 * D, fptr(m.off_post_w), fptr(m.off_post_b), g.eps, D, d_a, (int) m.mm0.kind);
        if (!m.gemm(d_merger + m.mm0.rel_off, m.mm0.rows, m.mm0.cols, m.mm0.kind, d_a, rows, d_y, err)) return false;
        k_bias_gelu_cast<<<rows, 256, 0, m.s_comp>>>(d_y, fptr(m.off_mm0_b), g.merger_hidden, d_f16, (int) m.mm2.kind);
        if (!m.gemm(d_merger + m.mm2.rel_off, m.mm2.rows, m.mm2.cols, m.mm2.kind, d_f16, rows, d_out + (size_t) r0 * g.out_dim, err)) return false;
        k_add_bias<<<rows, 256, 0, m.s_comp>>>(d_out + (size_t) r0 * g.out_dim, fptr(m.off_mm2_b), g.out_dim);
    }
    stage(6);

    // 7. Copy output embeddings to host and write .sve
    std::vector<float> rows((size_t) M * (size_t) g.out_dim);
    if (cudaMemcpyAsync(rows.data(), d_out, rows.size() * sizeof(float), cudaMemcpyDeviceToHost, m.s_comp) != cudaSuccess ||
        cudaStreamSynchronize(m.s_comp) != cudaSuccess) {
        err = std::string("VitGpuStream: D2H/sync failed: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    stage(7);

    std::FILE* f = std::fopen(out_sve_path.c_str(), "wb");
    if (!f) { err = "cannot write " + out_sve_path; return false; }
    const int32_t hdr[5] = {0x31455653, M, nx, ny, g.out_dim};
    const bool ok = std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
                    std::fwrite(rows.data(), sizeof(float) * (size_t) g.out_dim, (size_t) M, f) == (size_t) M;
    std::fclose(f);
    if (!ok) { err = "short write to " + out_sve_path; return false; }

    n_out = M;
    nx_out = nx;
    ny_out = ny;
    ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    if (prof) {
        std::fprintf(stderr, "vit-stream-prof GPU%d N=%d (pinned=%d/%d): prep %.1f, h2d+pm %.1f, patch %.1f, ln+qkv %.1f, attn %.1f, o %.1f, ffn %.1f, merger %.1f, d2h %.1f, total %.1f ms\n",
                     device, N, m.w_pinned ? 1 : 0, m.fixed_pinned ? 1 : 0,
                     prep_ms, pt[0], pt[1], pt[2], pt[3], pt[4], pt[5], pt[6], pt[7], ms_out);
    }
    return true;
}

}  // namespace strata::vision
