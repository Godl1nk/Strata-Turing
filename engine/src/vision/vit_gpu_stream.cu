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
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <thread>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif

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
                             int G, int pw, int ph, int nbx, int D, int n_frame) {
    const int t = blockIdx.x % n_frame, b = t / 4, r = t % 4;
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
    float* xr = x + (size_t) blockIdx.x * D;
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
                               int row0, int n_frame, int nbx, int heads, int hd, float qscale,
                               uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const int t = row0 + blockIdx.x, t_loc = t % n_frame;
    const int D = heads * hd, half = hd / 2, quarter = hd / 4;
    const int b = t_loc / 4, r = t_loc % 4;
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

// Opt-in STRATA_VISION_FA=1: Fused sm_75+ FP16->FP32 bidirectional FlashAttention for HD=72 (Qwen3-VL / Qwen4 ViT).
// Grid: ((N + 63)/64, H, B_frames), Block: 128 threads (4 warps, 16 Q rows/warp). Q already scaled by 1/sqrt(72).
// Both sK[64][72] and sVt[72][72] have 36 uint32_t/row (36 % 32 == 4 -> 32 distinct banks per warp, 0 bank conflicts).
__global__ void __launch_bounds__(128, 2)
k_vit_flash_attn_hd72(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K,
                      const uint16_t* __restrict__ V, float* __restrict__ O,
                      int N, int H) {
#if __CUDA_ARCH__ >= 750
    constexpr int HD = 72;
    const int D = H * HD;
    const int head = (int) blockIdx.y;
    const int frame = (int) blockIdx.z;
    const size_t frame_off = (size_t) frame * (size_t) N * (size_t) D + (size_t) head * HD;
    const uint16_t* q_base = Q + frame_off;
    const uint16_t* k_base = K + frame_off;
    const uint16_t* v_base = V + frame_off;
    float* o_base = O + frame_off;

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;

    const int q_row0 = (int) blockIdx.x * 64 + wid * 16 + gid;
    const int q_row1 = q_row0 + 8;

    uint32_t q_reg[9][2];
#pragma unroll
    for (int kt = 0; kt < 9; ++kt) {
        const int d = kt * 8 + 2 * tig;
        q_reg[kt][0] = (q_row0 < N) ? *reinterpret_cast<const uint32_t*>(q_base + (size_t) q_row0 * D + d) : 0u;
        q_reg[kt][1] = (q_row1 < N) ? *reinterpret_cast<const uint32_t*>(q_base + (size_t) q_row1 * D + d) : 0u;
    }

    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;
    float o_acc[9][4];
#pragma unroll
    for (int dt = 0; dt < 9; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    __shared__ alignas(16) uint16_t sK[64][72];
    __shared__ alignas(16) uint16_t sVt[72][72];

    for (int kv0 = 0; kv0 < N; kv0 += 64) {
        for (int idx = threadIdx.x; idx < 576; idx += 128) {
            const int r = idx / 9;
            const int c8 = (idx % 9) * 8;
            const int kv_row = kv0 + r;
            int4 kval = {0, 0, 0, 0}, vval = {0, 0, 0, 0};
            if (kv_row < N) {
                kval = *reinterpret_cast<const int4*>(k_base + (size_t) kv_row * D + c8);
                vval = *reinterpret_cast<const int4*>(v_base + (size_t) kv_row * D + c8);
            }
            *reinterpret_cast<int4*>(&sK[r][c8]) = kval;
            const uint16_t* vh = reinterpret_cast<const uint16_t*>(&vval);
#pragma unroll
            for (int u = 0; u < 8; ++u) sVt[c8 + u][r] = vh[u];
        }
        __syncthreads();

        float s_reg[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
            for (int kt = 0; kt < 9; ++kt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[nt * 8 + gid][kt * 8 + 2 * tig]);
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                    : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                    : "r"(q_reg[kt][0]), "r"(q_reg[kt][1]), "r"(b0));
            }
            const int col0 = kv0 + nt * 8 + 2 * tig;
            const int col1 = col0 + 1;
            if (col0 >= N) { s0 = -FLT_MAX; s2 = -FLT_MAX; }
            if (col1 >= N) { s1 = -FLT_MAX; s3 = -FLT_MAX; }
            s_reg[nt][0] = s0; s_reg[nt][1] = s1; s_reg[nt][2] = s2; s_reg[nt][3] = s3;
        }

        float mt0 = -FLT_MAX, mt1 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            mt0 = fmaxf(mt0, fmaxf(s_reg[nt][0], s_reg[nt][1]));
            mt1 = fmaxf(mt1, fmaxf(s_reg[nt][2], s_reg[nt][3]));
        }
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 1));
        mt0 = fmaxf(mt0, __shfl_xor_sync(0xffffffffu, mt0, 2));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 1));
        mt1 = fmaxf(mt1, __shfl_xor_sync(0xffffffffu, mt1, 2));

        const float m0_new = fmaxf(m0, mt0);
        const float m1_new = fmaxf(m1, mt1);
        const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : expf(m0 - m0_new);
        const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : expf(m1 - m1_new);
        l0 *= alpha0;
        l1 *= alpha1;
        m0 = m0_new;
        m1 = m1_new;
#pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            o_acc[dt][0] *= alpha0; o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1; o_acc[dt][3] *= alpha1;
        }

        float lt0 = 0.0f, lt1 = 0.0f;
        uint32_t p_reg[8][2];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const float p0 = (s_reg[nt][0] == -FLT_MAX) ? 0.0f : expf(s_reg[nt][0] - m0);
            const float p1 = (s_reg[nt][1] == -FLT_MAX) ? 0.0f : expf(s_reg[nt][1] - m0);
            const float p2 = (s_reg[nt][2] == -FLT_MAX) ? 0.0f : expf(s_reg[nt][2] - m1);
            const float p3 = (s_reg[nt][3] == -FLT_MAX) ? 0.0f : expf(s_reg[nt][3] - m1);
            lt0 += p0 + p1;
            lt1 += p2 + p3;
            const __half2 h01 = __halves2half2(__float2half_rn(p0), __float2half_rn(p1));
            const __half2 h23 = __halves2half2(__float2half_rn(p2), __float2half_rn(p3));
            p_reg[nt][0] = *reinterpret_cast<const uint32_t*>(&h01);
            p_reg[nt][1] = *reinterpret_cast<const uint32_t*>(&h23);
        }
        lt0 += __shfl_xor_sync(0xffffffffu, lt0, 1);
        lt0 += __shfl_xor_sync(0xffffffffu, lt0, 2);
        lt1 += __shfl_xor_sync(0xffffffffu, lt1, 1);
        lt1 += __shfl_xor_sync(0xffffffffu, lt1, 2);
        l0 += lt0;
        l1 += lt1;

#pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            float o0 = o_acc[dt][0], o1 = o_acc[dt][1], o2 = o_acc[dt][2], o3 = o_acc[dt][3];
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sVt[dt * 8 + gid][kt * 8 + 2 * tig]);
                asm volatile(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                    : "+f"(o0), "+f"(o1), "+f"(o2), "+f"(o3)
                    : "r"(p_reg[kt][0]), "r"(p_reg[kt][1]), "r"(b0));
            }
            o_acc[dt][0] = o0; o_acc[dt][1] = o1; o_acc[dt][2] = o2; o_acc[dt][3] = o3;
        }
        __syncthreads();
    }

    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (q_row0 < N) {
        float* out0 = o_base + (size_t) q_row0 * D;
#pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            out0[dt * 8 + 2 * tig]     = o_acc[dt][0] * inv0;
            out0[dt * 8 + 2 * tig + 1] = o_acc[dt][1] * inv0;
        }
    }
    if (q_row1 < N) {
        float* out1 = o_base + (size_t) q_row1 * D;
#pragma unroll
        for (int dt = 0; dt < 9; ++dt) {
            out1[dt * 8 + 2 * tig]     = o_acc[dt][2] * inv1;
            out1[dt * 8 + 2 * tig + 1] = o_acc[dt][3] * inv1;
        }
    }
#else
    (void) Q; (void) K; (void) V; (void) O; (void) N; (void) H;
#endif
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
    int cc_major = 0, cc_minor = 0;
    cublasHandle_t blas = nullptr;
    cudaStream_t s_comp = nullptr, s_cp = nullptr;
    cudaEvent_t ev_fixed = nullptr, ev_mready = nullptr;
    cudaEvent_t ev_wready[2] = {}, ev_wdone[2] = {};

    void destroy_runtime() {
        if (dev >= 0) {
            DevGuard dg(dev);
            if (s_comp) cudaStreamSynchronize(s_comp);
            if (s_cp) cudaStreamSynchronize(s_cp);
            if (ev_fixed) { cudaEventDestroy(ev_fixed); ev_fixed = nullptr; }
            if (ev_mready) { cudaEventDestroy(ev_mready); ev_mready = nullptr; }
            for (int i = 0; i < 2; ++i) {
                if (ev_wready[i]) { cudaEventDestroy(ev_wready[i]); ev_wready[i] = nullptr; }
                if (ev_wdone[i]) { cudaEventDestroy(ev_wdone[i]); ev_wdone[i] = nullptr; }
            }
            if (blas) { cublasDestroy(blas); blas = nullptr; }
            if (s_cp) { cudaStreamDestroy(s_cp); s_cp = nullptr; }
            if (s_comp) { cudaStreamDestroy(s_comp); s_comp = nullptr; }
            dev = -1;
        }
    }

    ~Impl() {
        destroy_runtime();
        if (w_pinned && !w_slab.empty()) (void) cudaHostUnregister(w_slab.data());
        if (fixed_pinned && !fixed_host.empty()) (void) cudaHostUnregister(fixed_host.data());
    }

    bool ensure_runtime(int target_dev, std::string& err) {
        if (dev == target_dev && blas && s_comp && s_cp) return true;
        if (dev >= 0 && dev != target_dev) {
            destroy_runtime();
        }
        dev = target_dev;
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) {
            cc_major = prop.major;
            cc_minor = prop.minor;
        } else {
            (void) cudaGetLastError();
        }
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

    bool encode_same_grid_group(const std::vector<PreparedImage>& imgs, const std::vector<std::string>& out_paths,
                                int device, void* buf0, size_t bytes0, void* buf1, size_t bytes1,
                                double prep_ms_log, std::vector<int>& n_outs, std::string& err) {
        const int B_all = (int) imgs.size();
        if (B_all == 0) return true;
        const VitGeometry& g = this->g;
        const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn;
        const int pw = imgs[0].w / P, ph = imgs[0].h / P, N_frame = pw * ph, nbx = pw / 2;
        const int nx = pw / 2, ny = ph / 2, M_frame = N_frame / 4;
        const int K0 = 3 * P * P;
        const int quarter = HD / 4;

        const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
        const char* fa_v = std::getenv("STRATA_VISION_FA");
        const bool fa_env = fa_v != nullptr && fa_v[0] == '1';
        auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };

        DevGuard dg(device);
        if (!ensure_runtime(device, err)) return false;

        const bool use_fa = fa_env && HD == 72 && (cc_major > 7 || (cc_major == 7 && cc_minor >= 5));

        // 2. Carve buf1: [8 MiB cuBLAS ws] [fixed FP32 tables] [2D RoPE cos/sin] [weight double-buffer / merger]
        constexpr size_t kBlasWs = 8u << 20;
        const size_t rope_floats = (size_t) (ph + pw) * (size_t) quarter * 2;
        const size_t rope_bytes = align_up(rope_floats * sizeof(float));
        const size_t fixed_bytes = fixed_host.size();
        const size_t need_weights = std::max(2 * max_layer_bytes, merger_bytes);
        const size_t need_b1 = kBlasWs + fixed_bytes + rope_bytes + need_weights;
        if (need_b1 > bytes1) {
            err = "VitGpuStream: buf1 too small (" + std::to_string(bytes1 >> 20) + " MiB < " + std::to_string((need_b1 + (1 << 20) - 1) >> 20) + " MiB)";
            return false;
        }
        uint8_t* p1 = (uint8_t*) buf1;
        void* blas_ws = p1; p1 += kBlasWs;
        uint8_t* d_fixed = p1; p1 += fixed_bytes;
        float* d_rope = (float*) p1; p1 += rope_bytes;
        uint8_t* wslot[2] = {p1, p1 + max_layer_bytes};
        uint8_t* d_merger = p1;

        if (cublasSetWorkspace(blas, blas_ws, kBlasWs) != CUBLAS_STATUS_SUCCESS) {
            err = "VitGpuStream: cublasSetWorkspace failed";
            return false;
        }

        // Precompute 2D RoPE table once for all frames sharing (pw, ph)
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

        // Upload fixed tables + RoPE once for the entire group
        if (cudaMemcpyAsync(d_fixed, fixed_host.data(), fixed_bytes, cudaMemcpyHostToDevice, s_cp) != cudaSuccess ||
            cudaEventRecord(ev_fixed, s_cp) != cudaSuccess ||
            cudaMemcpyAsync(d_rope, rope_host.data(), rope_host.size() * sizeof(float), cudaMemcpyHostToDevice, s_comp) != cudaSuccess) {
            err = std::string("VitGpuStream: fixed/rope H2D failed: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        (void) cudaStreamWaitEvent(s_comp, ev_fixed, 0);

        const size_t Np = ((size_t) N_frame + (N_frame > 16384 ? 63 : 7)) & ~(size_t) (N_frame > 16384 ? 63 : 7);
        const size_t max_y_cols = (size_t) std::max({3 * D, F, g.merger_hidden});
        const size_t max_f_cols = (size_t) std::max(F, g.merger_hidden);
        const size_t min_s_bytes = use_fa ? 0u : ((size_t) H * Np * std::min<size_t>((size_t) N_frame, 16) * sizeof(uint16_t));

        auto calc_act_bytes = [&](int B_sub, int r_chunk) -> size_t {
            const size_t N_tot = (size_t) B_sub * (size_t) N_frame;
            const size_t M_tot = (size_t) B_sub * (size_t) M_frame;
            const size_t ctx_elems = std::max({N_tot * (size_t) D, N_tot * (size_t) K0, M_tot * (size_t) g.out_dim});
            size_t off = 0;
            off += align_up(N_tot * (size_t) D * sizeof(float));             // d_x
            off += align_up(ctx_elems * sizeof(float));                      // d_ctx / d_out
            off += align_up((size_t) r_chunk * max_y_cols * sizeof(float));  // d_y
            off += align_up((size_t) r_chunk * (size_t) D * sizeof(uint16_t)); // d_a
            off += align_up((size_t) r_chunk * max_f_cols * sizeof(uint16_t)); // d_f16
            off += align_up(N_tot * (size_t) D * sizeof(uint16_t));          // d_q16
            off += align_up(N_tot * (size_t) D * sizeof(uint16_t));          // d_k16
            off += align_up(N_tot * (size_t) D * sizeof(uint16_t));          // d_v16
            return off;
        };

        // Determine maximum frames B_cap that fit simultaneously in buf0
        int R_best = std::min(N_frame * B_all, 512);
        int B_cap = 0;
        for (int b = B_all; b >= 1; --b) {
            const int r_try = std::min(b * N_frame, 512);
            if (calc_act_bytes(b, r_try) + min_s_bytes <= bytes0) {
                B_cap = b;
                R_best = r_try;
                break;
            }
        }
        if (B_cap == 0) {
            const int r_try = std::min(N_frame, 256);
            if (calc_act_bytes(1, r_try) + min_s_bytes <= bytes0) {
                B_cap = 1;
                R_best = r_try;
            } else {
                err = "VitGpuStream: image too large for idle GPU scratch (" + std::to_string(N_frame) + " patches, need " +
                      std::to_string((calc_act_bytes(1, r_try) + min_s_bytes) >> 20) + " MiB > " + std::to_string(bytes0 >> 20) + " MiB)";
                return false;
            }
        }

        const float kq_scale = 1.0f / sqrtf((float) HD);
        const int n_layers = (int) layers.size();
        auto fptr = [&](size_t off) -> const float* { return (const float*) (d_fixed + off); };

        n_outs.assign((size_t) B_all, M_frame);

        for (int b0 = 0; b0 < B_all; b0 += B_cap) {
            const int B_sub = std::min(B_cap, B_all - b0);
            const int N_tot = B_sub * N_frame;
            const int M_tot = B_sub * M_frame;
            const int R = std::min(N_tot, R_best);
            const size_t ctx_elems = std::max({(size_t) N_tot * D, (size_t) N_tot * K0, (size_t) M_tot * (size_t) g.out_dim});

            double pt[10] = {};
            double pmark = prof ? pclock() : 0.0;
            auto stage = [&](int idx) {
                if (!prof) return;
                (void) cudaStreamSynchronize(s_comp);
                const double now = pclock();
                pt[idx] += now - pmark;
                pmark = now;
            };

            uint8_t* p0 = (uint8_t*) buf0;
            auto take0 = [&](size_t bytes) -> void* {
                void* r = p0;
                p0 += align_up(bytes);
                return r;
            };
            float* d_x = (float*) take0((size_t) N_tot * D * sizeof(float));
            float* d_ctx = (float*) take0(ctx_elems * sizeof(float));
            float* d_y = (float*) take0((size_t) R * max_y_cols * sizeof(float));
            uint16_t* d_a = (uint16_t*) take0((size_t) R * D * sizeof(uint16_t));
            uint16_t* d_f16 = (uint16_t*) take0((size_t) R * max_f_cols * sizeof(uint16_t));
            uint16_t* d_q16 = (uint16_t*) take0((size_t) N_tot * D * sizeof(uint16_t));
            uint16_t* d_k16 = (uint16_t*) take0((size_t) N_tot * D * sizeof(uint16_t));
            uint16_t* d_v16 = (uint16_t*) take0((size_t) N_tot * D * sizeof(uint16_t));
            const size_t rem0 = bytes0 - (size_t) (p0 - (uint8_t*) buf0);
            const size_t sp_cap = use_fa ? 0u : std::min<size_t>(rem0 / sizeof(uint16_t), std::min<size_t>((size_t) H * N_frame * Np, (size_t) 16 << 20));
            uint16_t* d_S = (uint16_t*) p0;

            // Start layer 0 H2D on s_cp while CPU builds patch matrices for B_sub frames
            if (!layers.empty()) {
                if (cudaMemcpyAsync(wslot[0], w_slab.data() + layers[0].slab_off, layers[0].slab_bytes,
                                    cudaMemcpyHostToDevice, s_cp) != cudaSuccess ||
                    cudaEventRecord(ev_wready[0], s_cp) != cudaSuccess) {
                    err = std::string("VitGpuStream: layer 0 H2D failed: ") + cudaGetErrorString(cudaGetLastError());
                    return false;
                }
            }

            std::vector<float> pm((size_t) N_tot * K0);
            for (int f = 0; f < B_sub; ++f) {
                const PreparedImage& im = imgs[(size_t) (b0 + f)];
                const size_t plane = (size_t) im.w * im.h;
                float* pm_f = pm.data() + (size_t) f * (size_t) N_frame * K0;
                for (int t = 0; t < N_frame; ++t) {
                    const int b = t / 4, r = t % 4, py = 2 * (b / nbx) + r / 2, px = 2 * (b % nbx) + r % 2;
                    float* a = pm_f + (size_t) t * K0;
                    for (int c = 0; c < 3; ++c)
                        for (int ky = 0; ky < P; ++ky)
                            std::memcpy(a + (size_t) c * P * P + (size_t) ky * P,
                                        &im.chw[c * plane + (size_t) (py * P + ky) * im.w + (size_t) px * P],
                                        (size_t) P * sizeof(float));
                }
            }

            if (cudaMemcpyAsync(d_ctx, pm.data(), pm.size() * sizeof(float), cudaMemcpyHostToDevice, s_comp) != cudaSuccess) {
                err = std::string("VitGpuStream: patch input H2D failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            stage(0);

            if (!gemm(fptr(off_patch_w), D, K0, K_F32, d_ctx, N_tot, d_x, err)) return false;
            k_patch_post<<<N_tot, 256, 0, s_comp>>>(d_x, fptr(off_patch_b), fptr(off_pos), g.pos_grid, pw, ph, nbx, D, N_frame);
            stage(1);

            const int QC = use_fa ? N_frame : (int) std::max<size_t>(1, std::min<size_t>((size_t) N_frame, sp_cap / ((size_t) H * Np)));

            for (int il = 0; il < n_layers; ++il) {
                const LayerMeta& L = layers[(size_t) il];
                const int cur = il & 1, nxt = (il + 1) & 1;

                if (il + 1 < n_layers) {
                    if (il >= 1) (void) cudaStreamWaitEvent(s_cp, ev_wdone[nxt], 0);
                    const LayerMeta& Ln = layers[(size_t) (il + 1)];
                    if (cudaMemcpyAsync(wslot[nxt], w_slab.data() + Ln.slab_off, Ln.slab_bytes,
                                        cudaMemcpyHostToDevice, s_cp) != cudaSuccess ||
                        cudaEventRecord(ev_wready[nxt], s_cp) != cudaSuccess) {
                        err = std::string("VitGpuStream: layer H2D failed: ") + cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                }

                (void) cudaStreamWaitEvent(s_comp, ev_wready[cur], 0);
                const uint8_t* wp = wslot[cur];

                // LN1 + QKV + RoPE across all B_sub frames
                for (int r0 = 0; r0 < N_tot; r0 += R) {
                    const int rows = std::min(R, N_tot - r0);
                    k_layernorm<<<rows, 256, 0, s_comp>>>(d_x + (size_t) r0 * D, fptr(L.ln1_w), fptr(L.ln1_b), g.eps, D, d_a, (int) L.qkv.kind);
                    if (!gemm(wp + L.qkv.rel_off, L.qkv.rows, L.qkv.cols, L.qkv.kind, d_a, rows, d_y, err)) return false;
                    k_qkv_rope_tbl<<<rows, 256, 0, s_comp>>>(d_y, fptr(L.qkv_b), d_rc, d_rs, d_cc, d_cs,
                                                             r0, N_frame, nbx, H, HD, kq_scale, d_q16, d_k16, d_v16);
                }
                stage(2);

                // Strictly per-frame attention
                if (use_fa) {
                    dim3 grid((unsigned) ((N_frame + 63) / 64), (unsigned) H, (unsigned) B_sub);
                    k_vit_flash_attn_hd72<<<grid, 128, 0, s_comp>>>(d_q16, d_k16, d_v16, d_ctx, N_frame, H);
                } else {
                    for (int f = 0; f < B_sub; ++f) {
                        const size_t f_off = (size_t) f * (size_t) N_frame * D;
                        const uint16_t* qf = d_q16 + f_off;
                        const uint16_t* kf = d_k16 + f_off;
                        const uint16_t* vf = d_v16 + f_off;
                        float* cf = d_ctx + f_off;
                        for (int q0 = 0; q0 < N_frame; q0 += QC) {
                            const int qc = std::min(QC, N_frame - q0);
                            if (!bgemm(true, false, N_frame, qc, HD,
                                       kf, CUDA_R_16F, D, HD,
                                       qf + (size_t) q0 * D, CUDA_R_16F, D, HD,
                                       d_S, CUDA_R_16F, (int) Np, (long long) qc * (long long) Np, H, err))
                                return false;
                            launch_softmax_rows(d_S, N_frame, (int) Np, H * qc, s_comp);
                            if (!bgemm(false, false, HD, qc, N_frame,
                                       vf, CUDA_R_16F, D, HD,
                                       d_S, CUDA_R_16F, (int) Np, (long long) qc * (long long) Np,
                                       cf + (size_t) q0 * D, CUDA_R_32F, D, HD, H, err))
                                return false;
                        }
                    }
                }
                stage(3);

                // O-proj + residual
                for (int r0 = 0; r0 < N_tot; r0 += R) {
                    const int rows = std::min(R, N_tot - r0);
                    k_cast<<<blocks_for((size_t) rows * D), 256, 0, s_comp>>>(d_ctx + (size_t) r0 * D, (size_t) rows * D, d_a, (int) L.o.kind);
                    if (!gemm(wp + L.o.rel_off, L.o.rows, L.o.cols, L.o.kind, d_a, rows, d_y, err)) return false;
                    k_add_bias_res<<<rows, 256, 0, s_comp>>>(d_x + (size_t) r0 * D, d_y, fptr(L.o_b), D);
                }
                stage(4);

                // FFN: LN2 -> up -> GELU -> down + residual
                for (int r0 = 0; r0 < N_tot; r0 += R) {
                    const int rows = std::min(R, N_tot - r0);
                    k_layernorm<<<rows, 256, 0, s_comp>>>(d_x + (size_t) r0 * D, fptr(L.ln2_w), fptr(L.ln2_b), g.eps, D, d_a, (int) L.up.kind);
                    if (!gemm(wp + L.up.rel_off, L.up.rows, L.up.cols, L.up.kind, d_a, rows, d_y, err)) return false;
                    k_bias_gelu_cast<<<rows, 256, 0, s_comp>>>(d_y, fptr(L.up_b), F, d_f16, (int) L.down.kind);
                    if (!gemm(wp + L.down.rel_off, L.down.rows, L.down.cols, L.down.kind, d_f16, rows, d_y, err)) return false;
                    k_add_bias_res<<<rows, 256, 0, s_comp>>>(d_x + (size_t) r0 * D, d_y, fptr(L.down_b), D);
                }
                (void) cudaEventRecord(ev_wdone[cur], s_comp);
                stage(5);
            }

            // Stream merger weights once for B_sub frames
            if (n_layers >= 1) (void) cudaStreamWaitEvent(s_cp, ev_wdone[(n_layers - 1) & 1], 0);
            if (n_layers >= 2) (void) cudaStreamWaitEvent(s_cp, ev_wdone[(n_layers - 2) & 1], 0);
            if (cudaMemcpyAsync(d_merger, w_slab.data() + merger_off, merger_bytes,
                                cudaMemcpyHostToDevice, s_cp) != cudaSuccess ||
                cudaEventRecord(ev_mready, s_cp) != cudaSuccess) {
                err = std::string("VitGpuStream: merger H2D failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            (void) cudaStreamWaitEvent(s_comp, ev_mready, 0);

            float* d_out = d_ctx;
            const int RM = std::max(1, R / 4);
            for (int r0 = 0; r0 < M_tot; r0 += RM) {
                const int rows = std::min(RM, M_tot - r0);
                k_layernorm<<<rows * 4, 256, 0, s_comp>>>(d_x + (size_t) r0 * 4 * D, fptr(off_post_w), fptr(off_post_b), g.eps, D, d_a, (int) mm0.kind);
                if (!gemm(d_merger + mm0.rel_off, mm0.rows, mm0.cols, mm0.kind, d_a, rows, d_y, err)) return false;
                k_bias_gelu_cast<<<rows, 256, 0, s_comp>>>(d_y, fptr(off_mm0_b), g.merger_hidden, d_f16, (int) mm2.kind);
                if (!gemm(d_merger + mm2.rel_off, mm2.rows, mm2.cols, mm2.kind, d_f16, rows, d_out + (size_t) r0 * g.out_dim, err)) return false;
                k_add_bias<<<rows, 256, 0, s_comp>>>(d_out + (size_t) r0 * g.out_dim, fptr(off_mm2_b), g.out_dim);
            }
            stage(6);

            std::vector<float> rows((size_t) M_tot * (size_t) g.out_dim);
            if (cudaMemcpyAsync(rows.data(), d_out, rows.size() * sizeof(float), cudaMemcpyDeviceToHost, s_comp) != cudaSuccess ||
                cudaStreamSynchronize(s_comp) != cudaSuccess) {
                err = std::string("VitGpuStream: D2H/sync failed: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
            stage(7);

            const size_t frame_floats = (size_t) M_frame * (size_t) g.out_dim;
            for (int f = 0; f < B_sub; ++f) {
                const std::string& op = out_paths[(size_t) (b0 + f)];
                std::FILE* fp = std::fopen(op.c_str(), "wb");
                if (!fp) { err = "cannot write " + op; return false; }
                const int32_t hdr[5] = {0x31455653, M_frame, nx, ny, g.out_dim};
                const bool ok = std::fwrite(hdr, sizeof hdr, 1, fp) == 1 &&
                                std::fwrite(rows.data() + (size_t) f * frame_floats, sizeof(float) * (size_t) g.out_dim, (size_t) M_frame, fp) == (size_t) M_frame;
                std::fclose(fp);
                if (!ok) { err = "short write to " + op; return false; }
            }

            if (prof) {
                const double sub_ms = pt[0] + pt[1] + pt[2] + pt[3] + pt[4] + pt[5] + pt[6] + pt[7];
                std::fprintf(stderr, "vit-stream-prof GPU%d B=%d N=%d fa=%d (pinned=%d/%d): prep %.1f, h2d+pm %.1f, patch %.1f, ln+qkv %.1f, attn %.1f, o %.1f, ffn %.1f, merger %.1f, d2h %.1f, gpu %.1f ms\n",
                             device, B_sub, N_frame, use_fa ? 1 : 0, w_pinned ? 1 : 0, fixed_pinned ? 1 : 0,
                             prep_ms_log, pt[0], pt[1], pt[2], pt[3], pt[4], pt[5], pt[6], pt[7], sub_ms);
            }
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
    const int nx = (img.w / g.patch) / 2, ny = (img.h / g.patch) / 2;
    const double prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

    std::vector<PreparedImage> imgs(1);
    imgs[0] = std::move(img);
    std::vector<std::string> outs = {out_sve_path};
    std::vector<int> n_outs;
    if (!m.encode_same_grid_group(imgs, outs, device, buf0, bytes0, buf1, bytes1, prep_ms, n_outs, err)) return false;

    n_out = n_outs[0];
    nx_out = nx;
    ny_out = ny;
    ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return true;
}

bool VitGpuStream::encode_batch(const std::vector<std::string>& img_paths, const std::vector<std::string>& out_sve_paths,
                                int min_tokens, int max_tokens,
                                int device, void* buf0, size_t bytes0, void* buf1, size_t bytes1,
                                std::vector<int>& n_outs, double& ms_out, std::string& err) {
    Impl& m = *impl_;
    if (!m.is_loaded) { err = "VitGpuStream not loaded"; return false; }
    if (!buf0 || !buf1 || bytes0 == 0 || bytes1 == 0) { err = "VitGpuStream: no idle GPU scratch available"; return false; }
    if (img_paths.size() != out_sve_paths.size() || img_paths.empty()) {
        err = "VitGpuStream: invalid batch arguments";
        return false;
    }
    const auto t_start = std::chrono::steady_clock::now();
    const size_t n_imgs = img_paths.size();
    const VitGeometry& g = m.g;

    // 1. Decode + smart-resize all images in parallel across CPU cores
    std::vector<PreparedImage> prepped(n_imgs);
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> failed{false};
    std::mutex err_mu;
    std::string first_err;
    auto prep_worker = [&](bool is_worker) {
#if defined(__linux__)
        if (is_worker) {
            // strata pins the main host thread to core 0; widen affinity ONLY on spawned worker threads
            // so multi-frame JPEG/PNG decode + resize runs across all cores without unpinning the main thread.
            cpu_set_t full;
            CPU_ZERO(&full);
            const unsigned ncpu = std::min<unsigned>(CPU_SETSIZE, std::max(1u, std::thread::hardware_concurrency()));
            for (unsigned c = 0; c < ncpu; ++c) CPU_SET(c, &full);
            (void) sched_setaffinity(0, sizeof(full), &full);
        }
#else
        (void) is_worker;
#endif
        for (;;) {
            const size_t i = next_idx.fetch_add(1);
            if (i >= n_imgs || failed.load(std::memory_order_relaxed)) return;
            ImageU8 src;
            PreparedImage img;
            std::string lerr;
            if (!image_load_file(img_paths[i], src, lerr)) {
                lerr = "cannot read the image " + img_paths[i];
            } else if (!prepare_image(src, g, min_tokens, max_tokens, img, lerr)) {
                lerr = "the image could not be preprocessed (" + lerr + ")";
            } else {
                const int n_expect = (img.w / g.align()) * (img.h / g.align());
                if (max_tokens > 0 && n_expect > max_tokens + max_tokens / 8) {
                    lerr = "the picture became " + std::to_string(n_expect) + " image tokens, over the limit of " + std::to_string(max_tokens);
                }
            }
            if (!lerr.empty()) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.empty()) first_err = lerr;
                failed.store(true, std::memory_order_relaxed);
                return;
            }
            prepped[i] = std::move(img);
        }
    };
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const unsigned n_prep = (unsigned) std::min<size_t>(n_imgs, std::min<unsigned>(8u, hw));
    if (n_prep > 1) {
        std::vector<std::thread> pool;
        for (unsigned t = 1; t < n_prep; ++t) pool.emplace_back(prep_worker, true);
        prep_worker(false);
        for (auto& t : pool) t.join();
    } else {
        prep_worker(false);
    }
    if (failed.load()) { err = first_err; return false; }
    const double prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();

    // 2. Group frames by identical (w, h) so each group shares one PCIe ViT weight stream
    std::map<std::pair<int, int>, std::vector<size_t>> groups;
    for (size_t i = 0; i < n_imgs; ++i)
        groups[{prepped[i].w, prepped[i].h}].push_back(i);

    n_outs.assign(n_imgs, 0);
    for (auto& kv : groups) {
        const auto& idxs = kv.second;
        std::vector<PreparedImage> g_imgs;
        std::vector<std::string> g_outs;
        g_imgs.reserve(idxs.size());
        g_outs.reserve(idxs.size());
        for (size_t idx : idxs) {
            g_imgs.push_back(std::move(prepped[idx]));
            g_outs.push_back(out_sve_paths[idx]);
        }
        std::vector<int> g_n;
        if (!m.encode_same_grid_group(g_imgs, g_outs, device, buf0, bytes0, buf1, bytes1, prep_ms, g_n, err))
            return false;
        for (size_t k = 0; k < idxs.size(); ++k) n_outs[idxs[k]] = g_n[k];
    }

    ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return true;
}

}  // namespace strata::vision
