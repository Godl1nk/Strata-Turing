// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#include "nc_kernels.cuh"
#include "nc_mmproj.hpp"
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"
#include "ncx/ncx_gdp_halo_plan.hpp"
#include "ncx/ncx_iq_codec.cuh"
#include "ncx/ncx_prefill_clamp.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <vector>
#ifdef __linux__
#include <unistd.h>
#endif

using namespace strata::nemochonk;

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x; std::memcpy(&x, &u, 4);
    return x;
}

static bool test_mxfp4_cpu_gpu_parity() {
    std::mt19937 rng(12345);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10)); // 2^-7 .. 2^2
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 result
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // GPU CUDA result
    __nv_bfloat16 *d_x, *d_inter;
    uint8_t *d_w1p, *d_w1s, *d_w2p, *d_w2s;
    const uint8_t **d_p1, **d_ps1, **d_p2, **d_ps2;
    int32_t* d_tok; float *d_wt, *d_out;
    cudaMalloc(&d_x, L * 2);
    cudaMalloc(&d_inter, I * 2);
    cudaMalloc(&d_w1p, w1p); cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_w2p, w2p); cudaMalloc(&d_w2s, w2s);
    cudaMalloc(&d_p1, 8); cudaMalloc(&d_ps1, 8); cudaMalloc(&d_p2, 8); cudaMalloc(&d_ps2, 8);
    cudaMalloc(&d_tok, 4); cudaMalloc(&d_wt, 4); cudaMalloc(&d_out, L * 4);

    cudaMemcpy(d_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* ps1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* ps2 = d_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    cudaMemcpy(d_p1, &p1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps1, &ps1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p2, &p2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps2, &ps2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, &wt0, 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, L * 4);

    nc_mxfp4_experts_gpu_batched(d_x, d_p1, d_ps1, d_p2, d_ps2, d_tok, d_wt, d_inter, d_out, 1, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(L);
    cudaMemcpy(gpu_out.data(), d_out, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = gpu_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] MXFP4 CPU(AVX2) vs GPU(CUDA): cos=%.7f max_abs=%.6f\n", cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_p1); cudaFree(d_ps1); cudaFree(d_p2); cudaFree(d_ps2);
    cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_out);
    return cos_sim > 0.99999;
}

static bool test_gdp_recurrence_parity() {
    // Compare GPU k_gdp_recurrence_128x16 against exact FP32 CPU reference on T=5, H=24, dk=128, dv=64, hh=3
    const int T = 5, H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto hq = rand_bf16((size_t)T * H * dk);
    auto hk = rand_bf16((size_t)T * H * hh * dk);
    auto hv = rand_bf16((size_t)T * H * hh * dv);
    auto hdec = rand_bf16((size_t)T * H);
    auto hbet = rand_bf16((size_t)T * H * hh);
    std::vector<float> hA(H), hdt(H);
    for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }

    // CPU exact reference
    std::vector<float> state((size_t)H * dv * dk, 0.0f);
    std::vector<float> ref_out((size_t)T * H * dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdec[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hk[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbet[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hv[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hq[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_out[(t * H + h) * dv + r] = o;
            }
        }
    }

    __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
    float *dA, *ddt, *dssm;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
    cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_out.size() * 2);
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, state.size() * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemset(dssm, 0, state.size() * 4);

    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_bf16(ref_out.size());
    cudaMemcpy(gpu_bf16.data(), dout, ref_out.size() * 2, cudaMemcpyDeviceToHost);

    double max_diff = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, (double)std::abs(bf16_to_f32(gpu_bf16[i]) - bf16_to_f32(f32_to_bf16(ref_out[i]))));
    }
    std::printf("[PASS/CHECK] GDP Householder=3 recurrence GPU vs CPU ref: max_abs=%.6f\n", max_diff);

    cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
    cudaFree(dA); cudaFree(ddt); cudaFree(dssm);
    return max_diff < 1e-2;
}

static bool test_dsa_radix_topk_and_mqa() {
    // Test DSA indexer top-K selection when seq_len (2500) > topk (2048)
    const int seq_len = 2500, topk = 2048, idx_h = 4, idx_d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq(idx_h * idx_d), hw(idx_h), hk(seq_len * idx_d);
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : hk) x = f32_to_bf16(nd(rng));

    // CPU exact scores & top-2048 set
    float w_scale = 1.0f / std::sqrt((float)(idx_h * idx_d));
    std::vector<std::pair<float, int>> sc(seq_len);
    for (int j = 0; j < seq_len; ++j) {
        float tot = 0;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_d; ++d) dot += bf16_to_f32(hq[h * idx_d + d]) * bf16_to_f32(hk[j * idx_d + d]);
            tot += (bf16_to_f32(hw[h]) * w_scale) * std::max(0.0f, dot);
        }
        sc[j] = {tot, j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float ref_min_topk = sc[topk - 1].first;

    __nv_bfloat16 *dq, *dw, *dk;
    float* dsc; int32_t* dtk;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, seq_len * 4); cudaMalloc(&dtk, topk * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtk, seq_len - 1, 1, idx_h, idx_d, topk, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> gpu_idx(topk);
    std::vector<float> gpu_sc(seq_len);
    cudaMemcpy(gpu_idx.data(), dtk, topk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_sc.data(), dsc, seq_len * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < topk; ++i) {
        int id = gpu_idx[i];
        if (id < 0 || id >= seq_len || gpu_sc[id] + 1e-4f < ref_min_topk) bad++;
    }
    std::printf("[PASS/CHECK] DSA Lightning Indexer top-2048 over %d tokens: bad=%d\n", seq_len, bad);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtk);
    return bad == 0;
}


static bool test_fp8_block32_linear() {
    // Test native FP8-E4M3FN block-32 UE8M0 CUDA GEMV (M=1) and GEMM (M=8) against exact CPU reference!
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(4242);
    std::vector<uint8_t> h_fp8(N * K), h_e8m0(N * (K / 32));
    for (auto& b : h_fp8) {
        uint8_t u = (uint8_t)(rng() & 0xFF);
        if ((u & 0x7F) == 0x7F) u = 0x7E; // avoid E4M3FN NaN
        b = u;
    }
    for (auto& b : h_e8m0) b = (uint8_t)(122 + (rng() % 8));

    auto fp8_to_f32 = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) { float v = (float)m / 512.0f; return (b & 0x80u) ? -v : v; }
        uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    auto e8m0_f32 = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float f; std::memcpy(&f, &bits, 4); return f;
    };

    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = fp8_to_f32(h_fp8[n * K + k]) * e8m0_f32(h_e8m0[n * (K / 32) + (k / 32)]);
                acc += bf16_to_f32(h_a[m * K + k]) * w;
            }
            ref[m * N + n] = acc;
        }
    }

    cublasHandle_t handle; cublasCreate(&handle);
    __nv_bfloat16 *da, *ddeq; uint8_t *dw, *ds; float *dc;
    cudaMalloc(&da, M * K * 2); cudaMalloc(&ddeq, ((size_t)N * K + (size_t)M * (K + N)) * 4);
    cudaMalloc(&dw, N * K); cudaMalloc(&ds, N * (K / 32)); cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{}; W.qtype = NcQuantType::FP8_B32; W.fp8 = dw; W.e8m0 = ds; W.N = N; W.K = K; W.is_fp8 = true;
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g1(N);
    cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=6 GEMV path with scratch=nullptr (verifies --mtp-depth 5 never touches d_fp8_deq!)
    nc_linear_f32(handle, da, W, dc, 6, nullptr, 0);
    cudaDeviceSynchronize();
    std::vector<float> g6(6 * N);
    cudaMemcpy(g6.data(), dc, 6 * N * 4, cudaMemcpyDeviceToHost);
    double dot6 = 0, na6 = 0, nb6 = 0;
    for (int i = 0; i < 6 * N; ++i) { dot6 += g6[i]*ref[i]; na6 += g6[i]*g6[i]; nb6 += ref[i]*ref[i]; }
    double cos6 = dot6 / (std::sqrt(na6 * nb6) + 1e-12);

    // M=8 GEMM dequant+cuBLAS path (both FP32 and BF16 output)
    const size_t deq_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0, nullptr, nullptr, deq_elems);
    __nv_bfloat16* dc_bf16 = nullptr;
    cudaMalloc(&dc_bf16, M * N * 2);
    nc_linear(handle, da, W, dc_bf16, M, ddeq, 0, nullptr, nullptr, deq_elems);
    cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    std::vector<uint16_t> g8b(M * N);
    cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g8b.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0, dotb = 0, nab = 0;
    for (int i = 0; i < M * N; ++i) {
        dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i];
        float bv = bf16_to_f32(g8b[i]);
        dotb += bv*ref[i]; nab += bv*bv;
    }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);
    double cos8b = dotb / (std::sqrt(nab * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMV(M=6,null-scratch) cos=%.7f | GEMM(M=8) f32=%.7f bf16=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos6, cos8, cos8b);
    cudaFree(da); cudaFree(ddeq); cudaFree(dw); cudaFree(ds); cudaFree(dc); cudaFree(dc_bf16);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos6 > 0.99999) && (cos8 > 0.99999) && (cos8b > 0.9999);
}

static bool test_grouped_cpu_mxfp4() {
    // Verify grouped 5-token AVX2 MXFP4 matches 5 independent single-token calls bit-for-bit!
    std::mt19937 rng(31415);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 6));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat(T * L);
    for (auto& x : lat) x = nd(rng);

    CpuMxfp4Pool pool(4);
    std::vector<float> out_single(T * L, 0.0f), out_grp(T * L, 0.0f);
    std::vector<CpuExpertTask> tasks(T);
    CpuExpertGroup grp;
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = T;
    for (int t = 0; t < T; ++t) {
        float w = 0.2f * (t + 1);
        tasks[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat.data() + t * L, w, t};
        grp.token_idx[t] = t;
        grp.weight[t] = w;
    }
    pool.run_tasks(tasks.data(), T, out_single.data(), T, L, I, 16.0f);
    pool.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, 16.0f);

    double max_d = 0, nrm = 0;
    for (int i = 0; i < T * L; ++i) { max_d = std::max(max_d, (double)std::abs(out_single[i] - out_grp[i])); nrm += out_single[i]*out_single[i]; }
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok AVX2 MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n", rel, max_d);
    return rel < 1e-5;
}

static bool test_grouped_gpu_vs_cpu_mxfp4() {
    // Verify 0B-SMEM uint4 grouped GPU MXFP4 (w1 8-lane + w2 32-lane) matches AVX2 CPU ref across 5 tokens!
    std::mt19937 rng(27182);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 5));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat_f32(T * L);
    std::vector<__nv_bfloat16> lat_bf16(T * L);
    for (int i = 0; i < T * L; ++i) {
        lat_bf16[i] = __float2bfloat16(nd(rng));
        lat_f32[i] = __bfloat162float(lat_bf16[i]);
    }

    std::vector<int32_t> tok_ids = {0, 1, 2, 3, 4};
    std::vector<float> wts = {0.35f, 0.50f, 0.65f, 0.80f, 0.95f};

    CpuMxfp4Pool pool(4);
    CpuExpertGroup cg;
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = w1p.data(); cg.w1_scale = w1s.data();
    cg.w2_packed = w2p.data(); cg.w2_scale = w2s.data();
    cg.count = T;
    for (int t = 0; t < T; ++t) { cg.token_idx[t] = tok_ids[t]; cg.weight[t] = wts[t]; }
    std::vector<float> cpu_out(T * L, 0.0f);
    pool.run_groups(&cg, 1, lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *dlat, *dinter;
    int32_t *dtoks;
    float *dwts, *daccum;
    GpuExpertGroup *dgrp;
    cudaMalloc(&dw1p, w1p.size()); cudaMalloc(&dw1s, w1s.size());
    cudaMalloc(&dw2p, w2p.size()); cudaMalloc(&dw2s, w2s.size());
    cudaMalloc(&dlat, T * L * 2); cudaMalloc(&dinter, T * I * 2);
    cudaMalloc(&dtoks, T * 4); cudaMalloc(&dwts, T * 4); cudaMalloc(&daccum, T * L * 4);
    cudaMalloc(&dgrp, sizeof(GpuExpertGroup));
    cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dlat, lat_bf16.data(), T * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, tok_ids.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwts, wts.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemset(daccum, 0, T * L * 4);
    GpuExpertGroup hgrp{dw1p, dw1s, dw2p, dw2s, 0, T};
    cudaMemcpy(dgrp, &hgrp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_experts_gpu_grouped(dlat, dgrp, 1, dtoks, dwts, dinter, daccum, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(T * L);
    cudaMemcpy(gpu_out.data(), daccum, T * L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_d = 0;
    for (int i = 0; i < T * L; ++i) {
        dot += (double)cpu_out[i] * gpu_out[i];
        na  += (double)cpu_out[i] * cpu_out[i];
        nb  += (double)gpu_out[i] * gpu_out[i];
        max_d = std::max(max_d, (double)std::abs(cpu_out[i] - gpu_out[i]));
    }
    double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok GPU(0B-smem uint4) vs CPU MXFP4: cos=%.7f max_abs=%.6f\n", cos_v, max_d);
    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(dlat); cudaFree(dinter); cudaFree(dtoks); cudaFree(dwts); cudaFree(daccum); cudaFree(dgrp);
    return cos_v > 0.999999;
}

static bool test_sk_gpu_vs_cpu_parity() {
    // Verify native CUDA fwht64 + Q8_1_G64 + STRATA_DP4A S4_K/S3_K/S2_K against Strata CPU sk_codecs.cpp!
    std::mt19937 rng(7777);
    const int N = 128, K = 1536; // Flash-422B exact latent_dim=1536 (6 superblocks of 256)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(K);
    for (auto& v : x) v = nd(rng);

    std::vector<float> rot(K);
    std::vector<strata::quant::sk::BlockQ8_1_G64> xq_cpu(K / 64);
    strata::quant::sk::fwht64_f32(x.data(), rot.data(), K);
    strata::quant::sk::quantize_q8_1_g64(rot.data(), xq_cpu.data(), K);

    float *dx, *dout;
    NcBlockQ8_1_G64* dxq;
    cudaMalloc(&dx, K * 4);
    cudaMalloc(&dxq, (K / 64) * sizeof(NcBlockQ8_1_G64));
    cudaMalloc(&dout, N * 4);
    cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
    nc_fwht64_quant_q8_1_gpu(dx, dxq, 1, K, 0);

    bool all_ok = true;
    const int bits_list[3] = {4, 3, 2};
    const strata::quant::sk::SkCode codes[3] = {
        strata::quant::sk::SkCode::S4_K, strata::quant::sk::SkCode::S3_K, strata::quant::sk::SkCode::S2_K
    };
    for (int ci = 0; ci < 3; ++ci) {
        size_t sb = strata::quant::sk::superblock_bytes(codes[ci]);
        std::vector<uint8_t> w((size_t)N * (K / 256) * sb);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < K / 256; ++s) {
                uint8_t* blk = w.data() + ((size_t)r * (K / 256) + s) * sb;
                __half dh = __float2half(0.15f + 0.02f * (rng() % 10));
                std::memcpy(blk, &dh, 2);
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(40 + (rng() % 200));
                for (size_t j = 6; j < sb; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
            }
        }
        std::vector<float> ref(N);
        for (int r = 0; r < N; ++r) {
            ref[r] = strata::quant::sk::dot_sk_q8_1_row(w.data() + (size_t)r * (K / 256) * sb, codes[ci], xq_cpu.data(), K);
        }
        uint8_t* dw;
        cudaMalloc(&dw, w.size());
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        nc_sk_gemv_gpu(dw, bits_list[ci], dxq, dout, N, K, 0);
        cudaDeviceSynchronize();
        std::vector<float> got(N);
        cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw);

        double dot = 0, na = 0, nb = 0, md = 0;
        for (int r = 0; r < N; ++r) {
            dot += (double)ref[r] * got[r];
            na += (double)ref[r] * ref[r];
            nb += (double)got[r] * got[r];
            md = std::max(md, (double)std::abs(ref[r] - got[r]));
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[PASS/CHECK] CUDA S%d_K (fwht64+DP4A) vs CPU sk_codecs: cos=%.7f max_abs=%.6f\n", bits_list[ci], cos_v, md);
        if (cos_v < 0.99999) all_ok = false;
    }
    cudaFree(dx); cudaFree(dxq); cudaFree(dout);
    return all_ok;
}

static bool test_parallel_moe_router() {
    // Verify 256-thread parallel k_moe_router_topk_par matches CPU ref bit-for-bit in score AND logit bias spaces!
    std::mt19937 rng(999);
    const int T = 4, E = 512, K = 10;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);
    // Inject an exact tie to verify smaller-index deterministic tie-breaking!
    logits[10] = logits[400] = 3.0f;
    bias[10] = bias[400] = 0.0f;

    float *dl, *db, *dw;
    int32_t *di;
    cudaMalloc(&dl, T * E * 4); cudaMalloc(&db, E * 4);
    cudaMalloc(&di, T * K * 4); cudaMalloc(&dw, T * K * 4);
    cudaMemcpy(dl, logits.data(), T * E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool score_space = (mode == 0);
        nc_moe_router_topk(dl, db, di, dw, T, E, K, 3.16f, score_space, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> gids(T * K);
        std::vector<float> gwts(T * K);
        cudaMemcpy(gids.data(), di, T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gwts.data(), dw, T * K * 4, cudaMemcpyDeviceToHost);

        int mismatches = 0;
        double max_wd = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> keys(E);
            std::vector<float> sc(E);
            for (int e = 0; e < E; ++e) {
                float lg = logits[t * E + e];
                sc[e] = 1.0f / (1.0f + std::exp(-lg));
                keys[e] = {score_space ? (sc[e] + bias[e]) : (lg + bias[e]), -e};
            }
            std::sort(keys.begin(), keys.end(), std::greater<>());
            float sw = 0;
            for (int k = 0; k < K; ++k) sw += sc[-keys[k].second];
            for (int k = 0; k < K; ++k) {
                int re = -keys[k].second;
                float rw = sc[re] * (3.16f / sw);
                if (gids[t * K + k] != re) mismatches++;
                max_wd = std::max(max_wd, (double)std::abs(gwts[t * K + k] - rw));
            }
        }
        std::printf("[PASS/CHECK] Parallel MoE router (%s bias): id_mismatch=%d max_w_diff=%.2e\n",
                    score_space ? "score" : "logit", mismatches, max_wd);
        if (mismatches > 0 || max_wd > 1e-5) ok = false;
    }
    cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw);
    return ok;
}

// Helper: fill deterministic valid blocks for any K-quant format (valid non-NaN/Inf FP16 scales!)
static uint16_t ut_f32_to_f16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_valid_kquant(NcQuantType qt, uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const size_t rb = nc_qtype_row_bytes(qt, K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.01f, 0.15f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)bd(rng);
        if (qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K) {
            const size_t sb_b = (qt == NcQuantType::Q4_K) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * sb_b;
                uint16_t d = ut_f32_to_f16(sd(rng)), dm = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &dm, 2);
            }
        } else if (qt == NcQuantType::Q6_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 210u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 208, &d, 2);
            }
        } else if (qt == NcQuantType::Q3_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 110u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 108, &d, 2);
            }
        } else if (qt == NcQuantType::Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * 34u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_0 || qt == NcQuantType::Q5_0) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_1 || qt == NcQuantType::Q5_1) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t m = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &m, 2);
            }
        } else if (qt == NcQuantType::Q2_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 84u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t dm = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 80, &d, 2);
                std::memcpy(p + 82, &dm, 2);
            }
        }
    }
}

static bool test_kquant_cuda_and_cpu_parity() {
    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    const NcQuantType qts[10] = {
        NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q5_K, NcQuantType::Q3_K, NcQuantType::Q8_0,
        NcQuantType::Q4_0, NcQuantType::Q4_1, NcQuantType::Q5_0, NcQuantType::Q5_1,
        NcQuantType::Q2_K
    };
    const int N = 128, K = 768;
    const int M_list[4] = {1, 4, 6, 16};
    bool ok = true;

    for (NcQuantType qt : qts) {
        const size_t rb = nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> h_w((size_t)N * rb);
        fill_valid_kquant(qt, h_w.data(), N, K, rng);

        // Reference FP32 weights
        std::vector<float> w_f32((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            nc_dq::dequant_row_f32(qt, h_w.data() + (size_t)n * rb, w_f32.data() + (size_t)n * K, K);
        }

        uint8_t *d_w = nullptr, *d_act = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_c_bf16 = nullptr, *d_deq = nullptr;
        float *d_c_f32 = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_a, 16 * K * 2);
        cudaMalloc(&d_c_bf16, 16 * N * 2);
        cudaMalloc(&d_c_f32, 16 * N * 4);
        cudaMalloc(&d_deq, ((size_t)N * K + 16 * (K + N)) * 4);
        cudaMalloc(&d_act, 6 * nc_act_img_col_bytes(K));

        NcLinearWeight lw;
        lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

        double min_cos = 1.0;
        for (int M : M_list) {
            if (M > 6 && qt != NcQuantType::Q4_K && qt != NcQuantType::Q6_K &&
                qt != NcQuantType::Q5_K && qt != NcQuantType::Q3_K && qt != NcQuantType::Q8_0) continue;
            std::vector<uint16_t> h_a((size_t)M * K);
            std::vector<float> a_f32((size_t)M * K);
            for (int i = 0; i < M * K; ++i) {
                h_a[i] = f32_to_bf16(dist(rng));
                a_f32[i] = bf16_to_f32(h_a[i]);
            }
            cudaMemcpy(d_a, h_a.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);

            // FP32 reference C = A @ W^T
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += (double)a_f32[m * K + k] * (double)w_f32[n * K + k];
                    ref[m * N + n] = (float)acc;
                }
            }

            nc_linear(cublas, d_a, lw, d_c_bf16, M, d_deq, nullptr, nullptr, d_act);
            nc_linear_f32(cublas, d_a, lw, d_c_f32, M, d_deq, nullptr, nullptr, d_act);
            cudaDeviceSynchronize();

            std::vector<uint16_t> g_bf16((size_t)M * N);
            std::vector<float> g_f32((size_t)M * N);
            cudaMemcpy(g_bf16.data(), d_c_bf16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g_f32.data(), d_c_f32, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            double dot1 = 0, na1 = 0, nb1 = 0, dot2 = 0, nb2 = 0;
            for (int i = 0; i < M * N; ++i) {
                double r = ref[i], b = bf16_to_f32(g_bf16[i]), f = g_f32[i];
                dot1 += r * b; na1 += r * r; nb1 += b * b;
                dot2 += r * f; nb2 += f * f;
            }
            double c1 = dot1 / (std::sqrt(na1 * nb1) + 1e-12);
            double c2 = dot2 / (std::sqrt(na1 * nb2) + 1e-12);
            min_cos = std::min(min_cos, std::min(c1, c2));
        }

        // Also test Batched (T=1), Shared-Memory 8-Warp Grouped (T=5), and CPU AVX2 MoE on (qt, qt)!
        const int L = 768, I = 1024, T = 5;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(qt, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(qt, I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        fill_valid_kquant(qt, hw1.data(), I, L, rng);
        fill_valid_kquant(qt, hw2.data(), L, I, rng);

        std::vector<uint16_t> h_lat_bf16((size_t)T * L);
        std::vector<float> h_lat_f32((size_t)T * L), cpu_out((size_t)T * L, 0.0f);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf16[i] = f32_to_bf16(dist(rng) * 0.5f);
            h_lat_f32[i] = bf16_to_f32(h_lat_bf16[i]);
        }

        CpuExpertGroup cg;
        cg.fmt = ExpertFmt::KQUANT; cg.w1_qtype = qt; cg.w2_qtype = qt;
        cg.w1_packed = hw1.data(); cg.w2_packed = hw2.data();
        cg.count = T;
        for (int t = 0; t < T; ++t) { cg.token_idx[t] = t; cg.weight[t] = 0.7f + 0.1f * t; }
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_acc = nullptr, *d_wt = nullptr;
        int32_t *d_tok = nullptr;
        GpuExpertGroup *d_grp = nullptr;
        const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
        cudaMalloc(&dw1, w1b); cudaMalloc(&dw2, w2b);
        cudaMemcpy(dw1, hw1.data(), w1b, cudaMemcpyHostToDevice);
        cudaMemcpy(dw2, hw2.data(), w2b, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)T * I * 2);
        cudaMalloc(&d_acc, (size_t)T * L * 4);
        cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I));
        cudaMalloc(&d_tok, (size_t)T * 4);
        cudaMalloc(&d_wt, (size_t)T * 4);
        cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
        cudaMalloc(&d_p1, sizeof(void*)); cudaMalloc(&d_p2, sizeof(void*));

        // 1) Shared-memory 8-warp grouped MoE (T=5)
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, cg.token_idx, (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, cg.weight, (size_t)T * 4, cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_grouped(qt, qt, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_glat_q8, d_inter_q8, d_acc, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_grp((size_t)T * L);
        cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);

        // 2) Batched MoE (T=1, tok 0)
        cudaMemset(d_acc, 0, (size_t)L * 4);
        const uint8_t* p1v = dw1; const uint8_t* p2v = dw2;
        cudaMemcpy(d_p1, &p1v, sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2, &p2v, sizeof(void*), cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_batched(qt, qt, d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_inter_q8, d_acc, 1, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_bat(L);
        cudaMemcpy(gpu_bat.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dg = 0, na = 0, nb = 0, db = 0, na0 = 0, nb0 = 0;
        for (int i = 0; i < T * L; ++i) {
            dg += (double)cpu_out[i] * (double)gpu_grp[i];
            na += (double)cpu_out[i] * (double)cpu_out[i];
            nb += (double)gpu_grp[i] * (double)gpu_grp[i];
        }
        for (int i = 0; i < L; ++i) {
            db += (double)cpu_out[i] * (double)gpu_bat[i];
            na0 += (double)cpu_out[i] * (double)cpu_out[i];
            nb0 += (double)gpu_bat[i] * (double)gpu_bat[i];
        }
        double cos_grp = dg / (std::sqrt(na * nb) + 1e-12);
        double cos_bat = db / (std::sqrt(na0 * nb0) + 1e-12);
        std::printf("[PASS/CHECK] K-Quant %-4s CUDA(M=1/4/6/16) min_cos=%.7f | MoE batched=%.7f smem_grp5=%.7f\n",
                    nc_qtype_name(qt), min_cos, cos_bat, cos_grp);
        if (min_cos < 0.999 || cos_bat < 0.999 || cos_grp < 0.999) ok = false;

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf16); cudaFree(d_c_f32); cudaFree(d_deq); cudaFree(d_act);
        cudaFree(dw1); cudaFree(dw2); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc);
        cudaFree(d_lat_q8); cudaFree(d_glat_q8); cudaFree(d_inter_q8); cudaFree(d_tok); cudaFree(d_wt);
        cudaFree(d_grp); cudaFree(d_p1); cudaFree(d_p2);
    }
    cublasDestroy(cublas);
    return ok;
}

static bool test_fused_q8_epilogues() {
    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int H = 3072, R = 3;
    const size_t q8_bytes = nc_act_img_col_bytes(H);

    std::vector<float> h_streams(R * H), h_rp = {0.4f, 0.35f, 0.25f}, h_f32(H);
    std::vector<uint16_t> h_nw(H), h_nb(H), h_bf(H);
    for (int i = 0; i < R * H; ++i) h_streams[i] = dist(rng);
    for (int i = 0; i < H; ++i) {
        h_f32[i] = dist(rng);
        h_nw[i]  = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
        h_nb[i]  = f32_to_bf16(0.1f * dist(rng));
        h_bf[i]  = f32_to_bf16(dist(rng));
    }

    float *d_streams = nullptr, *d_rp = nullptr, *d_f32 = nullptr;
    __nv_bfloat16 *d_nw = nullptr, *d_nb = nullptr, *d_in = nullptr, *d_out = nullptr;
    uint8_t *d_q8_fused = nullptr, *d_q8_ref = nullptr;
    cudaMalloc(&d_streams, R * H * 4); cudaMalloc(&d_rp, R * 4); cudaMalloc(&d_f32, H * 4);
    cudaMalloc(&d_nw, H * 2); cudaMalloc(&d_nb, H * 2); cudaMalloc(&d_in, H * 2); cudaMalloc(&d_out, H * 2);
    cudaMalloc(&d_q8_fused, q8_bytes); cudaMalloc(&d_q8_ref, q8_bytes);
    cudaMemcpy(d_streams, h_streams.data(), R * H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f32, h_f32.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nb, h_nb.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in, h_bf.data(), H * 2, cudaMemcpyHostToDevice);

    auto compare = [&](const char* label) -> bool {
        cudaDeviceSynchronize();
        std::vector<uint8_t> a(q8_bytes), b(q8_bytes);
        cudaMemcpy(a.data(), d_q8_fused, q8_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_q8_ref, q8_bytes, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t i = 0; i < q8_bytes; ++i) if (a[i] != b[i]) bad++;
        if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s: byte_diff=%d\n", label, bad);
        return bad == 0;
    };

    bool ok = true;
    nc_wide_read_rmsnorm(d_streams, d_rp, d_nw, d_out, 1, H, R, 1e-5f, nullptr, true, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("wide_read_rmsnorm");

    nc_layernorm_bf16(d_in, d_nw, d_nb, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("layernorm_bf16");

    nc_rmsnorm_f32_to_bf16(d_f32, d_nw, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("rmsnorm_f32_to_bf16");

    cudaMemcpy(d_out, h_bf.data(), H * 2, cudaMemcpyHostToDevice);
    nc_clamped_relu2_inplace(d_out, H, 16.0f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("clamped_relu2");

    nc_bf16_to_f32(d_in, d_f32, H, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_in, d_q8_ref, 1, H, nullptr);
    ok &= compare("bf16_to_f32");

    // Multi-token T=3 fused Q8_1 parity (MTP verify batching)
    {
        const int Tm = 3;
        std::vector<float> h_st3((size_t)Tm * R * H), h_f3((size_t)Tm * H);
        std::vector<uint16_t> h_bf3((size_t)Tm * H);
        for (auto& x : h_st3) x = dist(rng);
        for (auto& x : h_bf3) x = f32_to_bf16(dist(rng));
        float *dst3 = nullptr, *df3 = nullptr;
        __nv_bfloat16 *din3 = nullptr, *dout3 = nullptr;
        uint8_t *dqf3 = nullptr, *dqr3 = nullptr;
        cudaMalloc(&dst3, h_st3.size() * 4); cudaMalloc(&df3, h_f3.size() * 4);
        cudaMalloc(&din3, h_bf3.size() * 2); cudaMalloc(&dout3, h_bf3.size() * 2);
        cudaMalloc(&dqf3, Tm * q8_bytes);    cudaMalloc(&dqr3, Tm * q8_bytes);
        cudaMemcpy(dst3, h_st3.data(), h_st3.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(din3, h_bf3.data(), h_bf3.size() * 2, cudaMemcpyHostToDevice);
        auto cmp3 = [&](const char* label) -> bool {
            cudaDeviceSynchronize();
            std::vector<uint8_t> a(Tm * q8_bytes), b(Tm * q8_bytes);
            cudaMemcpy(a.data(), dqf3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dqr3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            int bad = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) bad++;
            if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s (T=3): byte_diff=%d\n", label, bad);
            return bad == 0;
        };
        nc_wide_read_rmsnorm(dst3, d_rp, d_nw, dout3, Tm, H, R, 1e-5f, nullptr, true, dqf3);
        nc_quant_bf16_to_act_img(dout3, dqr3, Tm, H, nullptr);
        ok &= cmp3("wide_read_rmsnorm_T3");
        nc_bf16_to_f32(din3, df3, (int64_t)Tm * H, nullptr, dqf3, H);
        nc_quant_bf16_to_act_img(din3, dqr3, Tm, H, nullptr);
        ok &= cmp3("bf16_to_f32_T3");
        cudaFree(dst3); cudaFree(df3); cudaFree(din3); cudaFree(dout3); cudaFree(dqf3); cudaFree(dqr3);
    }

    std::printf("[PASS/CHECK] Fused Q8_1 epilogues (7 kernels vs standalone): %s\n", ok ? "0 byte diff" : "MISMATCH");
    cudaFree(d_streams); cudaFree(d_rp); cudaFree(d_f32);
    cudaFree(d_nw); cudaFree(d_nb); cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_q8_fused); cudaFree(d_q8_ref);
    return ok;
}

static bool test_mqa16_and_256k_dsa_topk() {
    std::mt19937 rng(99123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;

    // 1) Shared-KV 16-warp MQA FlashAttention (n_splits=1 @ kv=64 AND n_splits=32 @ kv=1024 + fused Q8_1!)
    const int n_heads = 16, D = 256;
    for (int kv_len : {64, 1024}) {
        std::vector<uint16_t> hq(n_heads * D), hk(kv_len * D), hv(kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));

        std::vector<float> ref(n_heads * D, 0.0f);
        const float sc = 1.0f / std::sqrt((float)D);
        for (int h = 0; h < n_heads; ++h) {
            std::vector<float> scores(kv_len);
            float mx = -1e30f;
            for (int j = 0; j < kv_len; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d) s += (double)bf16_to_f32(hq[h * D + d]) * (double)bf16_to_f32(hk[j * D + d]);
                scores[j] = (float)s * sc;
                mx = std::max(mx, scores[j]);
            }
            double lsum = 0;
            for (int j = 0; j < kv_len; ++j) { scores[j] = std::exp(scores[j] - mx); lsum += scores[j]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int j = 0; j < kv_len; ++j) acc += (double)scores[j] * (double)bf16_to_f32(hv[j * D + d]);
                ref[h * D + d] = (float)(acc / lsum);
            }
        }

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        float *dso = nullptr, *dsml = nullptr;
        uint8_t *dq8_f = nullptr, *dq8_r = nullptr;
        const size_t q8b = nc_act_img_col_bytes(n_heads * D);
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2); cudaMalloc(&dout, hq.size() * 2);
        cudaMalloc(&dso, 64 * n_heads * D * 4); cudaMalloc(&dsml, 64 * n_heads * 2 * 4);
        cudaMalloc(&dq8_f, q8b); cudaMalloc(&dq8_r, q8b);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, nullptr, 2048, dout, dso, dsml, kv_len - 1, 1, n_heads, D, nullptr,
                         (kv_len >= 512) ? dq8_f : nullptr);
        if (kv_len >= 512) nc_quant_bf16_to_act_img(dout, dq8_r, 1, n_heads * D, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> gout(n_heads * D);
        cudaMemcpy(gout.data(), dout, gout.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < n_heads * D; ++i) {
            double a = ref[i], b = bf16_to_f32(gout[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
        int q8_bad = 0;
        if (kv_len >= 512) {
            std::vector<uint8_t> a(q8b), b(q8b);
            cudaMemcpy(a.data(), dq8_f, q8b, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dq8_r, q8b, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < q8b; ++i) if (a[i] != b[i]) q8_bad++;
        }
        std::printf("[PASS/CHECK] MQA-16 Shared-KV (kv=%4d): cos=%.7f q8_byte_diff=%d\n", kv_len, cos_s, q8_bad);
        if (cos_s < 0.9999 || q8_bad != 0) ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
        cudaFree(dso); cudaFree(dsml); cudaFree(dq8_f); cudaFree(dq8_r);
    }

    // 2) Deterministic batched multi-block 11-bit parallel radix Top-2048 over 65,536 tokens (T=1, 4, 6 + heavy ties)
    //    AND batched shared-key DSA indexer (T=4, 6) bit-exact vs single-row T=1.
    const int KV = 65536, IH = 4, ID = 128, TOPK = 2048;
    const size_t ROW_SCR = (size_t)2180 + (size_t)KV;
    std::vector<uint16_t> hq((size_t)6 * IH * ID), hw((size_t)6 * IH), hk((size_t)KV * ID);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
    for (auto& x : hk) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float *dsc = nullptr, *dsc_ref = nullptr;
    int32_t *dtop = nullptr, *dtop_ref = nullptr;
    uint32_t *dscr = nullptr;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, (size_t)6 * KV * 4); cudaMalloc(&dsc_ref, (size_t)6 * KV * 4);
    cudaMalloc(&dtop, (size_t)6 * TOPK * 4); cudaMalloc(&dtop_ref, (size_t)6 * TOPK * 4);
    cudaMalloc(&dscr, (size_t)6 * ROW_SCR * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    for (int T : {1, 4, 6}) {
        const int pos0 = KV - T;
        nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop_ref, pos0, T, IH, ID, TOPK, nullptr, nullptr, false, false, KV, 0);
        nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop,     pos0, T, IH, ID, TOPK, nullptr, dscr,    false, false, KV, ROW_SCR);
        cudaDeviceSynchronize();

        std::vector<int32_t> gtop((size_t)T * TOPK), rtop((size_t)T * TOPK);
        cudaMemcpy(gtop.data(), dtop,     (size_t)T * TOPK * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(rtop.data(), dtop_ref, (size_t)T * TOPK * 4, cudaMemcpyDeviceToHost);

        int exact_bad = 0;
        for (int i = 0; i < T * TOPK; ++i) {
            if (gtop[(size_t)i] != rtop[(size_t)i]) ++exact_bad;
        }
        std::printf("[PASS/CHECK] 256K DSA batched deterministic radix Top-2048 (T=%d, KV=%d): exact_diff=%d\n",
                    T, KV, exact_bad);
        if (exact_bad != 0) ok = false;

        if (T > 1) {
            // Verify shared-key batched scorer matches T independent T=1 calls bit-for-bit!
            for (int r = 0; r < T; ++r) {
                nc_dsa_indexer_topk(dq + (size_t)r * IH * ID, dw + (size_t)r * IH, dk,
                                    dsc_ref + (size_t)r * KV, dtop_ref, pos0 + r, 1, IH, ID, TOPK,
                                    nullptr, nullptr, false, true, KV, 0);
            }
            cudaDeviceSynchronize();
            std::vector<uint32_t> sc_bat((size_t)T * KV), sc_ref((size_t)T * KV);
            cudaMemcpy(sc_bat.data(), dsc,     (size_t)T * KV * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(sc_ref.data(), dsc_ref, (size_t)T * KV * 4, cudaMemcpyDeviceToHost);
            int bit_diff = 0;
            for (int r = 0; r < T; ++r) {
                const int kv_len = pos0 + r + 1;
                for (int j = 0; j < kv_len; ++j) {
                    if (sc_bat[(size_t)r * KV + j] != sc_ref[(size_t)r * KV + j]) ++bit_diff;
                }
            }
            std::printf("[PASS/CHECK] DSA shared-key batched scorer vs T=1 (T=%d, KV=%d): bit_diff=%d\n",
                        T, KV, bit_diff);
            if (bit_diff != 0) ok = false;
        }
    }
    // Heavy-tie stress test: force ~50% of keys to identical zero/constant score so boundary bin has massive ties!
    {
        std::vector<uint16_t> hk_tie = hk;
        for (int j = 100; j < KV; j += 2) {
            for (int d = 0; d < ID; ++d) hk_tie[(size_t)j * ID + d] = hk_tie[(size_t)100 * ID + d];
        }
        cudaMemcpy(dk, hk_tie.data(), hk_tie.size() * 2, cudaMemcpyHostToDevice);
        const int T = 6, pos0 = KV - T;
        nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop_ref, pos0, T, IH, ID, TOPK, nullptr, nullptr, false, false, KV, 0);
        nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop,     pos0, T, IH, ID, TOPK, nullptr, dscr,    false, false, KV, ROW_SCR);
        cudaDeviceSynchronize();
        std::vector<int32_t> gtop((size_t)T * TOPK), rtop((size_t)T * TOPK);
        cudaMemcpy(gtop.data(), dtop,     (size_t)T * TOPK * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(rtop.data(), dtop_ref, (size_t)T * TOPK * 4, cudaMemcpyDeviceToHost);
        int tie_diff = 0;
        for (int i = 0; i < T * TOPK; ++i) if (gtop[(size_t)i] != rtop[(size_t)i]) ++tie_diff;
        std::printf("[PASS/CHECK] 256K DSA batched radix Top-2048 heavy-ties (T=6, KV=%d): exact_diff=%d\n", KV, tie_diff);
        if (tie_diff != 0) ok = false;
    }
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dsc_ref);
    cudaFree(dtop); cudaFree(dtop_ref); cudaFree(dscr);
    return ok;
}

static bool test_peer_direct_signal_mxfp4() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[SKIP] Peer Direct Signal MXFP4 test requires >= 2 GPU devices (found %d)\n", dev_count);
        return true;
    }

    bool ok = true;

    // 1) Bounded timeout + abort flag verification on GPU 0 (never hangs!)
    {
        cudaSetDevice(0);
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_abort = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_flag,  sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_abort, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to,    sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        uint32_t *d_flag = nullptr, *d_abort = nullptr, *d_to = nullptr;
        cudaHostGetDevicePointer(&d_flag,  (void*)h_flag,  0);
        cudaHostGetDevicePointer(&d_abort, (void*)h_abort, 0);
        cudaHostGetDevicePointer(&d_to,    (void*)h_to,    0);

        // Timeout test (5 ms) with unsignaled flag -> must exit with *h_to == 1
        *h_flag = 0; *h_abort = 0; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t to_res = *h_to;

        // Immediate abort test -> must exit with *h_to == 2
        *h_flag = 0; *h_abort = 1; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t ab_res = *h_to;

        const bool part1_ok = (to_res == 1u && ab_res == 2u);
        std::printf("[%s] Peer Direct Wait Timeout/Abort: timeout_flag=%u abort_flag=%u\n",
                    part1_ok ? "PASS/CHECK" : "FAIL", (unsigned)to_res, (unsigned)ab_res);
        if (!part1_ok) ok = false;

        cudaStreamDestroy(s);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_abort);
        cudaFreeHost((void*)h_to);
    }

    // 2) Test BOTH single-block L=768 (blocks=1) AND multi-block L=4096 (blocks=4 > 1)!
    for (int L : {768, 4096}) {
        std::mt19937 rng(424242u + (unsigned)L);
        const int I = (L == 768) ? 4096 : 1024;
        const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
        const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

        std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> exp_dist(118, 127);
        for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w2p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);
        for (auto& b : h_w2s) b = (uint8_t)exp_dist(rng);

        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        std::vector<uint16_t> h_x_bf16(L);
        std::vector<float> h_x_f32(L), cpu_out(L, 0.0f);
        for (int i = 0; i < L; ++i) {
            h_x_bf16[i] = f32_to_bf16(fdist(rng));
            h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
        }
        CpuExpertGroup cg{};
        cg.fmt = ExpertFmt::MXFP4;
        cg.w1_packed = h_w1p.data(); cg.w1_scale = h_w1s.data();
        cg.w2_packed = h_w2p.data(); cg.w2_scale = h_w2s.data();
        cg.count = 1; cg.token_idx[0] = 0; cg.weight[0] = 1.5f;
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_x_f32.data(), cpu_out.data(), 1, L, I, 16.0f);

        float* h_mapped_out = nullptr;
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_mapped_out, (size_t)L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        std::memset(h_mapped_out, 0, (size_t)L * sizeof(float));
        *h_flag = 0;
        *h_to = 0;

        cudaSetDevice(1);
        cudaStream_t peer_stream = nullptr, main_stream = nullptr;
        cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking);

        __nv_bfloat16 *p_x, *p_inter;
        uint8_t *p_w1p, *p_w1s, *p_w2p, *p_w2s;
        const uint8_t **p_p1, **p_ps1, **p_p2, **p_ps2;
        int32_t* p_tok; float *p_wt, *p_accum;
        int* p_blk_fin;
        cudaMalloc(&p_x, (size_t)L * 2); cudaMalloc(&p_inter, (size_t)I * 2);
        cudaMalloc(&p_w1p, w1p); cudaMalloc(&p_w1s, w1s);
        cudaMalloc(&p_w2p, w2p); cudaMalloc(&p_w2s, w2s);
        cudaMalloc(&p_p1, 8); cudaMalloc(&p_ps1, 8); cudaMalloc(&p_p2, 8); cudaMalloc(&p_ps2, 8);
        cudaMalloc(&p_tok, 4); cudaMalloc(&p_wt, 4); cudaMalloc(&p_accum, (size_t)L * 4);
        cudaMalloc(&p_blk_fin, sizeof(int));
        cudaMemset(p_blk_fin, 0, sizeof(int));
        cudaMemset(p_accum, 0, (size_t)L * 4);

        cudaMemcpy(p_x, h_x_bf16.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
        const uint8_t *pp1 = p_w1p, *pps1 = p_w1s, *pp2 = p_w2p, *pps2 = p_w2s;
        int32_t tok0 = 0; float wt0 = 1.5f;
        cudaMemcpy(p_p1, &pp1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps1, &pps1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_p2, &pp2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps2, &pps2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_tok, &tok0, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(p_wt, &wt0, 4, cudaMemcpyHostToDevice);

        float* d_out_peer = nullptr; uint32_t* d_flag_peer = nullptr;
        cudaHostGetDevicePointer(&d_out_peer, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_peer, (void*)h_flag, 0);

        cudaSetDevice(0);
        cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
        float* d_main_accum = nullptr;
        cudaMalloc(&d_main_accum, (size_t)L * 4);
        cudaMemset(d_main_accum, 0, (size_t)L * 4);
        float* d_out_main = nullptr; uint32_t* d_flag_main = nullptr; uint32_t* d_to_main = nullptr;
        cudaHostGetDevicePointer(&d_out_main, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_main, (void*)h_flag, 0);
        cudaHostGetDevicePointer(&d_to_main, (void*)h_to, 0);

        nc_wait_flag_ge(d_flag_main, 1u, main_stream, nullptr, 5000000000ULL, d_to_main);
        nc_add_f32(d_main_accum, d_out_main, L, main_stream);

        cudaSetDevice(1);
        nc_mxfp4_experts_gpu_batched(p_x, p_p1, p_ps1, p_p2, p_ps2, p_tok, p_wt, p_inter, p_accum, 1, L, I, 16.0f, peer_stream);
        nc_peer_copy_and_signal(p_accum, d_out_peer, L, p_blk_fin, d_flag_peer, 1u, peer_stream);

        cudaSetDevice(0);
        cudaStreamSynchronize(main_stream);
        std::vector<float> main_out(L);
        cudaMemcpy(main_out.data(), d_main_accum, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_diff = 0;
        for (int i = 0; i < L; ++i) {
            double a = cpu_out[i], b = main_out[i];
            dot += a * b; na += a * a; nb += b * b;
            max_diff = std::max(max_diff, std::abs(a - b));
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const uint32_t final_flag = *h_flag;
        const uint32_t to_flag = *h_to;
        const int blocks = std::max(1, ((L >> 2) + 255) / 256);
        std::printf("[PASS/CHECK] Peer Direct Signal MXFP4 (GPU1->GPU0, L=%d, blocks=%d): cos=%.7f max_abs=%.6f flag=%u timeout=%u\n",
                    L, blocks, cos_sim, max_diff, (unsigned)final_flag, (unsigned)to_flag);
        if (!(cos_sim > 0.99999 && final_flag == 1u && to_flag == 0u)) ok = false;

        cudaFree(d_main_accum);
        cudaStreamDestroy(main_stream);
        cudaSetDevice(1);
        cudaStreamSynchronize(peer_stream);
        cudaStreamDestroy(peer_stream);
        cudaFree(p_x); cudaFree(p_inter); cudaFree(p_w1p); cudaFree(p_w1s); cudaFree(p_w2p); cudaFree(p_w2s);
        cudaFree(p_p1); cudaFree(p_ps1); cudaFree(p_p2); cudaFree(p_ps2);
        cudaFree(p_tok); cudaFree(p_wt); cudaFree(p_accum); cudaFree(p_blk_fin);
        cudaFreeHost(h_mapped_out);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_to);
        cudaSetDevice(0);
    }
    return ok;
}

static bool test_q8_1_subnormal_zero() {
    bool ok = true;
    const int K = 256;
    const float sub = 1e-38f;
    const uint16_t sub_bf16 = f32_to_bf16(sub);

    // 1) K-quant Q8_1 activation image (nc_quant_bf16_to_act_img)
    {
        std::vector<uint16_t> h_in(K, sub_bf16);
        const size_t col_b = nc_act_img_col_bytes(K);
        const size_t dsz = nc_act_img_dsz(K);
        __nv_bfloat16* d_in = nullptr;
        uint8_t* d_img = nullptr;
        cudaMalloc(&d_in, (size_t)K * 2);
        cudaMalloc(&d_img, col_b);
        cudaMemcpy(d_in, h_in.data(), (size_t)K * 2, cudaMemcpyHostToDevice);
        nc_quant_bf16_to_act_img(d_in, d_img, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint8_t> h_img(col_b);
        cudaMemcpy(h_img.data(), d_img, col_b, cudaMemcpyDeviceToHost);
        const int nb = K / 32;
        const float* ds = reinterpret_cast<const float*>(h_img.data() + K);
        const float* ss = reinterpret_cast<const float*>(h_img.data() + K + dsz);
        int bad = 0;
        for (int i = 0; i < K; ++i) if (h_img[(size_t)i] != 0) bad++;
        for (int b = 0; b < nb; ++b) {
            if (!std::isfinite(ds[b]) || ds[b] != 0.0f || !std::isfinite(ss[b]) || ss[b] != 0.0f) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1 ActImg Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_img);
    }

    // 2) Strata S_K FWHT64 + Q8_1_G64 (nc_fwht64_quant_q8_1_gpu)
    {
        std::vector<float> h_in(K, sub);
        float* d_in = nullptr;
        NcBlockQ8_1_G64* d_out = nullptr;
        cudaMalloc(&d_in, (size_t)K * sizeof(float));
        cudaMalloc(&d_out, (size_t)(K / 64) * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_in, h_in.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
        nc_fwht64_quant_q8_1_gpu(d_in, d_out, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<NcBlockQ8_1_G64> h_out(K / 64);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        int bad = 0;
        for (const auto& blk : h_out) {
            if (!std::isfinite(blk.d) || blk.d != 0.0f || !std::isfinite(blk.s) || blk.s != 0.0f) bad++;
            for (int i = 0; i < 64; ++i) if (blk.qs[i] != 0) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1_G64 FWHT64 Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_out);
    }
    return ok;
}

static bool test_mxfp4_w1_grouped_non_mult16() {
    // Tests k_mxfp4_w1_act_grouped with inter_dim=100 (100 % 16 == 4 != 0) so partial tail CTA
    // must still reach __syncthreads() cleanly without deadlock and match scalar reference!
    std::mt19937 rng(777100);
    const int L = 64, I = 100, T = 4;
    const float clamp_scale = 16.0f;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 127);
    for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);

    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        h_x_bf16[i] = f32_to_bf16(fdist(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }
    const int32_t h_toks[T] = {2, 0, 3, 1};

    static const float e2m1_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    auto e8m0_f = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float v; std::memcpy(&v, &bits, 4);
        return v;
    };
    std::vector<float> ref((size_t)T * I, 0.0f);
    for (int m = 0; m < T; ++m) {
        const float* xm = h_x_f32.data() + (size_t)h_toks[m] * L;
        for (int r = 0; r < I; ++r) {
            float acc = 0.0f;
            for (int blk = 0; blk < L / 32; ++blk) {
                float sc = e8m0_f(h_w1s[(size_t)r * (L / 32) + blk]);
                const uint8_t* bp = h_w1p.data() + (size_t)r * (L / 2) + blk * 16;
                for (int j = 0; j < 16; ++j) {
                    float w0 = e2m1_lut[bp[j] & 0x0Fu] * sc;
                    float w1 = e2m1_lut[bp[j] >> 4]    * sc;
                    acc += w0 * xm[blk * 32 + 2 * j] + w1 * xm[blk * 32 + 2 * j + 1];
                }
            }
            float y = 0.0f;
            if (acc > 0.0f) {
                float c = bf16_to_f32(f32_to_bf16(clamp_scale * std::tanh(acc / clamp_scale)));
                y = bf16_to_f32(f32_to_bf16(c * c));
            }
            ref[(size_t)m * I + r] = y;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr;
    GpuExpertGroup* d_grp = nullptr;
    int32_t* d_toks = nullptr;
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_w1p, w1p);
    cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
    cudaMalloc(&d_toks, sizeof(h_toks));
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice);
    GpuExpertGroup hg{};
    hg.w1_packed = d_w1p; hg.w1_scale = d_w1s;
    hg.tok_offset = 0; hg.count = T;
    cudaMemcpy(d_grp, &hg, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_w1_act_grouped(d_x, d_grp, 1, d_toks, d_inter, L, I, clamp_scale, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();
    std::vector<uint16_t> h_out((size_t)T * I);
    cudaMemcpy(h_out.data(), d_inter, h_out.size() * 2, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = bf16_to_f32(h_out[i]);
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = (na > 0.0 || nb > 0.0) ? (dot / (std::sqrt(na * nb) + 1e-12)) : 1.0;
    std::printf("[PASS/CHECK] MXFP4 W1 Grouped (inter_dim=%d, non-mult16): err=%d cos=%.7f max_abs=%.6f\n",
                I, (int)ce, cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s);
    cudaFree(d_grp); cudaFree(d_toks);
    return ce == cudaSuccess && cos_sim > 0.9999;
}

static bool test_router_topk_nonfinite_logits() {
    const int T = 3, E = 256, K = 8;
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h_logits((size_t)T * E);
    for (int e = 0; e < E; ++e) h_logits[(size_t)0 * E + e] = ninf;
    for (int e = 0; e < E; ++e) h_logits[(size_t)1 * E + e] = qnan;
    for (int e = 0; e < E; ++e) h_logits[(size_t)2 * E + e] = (e & 1) ? qnan : ninf;
    h_logits[(size_t)2 * E + 17]  = 1.0f;
    h_logits[(size_t)2 * E + 42]  = 2.0f;
    h_logits[(size_t)2 * E + 200] = 3.0f;

    float *d_logits = nullptr, *d_wts = nullptr;
    int32_t *d_ids = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_ids, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_wts, (size_t)T * K * sizeof(float));
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    nc_moe_router_topk(d_logits, nullptr, d_ids, d_wts, T, E, K, 2.5f, false, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();

    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok = (ce == cudaSuccess);
    int oob = 0, dup = 0, nonfin = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> seen;
        for (int k = 0; k < K; ++k) {
            int32_t id = h_ids[(size_t)t * K + k];
            float w = h_wts[(size_t)t * K + k];
            if (id < 0 || id >= E) oob++;
            if (!seen.insert(id).second) dup++;
            if (!std::isfinite(w)) nonfin++;
        }
    }
    bool order_ok = (h_ids[(size_t)2 * K + 0] == 200 &&
                     h_ids[(size_t)2 * K + 1] == 42 &&
                     h_ids[(size_t)2 * K + 2] == 17);
    if (oob != 0 || dup != 0 || nonfin != 0 || !order_ok) ok = false;
    std::printf("[PASS/CHECK] Router Top-K (-inf/NaN, E=%d): oob=%d dup=%d nonfin=%d finite_top3=(%d,%d,%d)\n",
                E, oob, dup, nonfin,
                (int)h_ids[(size_t)2 * K + 0], (int)h_ids[(size_t)2 * K + 1], (int)h_ids[(size_t)2 * K + 2]);
    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_wts);
    return ok;
}

static bool test_prefix_kv_invalidation() {
    struct MockCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
    };
    NcPrefixKvTracker tr;
    std::vector<MockCheckpoint> cps;
    bool ok = true;

    // 1) Conv A prefills [10, 20, 30, 40] + MTP [20, 30, 40] and saves CP_A (pos=4, mtp_pos=3)
    const int seqA[4] = {10, 20, 30, 40};
    tr.on_trunk_write(0, seqA, 4, cps);
    tr.on_mtp_write(0, seqA + 1, 3, false, cps);
    cps.push_back({4, 3, {10, 20, 30, 40}, tr.mtp_kv_tokens});

    // Conv B resets (cur_pos=0, physical KV NOT cleared!) and overwrites [99, 88, 77] -> CP_A MUST be invalidated!
    const int seqB[3] = {99, 88, 77};
    tr.on_trunk_write(0, seqB, 3, cps);
    const int seqA_next[5] = {10, 20, 30, 40, 50};
    int match_after_B = tr.find_best_checkpoint_idx(seqA_next, 4, true, cps);
    if (!cps.empty() || match_after_B != -1) ok = false;

    // 2) Shared prefix [1, 2] -> save CP_P (pos=2), extend A [3, 4] -> save CP_A2 (pos=4),
    //    branch B restores CP_P and writes [9] at pos=2 -> CP_A2 MUST be invalidated, CP_P MUST stay valid!
    tr.clear();
    cps.clear();
    const int pref[2] = {1, 2};
    const int extA[2] = {3, 4};
    tr.on_trunk_write(0, pref, 2, cps);
    cps.push_back({2, 0, {1, 2}, {}});
    tr.on_trunk_write(2, extA, 2, cps);
    cps.push_back({4, 0, {1, 2, 3, 4}, {}});
    const int extB[1] = {9};
    tr.on_trunk_write(2, extB, 1, cps);
    const int q_shared[3] = {1, 2, 7};
    const int q_oldA[5]   = {1, 2, 3, 4, 5};
    int m_shared = tr.find_best_checkpoint_idx(q_shared, 2, false, cps);
    int m_oldA   = tr.find_best_checkpoint_idx(q_oldA, 4, false, cps);
    if (cps.size() != 1 || m_shared != 0 || m_oldA != 0 || cps[0].pos != 2) ok = false;

    // 3) Single-token overwrite at pos=0 invalidates CP at pos=2
    const int diff0[1] = {777};
    tr.on_trunk_write(0, diff0, 1, cps);
    if (!cps.empty() || tr.find_best_checkpoint_idx(q_shared, 2, false, cps) != -1) ok = false;

    // 4) MTP speculative draft overwrite at mtp_pos=2 invalidates CP with mtp_pos=3 while keeping CP with mtp_pos=1
    tr.clear();
    cps.clear();
    const int s4[4] = {5, 6, 7, 8};
    tr.on_trunk_write(0, s4, 4, cps);
    tr.on_mtp_write(0, s4 + 1, 3, false, cps);
    cps.push_back({2, 1, {5, 6}, {6}});
    cps.push_back({4, 3, {5, 6, 7, 8}, {6, 7, 8}});
    const int draft1[1] = {8};
    tr.on_mtp_write(2, draft1, 1, true, cps);
    int m_mtp = tr.find_best_checkpoint_idx(s4, 3, true, cps);
    if (cps.size() != 1 || m_mtp != 0 || cps[0].pos != 2) ok = false;

    // 5) Non-token BF16 embedding write (nullptr) invalidates overlapping checkpoints
    tr.on_trunk_write(1, nullptr, 1, cps);
    if (!cps.empty()) ok = false;

    std::printf("[PASS/CHECK] Prefix Checkpoint DSA/MTP KV Invalidation: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_elastic_vmm() {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint64_t gran = nc_vmm_granularity(dev);
    if (gran == 0) {
        std::printf("[SKIP] Elastic VMM test: CUDA VMM unsupported on device %d\n", dev);
        return true;
    }
    NcVmmRange exp_r, kv_r;
    if (!exp_r.reserve(dev, 4 * gran) || !kv_r.reserve(dev, 4 * gran)) {
        std::printf("[FAIL] Elastic VMM reserve failed\n");
        return false;
    }
    if (!exp_r.map_range(0, 4, [&]() { return nc_vmm_chunk_new(dev, gran); })) {
        std::printf("[FAIL] Elastic VMM initial map_range failed\n");
        return false;
    }
    // Write sentinel into expert chunk 0 and chunk 3
    uint32_t w0 = 0xCAFEBABEu, w3 = 0xDEADBEEFu, r0 = 0, r3 = 0;
    cudaMemcpy(exp_r.base(), &w0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(exp_r.base() + 3 * gran, &w3, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r3, exp_r.base() + 3 * gran, 4, cudaMemcpyDeviceToHost);
    if (r0 != w0 || r3 != w3 || exp_r.mapped_prefix() != 4) {
        std::printf("[FAIL] Elastic VMM initial RW mismatch\n");
        return false;
    }
    // Borrow 2 tail chunks from exp_r -> kv_r
    auto borrow_fn = [&]() -> uint64_t {
        int64_t m = exp_r.mapped_prefix();
        return m > 0 ? exp_r.unmap(m - 1) : 0;
    };
    if (!kv_r.map_range(0, 2, borrow_fn)) {
        std::printf("[FAIL] Elastic VMM borrow failed\n");
        return false;
    }
    if (exp_r.mapped_prefix() != 2 || kv_r.mapped_prefix() != 2) {
        std::printf("[FAIL] Elastic VMM count mismatch after borrow\n");
        return false;
    }
    uint32_t kv_w = 0x12345678u, kv_rval = 0;
    cudaMemcpy(kv_r.base() + gran, &kv_w, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&kv_rval, kv_r.base() + gran, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    if (kv_rval != kv_w || r0 != w0) {
        std::printf("[FAIL] Elastic VMM RW mismatch after borrow\n");
        return false;
    }
    // Return 1 chunk from kv_r -> exp_r
    uint64_t ret_h = kv_r.unmap(1);
    if (ret_h == 0 || !exp_r.map_range(2, 3, [&]() { return ret_h; })) {
        std::printf("[FAIL] Elastic VMM return failed\n");
        return false;
    }
    bool pass = (exp_r.mapped_prefix() == 3 && kv_r.mapped_prefix() == 1);
    // Reserve-floor borrowing check (#10711): when reserve >= free VRAM, borrowing from exp_r must
    // take chunks from exp_r instead of consuming fresh VRAM, and cuBLAS with pre-allocated workspace must succeed.
    size_t fb0 = 0, tb0 = 0;
    cudaMemGetInfo(&fb0, &tb0);
    const size_t tight_reserve = fb0 + 4 * gran;
    int borrowed_for_reserve = 0;
    auto reserve_take = [&]() -> uint64_t {
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < tight_reserve + gran) {
            int64_t m = exp_r.mapped_prefix();
            if (m > 0) {
                ++borrowed_for_reserve;
                return exp_r.unmap(m - 1);
            }
        }
        return nc_vmm_chunk_new(dev, gran);
    };
    if (!kv_r.map_range(1, 3, reserve_take) || borrowed_for_reserve != 2 || exp_r.mapped_prefix() != 1 || kv_r.mapped_prefix() != 3) {
        std::printf("[FAIL] Elastic VMM reserve-floor borrow failed (borrowed=%d exp=%lld kv=%lld)\n",
                    borrowed_for_reserve, (long long)exp_r.mapped_prefix(), (long long)kv_r.mapped_prefix());
        return false;
    }
    std::printf("[%s] Elastic CUDA VMM (dev=%d, gran=%llu MiB): borrow, return & reserve-floor borrow OK\n",
                pass ? "PASS/CHECK" : "FAIL", dev, (unsigned long long)(gran >> 20));
    return pass;
}

static bool test_eprof_peer_interleave_placement() {
    const int E = 512;
    std::vector<int> ordered((size_t)E);
    // Non-identity hot order (reversed + shuffled) to catch any slot-index vs expert-id confusion
    for (int i = 0; i < E; ++i) ordered[(size_t)i] = (E - 1 - ((i * 73 + 19) % E));
    // Verify permutation is unique
    std::vector<int> rank((size_t)E, -1);
    for (int i = 0; i < E; ++i) rank[(size_t)ordered[(size_t)i]] = i;

    struct Case { int vram; int peer; bool interleave; };
    const Case cases[] = {
        {126, 253, true},
        {193, 231, true},
        {300, 100, true},
        {193, 231, false},
        {193, 0,   true},
    };
    for (const auto& tc : cases) {
        std::vector<int> e2s((size_t)E, -1), s2e((size_t)tc.vram, -1);
        std::vector<uint64_t> lru((size_t)tc.vram, 0);
        std::vector<int> pe2s((size_t)E, -1), ps2e((size_t)tc.peer, -1);
        std::vector<bool> in_v((size_t)E, false), in_p((size_t)E, false);
        nc_assign_vram_peer_slots(ordered, tc.vram, tc.peer, tc.interleave,
                                  e2s, s2e, lru, pe2s, ps2e, in_v, in_p);
        int v_cnt = 0, p_cnt = 0;
        for (int e = 0; e < E; ++e) {
            if (in_v[(size_t)e] && in_p[(size_t)e]) {
                std::printf("[FAIL] eprof placement overlap on expert %d\n", e);
                return false;
            }
            if (in_v[(size_t)e]) {
                v_cnt++;
                int s = e2s[(size_t)e];
                if (s < 0 || s >= tc.vram || s2e[(size_t)s] != e || lru[(size_t)s] != 1) {
                    std::printf("[FAIL] eprof VRAM bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
            if (in_p[(size_t)e]) {
                p_cnt++;
                int s = pe2s[(size_t)e];
                if (s < 0 || s >= tc.peer || ps2e[(size_t)s] != e) {
                    std::printf("[FAIL] eprof Peer bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
        }
        if (v_cnt != tc.vram || p_cnt != tc.peer) {
            std::printf("[FAIL] eprof placement counts %d/%d vs %d/%d\n", v_cnt, p_cnt, tc.vram, tc.peer);
            return false;
        }
        // Monotonic hotness order on each GPU (coldest at tail for --elastic eviction)
        for (int s = 1; s < tc.vram; ++s) {
            if (rank[(size_t)s2e[(size_t)s]] <= rank[(size_t)s2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof GPU0 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        for (int s = 1; s < tc.peer; ++s) {
            if (rank[(size_t)ps2e[(size_t)s]] <= rank[(size_t)ps2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof Peer GPU1 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        // Interleaved mode must split top 2*min(vram,peer) experts 50/50
        if (tc.interleave && tc.vram > 0 && tc.peer > 0) {
            const int top2 = 2 * std::min(tc.vram, tc.peer);
            int top_g = 0, top_p = 0;
            for (int i = 0; i < top2; ++i) {
                int e = ordered[(size_t)i];
                if (in_v[(size_t)e]) top_g++;
                if (in_p[(size_t)e]) top_p++;
            }
            if (top_g != top2 / 2 || top_p != top2 / 2) {
                std::printf("[FAIL] eprof peer balance %d vs %d (expected %d each)\n", top_g, top_p, top2 / 2);
                return false;
            }
        }
    }
    std::printf("[PASS/CHECK] eprof + Peer 1:1 balanced placement (5 cases, bijection + monotonic + 50/50 top split): OK\n");
    return true;
}

// Regression (fork PR #67): the top 24 SplitMix bits 0xFFFFFF + 0.5 round to 1.0 in float, -logf(-logf(1)) = +inf, and a token with
// logit -20 beat logit 0. With the draw clamped below 1 the logit-0 token must win for this seed.
static bool test_gumbel_top_draw_clamp() {
    float h[2] = {-20.0f, 0.0f};
    float* d_logits = nullptr;
    float* d_val = nullptr;
    int32_t* d_id = nullptr;
    cudaMalloc(&d_logits, sizeof(h));
    cudaMalloc(&d_val, 64 * sizeof(float));
    cudaMalloc(&d_id, 64 * sizeof(int32_t));
    cudaMemcpy(d_logits, h, sizeof(h), cudaMemcpyHostToDevice);
    nc_sample_gumbel_f32(d_logits, 2, 1.0f, 0.0f, 0x70c243c2e68f4879ULL, d_id, d_val, nullptr);
    int32_t id = -1;
    cudaMemcpy(&id, d_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_logits); cudaFree(d_val); cudaFree(d_id);
    const bool ok = (id == 1);
    std::printf("[%s] Gumbel sampler top-draw clamp (seed 0x70c243c2e68f4879, logits [-20, 0]): picked %d\n", ok ? "PASS/CHECK" : "FAIL", (int)id);
    return ok;
}

static bool test_gpu_sampling() {
    const int V = 262144;
    std::vector<float> h_logits(V, -20.0f);
    h_logits[100] = 10.0f;
    h_logits[200] = 10.0f;
    h_logits[300] = 0.0f; // below min_p=0.05 cutoff (exp(-10) << 0.05)

    float* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_out_id = nullptr;
    int32_t* d_cand_cnt = nullptr;
    float* d_cand_val = nullptr;
    int32_t* d_cand_id = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max_val, 64 * sizeof(float));
    cudaMalloc(&d_out_id, 64 * sizeof(int32_t));
    cudaMalloc(&d_cand_cnt, sizeof(int32_t));
    cudaMalloc(&d_cand_val, 1024 * sizeof(float));
    cudaMalloc(&d_cand_id, (1024 + 64) * sizeof(int32_t));
    cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

    int c100 = 0, c200 = 0, bad = 0;
    for (uint64_t s = 1; s <= 100; ++s) {
        nc_sample_gumbel_f32(d_logits, V, 1.0f, 0.05f, s * 1337ULL, d_out_id, d_max_val, nullptr);
        int32_t id = -1;
        cudaMemcpy(&id, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (id == 100) c100++;
        else if (id == 200) c200++;
        else bad++;
    }

    nc_filter_logits_f32(d_logits, V, 1.0f, 0.05f, d_max_val, d_cand_cnt, d_cand_val, d_cand_id, 1024, nullptr);
    int32_t cnt = -1;
    cudaMemcpy(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);

    cudaFree(d_logits); cudaFree(d_max_val); cudaFree(d_out_id);
    cudaFree(d_cand_cnt); cudaFree(d_cand_val); cudaFree(d_cand_id);

    bool pass = (bad == 0 && c100 > 25 && c200 > 25 && cnt == 2);
    std::printf("[%s] GPU Sampling (V=%d): c100=%d c200=%d bad=%d filtered_cnt=%d\n",
                pass ? "PASS/CHECK" : "FAIL", V, c100, c200, bad, cnt);
    return pass;
}

static bool test_mxfp4_tc_grouped_parity() {
#if defined(STRATA_USE_HIP)
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on HIP (nvcuda::wmma kernels are CUDA-only)\n");
    return true;
#endif
    if (nc_device_sm_version(0) < 70) {
        std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on sm_%d (< sm_70)\n", nc_device_sm_version(0));
        return true;
    }
    const int T = 32, L = 768, I = 768;
    const float clamp_s = 16.0f;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint8_t> h_w1p(I * L / 2), h_w1s(I * L / 32);
    std::vector<uint8_t> h_w2p(L * I / 2), h_w2s(L * I / 32);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(124 + (rng() % 5));
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(124 + (rng() % 5));

    std::vector<uint16_t> h_lat_bf16((size_t)T * L);
    std::vector<float> h_lat_f32((size_t)T * L);
    for (size_t i = 0; i < h_lat_f32.size(); ++i) {
        h_lat_bf16[i] = f32_to_bf16(dist(rng));
        uint32_t u = (uint32_t)h_lat_bf16[i] << 16;
        std::memcpy(&h_lat_f32[i], &u, 4);
    }
    std::vector<int32_t> h_toks(T);
    std::vector<float> h_wts(T, 0.5f);
    for (int t = 0; t < T; ++t) h_toks[t] = t;

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *d_lat, *d_inter;
    float *d_acc_ref, *d_acc_tc, *d_wts;
    int32_t *d_toks;
    GpuExpertGroup *d_grp;
    cudaMalloc(&dw1p, h_w1p.size()); cudaMalloc(&dw1s, h_w1s.size());
    cudaMalloc(&dw2p, h_w2p.size()); cudaMalloc(&dw2s, h_w2s.size());
    cudaMalloc(&d_lat, h_lat_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_acc_ref, (size_t)T * L * 4);
    cudaMalloc(&d_acc_tc, (size_t)T * L * 4);
    cudaMalloc(&d_toks, T * 4); cudaMalloc(&d_wts, T * 4);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));

    cudaMemcpy(dw1p, h_w1p.data(), h_w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, h_w2p.data(), h_w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_lat_bf16.data(), h_lat_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), T * 4, cudaMemcpyHostToDevice);
    GpuExpertGroup hgrp_tc{dw1p, dw1s, dw2p, dw2s, 0, T};
    std::vector<GpuExpertGroup> hgrp_ref;
    for (int off = 0; off < T; off += 8) {
        hgrp_ref.push_back(GpuExpertGroup{dw1p, dw1s, dw2p, dw2s, off, std::min(8, T - off)});
    }
    GpuExpertGroup* d_grp_ref = nullptr;
    cudaMalloc(&d_grp_ref, hgrp_ref.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_ref, hgrp_ref.data(), hgrp_ref.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp, &hgrp_tc, sizeof(hgrp_tc), cudaMemcpyHostToDevice);

    cudaMemset(d_acc_ref, 0, (size_t)T * L * 4);
    cudaMemset(d_acc_tc, 0, (size_t)T * L * 4);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_ref, (int)hgrp_ref.size(), d_toks, d_wts, d_inter, d_acc_ref, L, I, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp, 1, d_toks, d_wts, d_inter, d_acc_tc, L, I, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaFree(d_grp_ref);

    std::vector<float> ref((size_t)T * L), tc((size_t)T * L);
    cudaMemcpy(ref.data(), d_acc_ref, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tc.data(), d_acc_tc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        dot += (double)ref[i] * tc[i];
        na  += (double)ref[i] * ref[i];
        nb  += (double)tc[i] * tc[i];
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    // Warmup + saturated benchmark (64 groups x 32 tokens, L=3072, I=1024)
    const int G_sat = 64, L_sat = 3072, I_sat = 1024;
    std::vector<uint8_t> hw1p_s(I_sat * L_sat / 2, 0x35), hw1s_s(I_sat * L_sat / 32, 127);
    std::vector<uint8_t> hw2p_s(L_sat * I_sat / 2, 0x35), hw2s_s(L_sat * I_sat / 32, 127);
    uint8_t *dw1p_s, *dw1s_s, *dw2p_s, *dw2s_s;
    __nv_bfloat16 *d_lat_s, *d_inter_s;
    float *d_acc_s, *d_wts_s;
    int32_t *d_toks_s;
    GpuExpertGroup *d_grp_tc_s, *d_grp_ref_s;
    cudaMalloc(&dw1p_s, hw1p_s.size()); cudaMalloc(&dw1s_s, hw1s_s.size());
    cudaMalloc(&dw2p_s, hw2p_s.size()); cudaMalloc(&dw2s_s, hw2s_s.size());
    cudaMalloc(&d_lat_s, (size_t)T * L_sat * 2);
    cudaMalloc(&d_inter_s, (size_t)G_sat * T * I_sat * 2);
    cudaMalloc(&d_acc_s, (size_t)T * L_sat * 4);
    cudaMalloc(&d_toks_s, (size_t)G_sat * T * 4);
    cudaMalloc(&d_wts_s, (size_t)G_sat * T * 4);
    std::vector<int32_t> h_toks_s(G_sat * T);
    for (int i = 0; i < G_sat * T; ++i) h_toks_s[i] = i % T;
    std::vector<float> h_wts_s(G_sat * T, 0.125f);
    cudaMemcpy(dw1p_s, hw1p_s.data(), hw1p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s_s, hw1s_s.data(), hw1s_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p_s, hw2p_s.data(), hw2p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s_s, hw2s_s.data(), hw2s_s.size(), cudaMemcpyHostToDevice);
    cudaMemset(d_lat_s, 0x3C, (size_t)T * L_sat * 2);
    cudaMemcpy(d_toks_s, h_toks_s.data(), h_toks_s.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts_s, h_wts_s.data(), h_wts_s.size() * 4, cudaMemcpyHostToDevice);
    std::vector<GpuExpertGroup> v_tc_s, v_ref_s;
    for (int g = 0; g < G_sat; ++g) {
        v_tc_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T, T});
        for (int off = 0; off < T; off += 8)
            v_ref_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T + off, 8});
    }
    cudaMalloc(&d_grp_tc_s, v_tc_s.size() * sizeof(GpuExpertGroup));
    cudaMalloc(&d_grp_ref_s, v_ref_s.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_tc_s, v_tc_s.data(), v_tc_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp_ref_s, v_ref_s.data(), v_ref_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    cudaEventRecord(ev1);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaEventRecord(ev2);
    cudaEventSynchronize(ev2);
    float ref_ms = 0.0f, tc_ms = 0.0f;
    cudaEventElapsedTime(&ref_ms, ev0, ev1);
    cudaEventElapsedTime(&tc_ms, ev1, ev2);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaFree(dw1p_s); cudaFree(dw1s_s); cudaFree(dw2p_s); cudaFree(dw2s_s);
    cudaFree(d_lat_s); cudaFree(d_inter_s); cudaFree(d_acc_s); cudaFree(d_toks_s); cudaFree(d_wts_s);
    cudaFree(d_grp_tc_s); cudaFree(d_grp_ref_s);
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC (T=%d, L=%d, I=%d): cos=%.7f | 64x32-tok (L=3072,I=1024): ref=%.3fms tc=%.3fms (%.2fx)\n",
                T, L, I, cos_sim, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));

    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc_ref); cudaFree(d_acc_tc);
    cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_grp);
    return cos_sim > 0.999;
}

static bool test_mmproj_gguf() {
    // 1. Verify FIPS 180-4 SHA-256("abc") and deterministic positive synthetic image cache IDs
    {
        const uint8_t abc[3] = {'a', 'b', 'c'};
        const auto d = nc_sha256(abc, 3);
        const uint8_t want[32] = {
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
            0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad
        };
        if (std::memcmp(d.data(), want, 32) != 0) {
            std::printf("[FAIL] mmproj SHA-256('abc') mismatch\n");
            return false;
        }
        const int id0 = nc_image_cache_token_id(d, 0);
        const int id1 = nc_image_cache_token_id(d, 1);
        if (id0 < kNcImgCacheIdBase || id1 < kNcImgCacheIdBase || id0 == id1) {
            std::printf("[FAIL] mmproj synthetic cache token IDs invalid (%d, %d)\n", id0, id1);
            return false;
        }
    }
    // 2. Verify IEEE-754 RNE nc_f32_to_fp16_rn edge cases + overflow clamp
    {
        if (nc_f32_to_fp16_rn(0.0f) != 0x0000u ||
            nc_f32_to_fp16_rn(1.0f) != 0x3C00u ||
            nc_f32_to_fp16_rn(-2.0f) != 0xC000u ||
            nc_f32_to_fp16_rn(65504.0f) != 0x7BFFu ||
            nc_f32_to_fp16_rn(100000.0f) != 0x7BFFu ||
            nc_f32_to_fp16_rn(-100000.0f) != 0xFBFFu) {
            std::printf("[FAIL] mmproj nc_f32_to_fp16_rn edge check failed\n");
            return false;
        }
    }
    // 3. Verify cross-image KV+GDP prefix checkpoint matching through synthetic image cache IDs
    {
        struct MockCp { int pos = 0; int mtp_pos = 0; std::vector<int> tokens; std::vector<int> mtp_tokens; };
        NcPrefixKvTracker tr;
        std::vector<MockCp> cps;
        const auto sha_a = nc_sha256(reinterpret_cast<const uint8_t*>("imgA"), 4);
        const auto sha_b = nc_sha256(reinterpret_cast<const uint8_t*>("imgB"), 4);
        std::vector<int> t1_pre = {1, 3};
        std::vector<int> img_a(5);
        for (int i = 0; i < 5; ++i) img_a[(size_t)i] = nc_image_cache_token_id(sha_a, i);
        std::vector<int> t1_post = {13, 42, 43, 4}; // [IMG_END] ... [/INST]
        tr.on_trunk_write(0, t1_pre.data(), (int)t1_pre.size(), cps);
        tr.on_mtp_write(0, t1_pre.data() + 1, 1, false, cps);
        tr.on_trunk_write(2, img_a.data(), (int)img_a.size(), cps); // image tokens do NOT advance MTP
        tr.on_trunk_write(7, t1_post.data(), (int)t1_post.size(), cps);
        tr.on_mtp_write(1, t1_post.data(), (int)t1_post.size(), false, cps);

        MockCp cp;
        cp.pos = 11;
        cp.mtp_pos = 5;
        cp.tokens = tr.kv_tokens;
        cp.mtp_tokens = tr.mtp_kv_tokens;
        cps.push_back(cp);

        // Simulate Turn 1 generation ([THINK] 99 [/THINK] 100 </s>) after checkpoint
        int gen1[5] = {34, 99, 35, 100, 2};
        tr.on_trunk_write(11, gen1, 5, cps);
        tr.on_mtp_write(5, gen1, 5, false, cps);

        // Turn 2 omits [THINK] 99 [/THINK] and keeps same image -> must hit checkpoint at pos 11
        std::vector<int> t2 = cp.tokens;
        t2.push_back(100); t2.push_back(2); t2.push_back(3); t2.push_back(55); t2.push_back(4);
        int hit_a = tr.find_best_checkpoint_idx(t2.data(), (int)t2.size() - 1, true, cps);

        // Different image at same position must NOT match
        std::vector<int> t2_diff = t2;
        for (int i = 0; i < 5; ++i) t2_diff[(size_t)(2 + i)] = nc_image_cache_token_id(sha_b, i);
        int hit_b = tr.find_best_checkpoint_idx(t2_diff.data(), (int)t2_diff.size() - 1, true, cps);
        if (hit_a != 0 || hit_b != -1) {
            std::printf("[FAIL] cross-image prefix cache match failed (hit_a=%d, hit_b=%d)\n", hit_a, hit_b);
            return false;
        }
    }

    NcMmprojEncoder enc;
    std::vector<uint16_t> out;
    int toks = 0;
    std::string err;
    if (enc.encode_rgb(nullptr, 0, 0, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb should fail when unloaded\n");
        return false;
    }
    const char* mp = std::getenv("STRATA_TEST_MMPROJ");
    FILE* fp = (mp && mp[0]) ? std::fopen(mp, "rb") : nullptr;
    if (!fp) {
        std::printf("[PASS/CHECK] mmproj SHA256 + FP16-RNE + cross-image KV reuse OK (STRATA_TEST_MMPROJ unset)\n");
        return true;
    }
    std::fclose(fp);
    if (!enc.load(mp, 0, err)) {
        std::printf("[FAIL] mmproj load failed: %s\n", err.c_str());
        return false;
    }
    // 4. Parity: high-contrast 224x224 XOR/gradient (triggers Pixtral blk29 >65504 FP16 outlier guard!)
    const int tw = 224, th = 224;
    std::vector<uint8_t> rgb((size_t)tw * th * 3);
    for (int y = 0; y < th; ++y) {
        for (int x = 0; x < tw; ++x) {
            const size_t idx = ((size_t)y * tw + x) * 3;
            rgb[idx + 0] = (uint8_t)((x * 3 + y) & 255);
            rgb[idx + 1] = (uint8_t)((y * 5) & 255);
            rgb[idx + 2] = (uint8_t)((x ^ y) & 255);
        }
    }
    std::vector<uint16_t> out_ref;
    int toks_ref = 0;
    if (!enc.encode_rgb_ref(rgb.data(), tw, th, out_ref, toks_ref, err)) {
        std::printf("[FAIL] mmproj encode_rgb_ref(224x224) failed: %s\n", err.c_str());
        return false;
    }
    if (!enc.encode_rgb(rgb.data(), tw, th, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb(224x224) failed: %s\n", err.c_str());
        return false;
    }
    if (toks != toks_ref || toks != 71 || out.size() != out_ref.size()) {
        std::printf("[FAIL] mmproj token count mismatch gpu=%d ref=%d\n", toks, toks_ref);
        return false;
    }
    double dot = 0.0, nr = 0.0, ng = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double vr = (double)nc_dq::bf16_to_f32(out_ref[i]);
        const double vg = (double)nc_dq::bf16_to_f32(out[i]);
        dot += vr * vg; nr += vr * vr; ng += vg * vg;
    }
    const double cos_sim = dot / (std::sqrt(nr * ng) + 1e-12);
    if (!(cos_sim > 0.998)) {
        std::printf("[FAIL] mmproj GPU vs REF parity low on 224x224 high-contrast: cos=%.6f\n", cos_sim);
        return false;
    }

    // 5. Realistic 1288x588 timing + file SHA-256 LRU cache hit check (24-bit uncompressed BMP)
    const int rw = 1288, rh = 588;
    const int row_stride = (rw * 3 + 3) & ~3;
    const uint32_t pix_bytes = (uint32_t)(row_stride * rh);
    const uint32_t file_bytes = 54u + pix_bytes;
    std::vector<uint8_t> bmp(file_bytes, 0);
    bmp[0] = 'B'; bmp[1] = 'M';
    std::memcpy(bmp.data() + 2, &file_bytes, 4);
    const uint32_t off_bits = 54u, hdr_sz = 40u;
    const int32_t bw = rw, bh = rh;
    const uint16_t planes = 1u, bpp = 24u;
    std::memcpy(bmp.data() + 10, &off_bits, 4);
    std::memcpy(bmp.data() + 14, &hdr_sz, 4);
    std::memcpy(bmp.data() + 18, &bw, 4);
    std::memcpy(bmp.data() + 22, &bh, 4);
    std::memcpy(bmp.data() + 26, &planes, 2);
    std::memcpy(bmp.data() + 28, &bpp, 2);
    std::memcpy(bmp.data() + 34, &pix_bytes, 4);
    for (int y = 0; y < rh; ++y) {
        uint8_t* r = bmp.data() + 54 + (size_t)y * row_stride;
        for (int x = 0; x < rw; ++x) {
            r[x * 3 + 0] = (uint8_t)((x * 3 + y) & 255);
            r[x * 3 + 1] = (uint8_t)((y * 5) & 255);
            r[x * 3 + 2] = (uint8_t)((x ^ y) & 255);
        }
    }
    const std::string tmp_bmp = (std::filesystem::temp_directory_path() / "nc_mmproj_test_1288x588.bmp").string();
    {
        std::ofstream ofs(tmp_bmp, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(bmp.data()), (std::streamsize)bmp.size());
    }
    std::vector<uint16_t> out_big1, out_big2;
    int toks_big1 = 0, toks_big2 = 0;
    std::array<uint8_t, 32> sha1{}, sha2{};
    const auto tb0 = std::chrono::steady_clock::now();
    bool ok_big = enc.encode_image_file(tmp_bmp, out_big1, toks_big1, err, &sha1);
    const double ms_cold = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();
    const auto tb1 = std::chrono::steady_clock::now();
    ok_big = ok_big && enc.encode_image_file(tmp_bmp, out_big2, toks_big2, err, &sha2);
    const double ms_hit = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb1).count();
    std::remove(tmp_bmp.c_str());
    double big_s2 = 0.0;
    int big_nans = 0;
    for (uint16_t b : out_big1) {
        const float v = nc_dq::bf16_to_f32(b);
        if (!std::isfinite(v)) big_nans++;
        else big_s2 += (double)v * v;
    }
    const double big_rms = std::sqrt(big_s2 / std::max<size_t>(1, out_big1.size()));
    if (!ok_big || toks_big1 != 986 || toks_big2 != 986 || out_big1 != out_big2 || sha1 != sha2 ||
        enc.image_cache_entries() < 1 || big_nans != 0 || !(big_rms > 0.01 && big_rms < 1.0)) {
        std::printf("[FAIL] mmproj 1288x588 / LRU cache check failed: %s (toks=%d/%d rms=%.4f nans=%d)\n",
                    err.c_str(), toks_big1, toks_big2, big_rms, big_nans);
        return false;
    }

    std::printf("[PASS/CHECK] mmproj GPU Pixtral: 224x224 cos=%.6f (71 tok) | 1288x588 (986 tok, rms=%.4f) cold=%.1fms cache_hit=%.2fms\n",
                cos_sim, big_rms, ms_cold, ms_hit);
    return true;
}

static bool test_dsa_indexer_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 7) {
        std::printf("[PASS/CHECK] DSA Indexer WMMA TC: skipped on sm_%d (< sm_70)\n", cc_major * 10);
        return true;
    }
    const int T = 256, kv_len = 32768, H = 4, D = 128, K = 2048;
    const int pos_start = kv_len - T;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
    for (auto& v : hk) v = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq, *dw, *dk;
    float* d_sc;
    int32_t *d_top_ref, *d_top_tc;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&d_sc, (size_t)T * kv_len * sizeof(float));
    cudaMalloc(&d_top_ref, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_top_tc, (size_t)T * K * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaDeviceSynchronize();

    std::vector<int32_t> href((size_t)T * K), htc((size_t)T * K);
    cudaMemcpy(href.data(), d_top_ref, href.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(htc.data(),  d_top_tc,  htc.size() * 4,  cudaMemcpyDeviceToHost);
    int mismatch = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> sref(href.begin() + (size_t)t * K, href.begin() + (size_t)(t + 1) * K);
        for (int i = 0; i < K; ++i) {
            if (!sref.count(htc[(size_t)t * K + i])) mismatch++;
        }
    }

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    cudaEventRecord(e1);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ref_ms = 0, tc_ms = 0;
    cudaEventElapsedTime(&ref_ms, e0, e1);
    cudaEventElapsedTime(&tc_ms,  e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_sc); cudaFree(d_top_ref); cudaFree(d_top_tc);

    bool pass = (mismatch <= T * 4);
    std::printf("[%s] DSA Indexer WMMA TC (T=%d, kv=%d, K=%d): mismatch=%d | ref=%.3fms tc=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", T, kv_len, K, mismatch, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));
    return pass;
}

static bool test_dense_bf16_prefill_cache() {
    if (!nc_device_has_bf16_tc(0)) {
        std::printf("[PASS/CHECK] Dense BF16 Prefill Cache: skipped on sm_%d (< sm_80)\n", nc_device_sm_version(0));
        return true;
    }
    const int M = 256, N = 3072, K = 3072;
    const size_t nsb = (size_t)N * (K / 256);
    std::vector<uint8_t> h_raw(nsb * 144, 0);
    for (size_t i = 0; i < nsb; ++i) {
        h_raw[i * 144 + 0] = 0x00; h_raw[i * 144 + 1] = 0x38; // d = 0.5
        h_raw[i * 144 + 4] = 0x11;
        h_raw[i * 144 + 16 + (i & 63)] = (uint8_t)(0x23 + (i & 15));
    }
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_a((size_t)M * K);
    for (auto& v : h_a) v = f32_to_bf16(dist(rng));

    uint8_t* d_raw = nullptr;
    __nv_bfloat16 *d_a = nullptr, *d_c_deq = nullptr, *d_c_cache = nullptr, *d_scr = nullptr, *d_bf16 = nullptr;
    cudaMalloc(&d_raw, h_raw.size());
    cudaMalloc(&d_a, h_a.size() * 2);
    cudaMalloc(&d_c_deq, (size_t)M * N * 2);
    cudaMalloc(&d_c_cache, (size_t)M * N * 2);
    cudaMalloc(&d_scr, (size_t)N * K * 2);
    cudaMalloc(&d_bf16, (size_t)N * K * 2);
    cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    NcLinearWeight w;
    w.qtype = NcQuantType::Q4_K;
    w.raw = d_raw;
    w.N = N; w.K = K;

    nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    nc_cache_linear_bf16(w, d_bf16, nullptr);
    w.bf16 = d_bf16;
    nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_deq((size_t)M * N), h_cache((size_t)M * N);
    cudaMemcpy(h_deq.data(), d_c_deq, h_deq.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cache.data(), d_c_cache, h_cache.size() * 2, cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < h_deq.size(); ++i) if (h_deq[i] != h_cache[i]) diff++;

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    w.bf16 = nullptr;
    cudaEventRecord(e0);
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e1);
    w.bf16 = d_bf16;
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ms_deq = 0, ms_cache = 0;
    cudaEventElapsedTime(&ms_deq, e0, e1);
    cudaEventElapsedTime(&ms_cache, e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cublasDestroy(cublas);
    cudaFree(d_raw); cudaFree(d_a); cudaFree(d_c_deq); cudaFree(d_c_cache); cudaFree(d_scr); cudaFree(d_bf16);

    bool pass = (diff == 0);
    std::printf("[%s] Dense BF16 Prefill Cache (Q4_K M=%d N=%d K=%d): diff=%d | deq=%.3fms cached=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", M, N, K, diff, ms_deq / 20.0f, ms_cache / 20.0f, ms_deq / (ms_cache + 1e-6f));
    return pass;
}

// Default CPU expert pool size must come from the CPUs this process may use, not every online CPU (CPU only).
static bool test_auto_cpu_threads() {
    const int usable = nc_usable_cpu_count();
    const int auto_thr = nc_auto_cpu_threads();
    const int hc = static_cast<int>(std::thread::hardware_concurrency());
    bool ok = usable >= 1 && auto_thr >= 1 && auto_thr <= usable && (hc <= 0 || usable <= hc);
#if defined(__linux__)
    ok = ok && auto_thr <= std::max(1, usable - 3);
#endif
    CpuMxfp4Pool pool;   // num_threads = 0 -> auto
    ok = ok && pool.num_threads() == auto_thr;
    std::printf("[PASS/CHECK] Auto CPU threads: usable=%d of %d online -> pool=%d: %s\n",
                usable, hc, pool.num_threads(), ok ? "OK" : "FAIL");
    return ok;
}

// --peer-auto decision (no GPU needed): 2x RTX 3090, M.2 PCIe 4.0 x4 (~6.5 GB/s) vs Thunderbolt PCIe 3.0 x4 (~2.6 GB/s).
// MTP verify rollback (nc_rollback_copy): each descriptor gets exactly its history slot `accepted`, for aligned
// (uint4 path) and misaligned / odd-sized (byte path) buffers, every accepted index of a 6-slot history.
static bool test_rollback_copy() {
    const size_t sizes[4] = {4096, 1536, 1000, 786432};   // aligned, aligned, odd, the Nano SSM state
    const size_t offs[4]  = {0, 0, 3, 0};                  // the third one starts misaligned
    const int slots = 6;
    std::vector<uint8_t*> d_dst(4, nullptr), d_hist(4, nullptr);
    std::vector<NcRollbackDesc> descs(4);
    size_t max_b = 0;
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
        ok = ok && cudaMalloc(&d_dst[i], sizes[i] + 16) == cudaSuccess && cudaMalloc(&d_hist[i], sizes[i] * slots + 16) == cudaSuccess;
        if (!ok) break;
        std::vector<uint8_t> h(sizes[i] * slots);
        for (size_t k = 0; k < h.size(); ++k) h[k] = (uint8_t)((k * 131u + (size_t)i * 17u) ^ (k >> 9));
        cudaMemcpy(d_hist[i] + offs[i], h.data(), h.size(), cudaMemcpyHostToDevice);
        cudaMemset(d_dst[i], 0xA5, sizes[i] + 16);
        descs[(size_t)i] = {d_dst[i] + offs[i], d_hist[i] + offs[i], (unsigned long long)sizes[i]};
        max_b = std::max(max_b, sizes[i]);
    }
    NcRollbackDesc* d_desc = nullptr;
    ok = ok && cudaMalloc(&d_desc, sizeof(NcRollbackDesc) * 4) == cudaSuccess &&
         cudaMemcpy(d_desc, descs.data(), sizeof(NcRollbackDesc) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    for (int acc = 0; ok && acc < slots; ++acc) {
        nc_rollback_copy(d_desc, 4, acc, max_b, 0);
        ok = cudaDeviceSynchronize() == cudaSuccess;
        for (int i = 0; ok && i < 4; ++i) {
            std::vector<uint8_t> got(sizes[i] + 16), want(sizes[i]);
            cudaMemcpy(got.data(), d_dst[i], got.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(want.data(), d_hist[i] + offs[i] + (size_t)acc * sizes[i], sizes[i], cudaMemcpyDeviceToHost);
            ok = std::equal(want.begin(), want.end(), got.begin() + (ptrdiff_t)offs[i]);
            for (size_t k = 0; ok && k < offs[i]; ++k) ok = got[k] == 0xA5;                       // nothing before
            for (size_t k = offs[i] + sizes[i]; ok && k < got.size(); ++k) ok = got[k] == 0xA5;   // nothing after
        }
    }
    for (int i = 0; i < 4; ++i) { if (d_dst[i]) cudaFree(d_dst[i]); if (d_hist[i]) cudaFree(d_hist[i]); }
    if (d_desc) cudaFree(d_desc);
    std::printf("[PASS/CHECK] MTP rollback copy kernel (4 descriptors incl. misaligned/odd size, accepted 0..5): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

// MTP / --lookup drafts must fit one verify chunk (drafts + 1 <= max_chunk); --chunk 1 means plain decode.
static bool test_max_verify_drafts() {
    const int cases[][3] = {   // requested, max_chunk, expected
        {3, 1, 0}, {5, 1, 0}, {3, 2, 1}, {3, 3, 2}, {3, 4, 3}, {5, 4, 3},
        {2, 256, 2}, {5, 256, 5}, {0, 256, 0}, {-1, 4, 0}, {3, 0, 0}};
    bool ok = true;
    for (const auto& c : cases) ok = ok && nc_max_verify_drafts(c[0], c[1]) == c[2];
    std::printf("[PASS/CHECK] MTP / lookup drafts clamped to one verify chunk (11 cases incl. --chunk 1): %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_peer_link_decision() {
    auto link = [](double gbs, double us, size_t mem = 24ull << 30, int sm = 86) {
        NcHostLink l; l.ok = true; l.h2d_gbs = gbs; l.d2h_small_us = us; l.total_mem = mem; l.sm_version = sm; return l;
    };
    const NcHostLink m2 = link(6.5, 18.0), tb = link(2.6, 30.0);
    bool ok = true;
    ok = ok && nc_peer_link_better(tb, m2);                        // eGPU primary, M.2 peer: swap
    ok = ok && !nc_peer_link_better(m2, tb);                       // already right
    ok = ok && !nc_peer_link_better(m2, m2);                       // equal links: keep
    ok = ok && nc_peer_link_better(link(4.0, 20.0), link(5.6, 22.0));    // exactly 1.4x bandwidth, exactly 1.1x latency
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(5.59, 20.0));  // just under 1.4x
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(8.0, 22.1));   // faster but latency over 1.1x
    NcHostLink bad = m2; bad.ok = false;
    ok = ok && !nc_peer_link_better(tb, bad) && !nc_peer_link_better(bad, m2);
    ok = ok && !nc_peer_link_better(tb, link(0.0, 18.0)) && !nc_peer_link_better(tb, link(std::nan(""), 18.0));
    ok = ok && nc_peer_swap_safe(tb, m2);                          // same SM and VRAM
    ok = ok && nc_peer_swap_safe(link(2.6, 30.0, 24ull << 30), link(6.5, 18.0, 23ull << 30));   // within 5%
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30), link(6.5, 18.0, 24ull << 30));  // VRAM differs
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30, 120), link(6.5, 18.0, 16ull << 30, 89));   // SM differs
    std::printf("[PASS/CHECK] --peer-auto link decision (better / keep / thresholds / invalid / swap guard): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

static bool test_dsa_kv_quant_parity() {
    if (nc_kv_row_bytes(256, NcKvType::BF16) != 512 ||
        nc_kv_row_bytes(256, NcKvType::Q8_0) != 272 ||
        nc_kv_row_bytes(256, NcKvType::Q4_0) != 144) {
        std::printf("[FAIL] nc_kv_row_bytes mismatch\n");
        return false;
    }

    const int kv_len = 640;
    const int n_heads = 16;
    const int head_dim = 256;
    const int topk = 256;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &x, 4);
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float x = 0.0f; std::memcpy(&x, &u, 4); return x;
    };

    std::vector<uint16_t> h_k((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_v((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_q((size_t)n_heads * head_dim);
    for (auto& x : h_k) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_q) x = f32_to_bf16_u16(dist(rng));
    // Give 16 keys (even indices, present in sparse_idx) realistic alignment with the 16 Q heads
    for (int h = 0; h < n_heads; ++h) {
        int t_sig = ((h * 19) % (kv_len / 2)) * 2;
        for (int d = 0; d < head_dim; ++d) {
            float kv = bf16_u16_to_f32(h_k[(size_t)t_sig * head_dim + d]) + 0.8f * bf16_u16_to_f32(h_q[(size_t)h * head_dim + d]);
            h_k[(size_t)t_sig * head_dim + d] = f32_to_bf16_u16(kv);
        }
    }

    std::vector<int32_t> h_sparse(topk);
    for (int i = 0; i < topk; ++i) h_sparse[i] = (i * 2) % kv_len;

    void *d_k_in = nullptr, *d_v_in = nullptr, *d_q = nullptr, *d_sp = nullptr;
    void *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
    void *d_k_q8 = nullptr, *d_v_q8 = nullptr;
    void *d_k_q4 = nullptr, *d_v_q4 = nullptr;
    void *d_o_bf16 = nullptr, *d_o_q8 = nullptr, *d_o_q4 = nullptr;
    void *d_split_o = nullptr, *d_split_ml = nullptr;

    cudaMalloc(&d_k_in, h_k.size() * 2);
    cudaMalloc(&d_v_in, h_v.size() * 2);
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_sp, h_sparse.size() * sizeof(int32_t));
    cudaMalloc(&d_k_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_v_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_k_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_v_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_k_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_v_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_o_bf16, h_q.size() * 2);
    cudaMalloc(&d_o_q8, h_q.size() * 2);
    cudaMalloc(&d_o_q4, h_q.size() * 2);
    cudaMalloc(&d_split_o, (size_t)n_heads * 32 * head_dim * sizeof(float));
    cudaMalloc(&d_split_ml, (size_t)n_heads * 32 * 2 * sizeof(float));

    cudaMemcpy(d_k_in, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_in, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Append in two chunks (600 + 40) to exercise pos_start > 0
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_bf16, d_v_bf16, 0, 600, head_dim, 0, NcKvType::BF16);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_bf16, d_v_bf16, 600, 40, head_dim, 0, NcKvType::BF16);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q8, d_v_q8, 0, 600, head_dim, 0, NcKvType::Q8_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q8, d_v_q8, 600, 40, head_dim, 0, NcKvType::Q8_0);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q4, d_v_q4, 0, 600, head_dim, 0, NcKvType::Q4_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q4, d_v_q4, 600, 40, head_dim, 0, NcKvType::Q4_0);

    auto run_and_cos = [&](const int32_t* sp, double& cos_q8, double& cos_q4) {
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_bf16, d_v_bf16, sp, topk, (__nv_bfloat16*)d_o_bf16, (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::BF16);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q8,   d_v_q8,   sp, topk, (__nv_bfloat16*)d_o_q8,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q8_0);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q4,   d_v_q4,   sp, topk, (__nv_bfloat16*)d_o_q4,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q4_0);
        cudaDeviceSynchronize();

        std::vector<uint16_t> o_b(h_q.size()), o_8(h_q.size()), o_4(h_q.size());
        cudaMemcpy(o_b.data(), d_o_bf16, h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_8.data(), d_o_q8,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_4.data(), d_o_q4,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        auto calc_cos = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double fa = bf16_u16_to_f32(a[i]), fb = bf16_u16_to_f32(b[i]);
                dot += fa * fb; na += fa * fa; nb += fb * fb;
            }
            return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        };
        cos_q8 = calc_cos(o_b, o_8);
        cos_q4 = calc_cos(o_b, o_4);
    };

    double c8_dense = 0.0, c4_dense = 0.0, c8_sp = 0.0, c4_sp = 0.0;
    run_and_cos(nullptr, c8_dense, c4_dense);
    run_and_cos((const int32_t*)d_sp, c8_sp, c4_sp);

    cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_q); cudaFree(d_sp);
    cudaFree(d_k_bf16); cudaFree(d_v_bf16);
    cudaFree(d_k_q8); cudaFree(d_v_q8);
    cudaFree(d_k_q4); cudaFree(d_v_q4);
    cudaFree(d_o_bf16); cudaFree(d_o_q8); cudaFree(d_o_q4);
    cudaFree(d_split_o); cudaFree(d_split_ml);

    bool pass = (c8_dense > 0.9995 && c4_dense > 0.985 && c8_sp > 0.9995 && c4_sp > 0.985);
    std::printf("[%s] DSA KV quant parity (dense: Q8_0 cos=%.6f, Q4_0 cos=%.6f | sparse: Q8_0 cos=%.6f, Q4_0 cos=%.6f)\n",
                pass ? "PASS/CHECK" : "FAIL", c8_dense, c4_dense, c8_sp, c4_sp);
    return pass;
}

// MTP speculative sampling (nc_sampling.hpp) must emit tokens distributed exactly as plain sampling with the same
// temperature / top_p / min_p / top_k. CPU only, fixed seeds.
static double ut_total_variation(const std::vector<double>& p, const std::vector<long>& cnt, long n) {
    double tv = 0.0;
    for (size_t i = 0; i < p.size(); ++i) tv += std::fabs((double)cnt[i] / (double)n - p[i]);
    return 0.5 * tv;
}

static bool test_mtp_spec_sampling_single_step() {
    const int V = 64;
    const long N = 400000;
    const NcSamplingParams cfgs[4] = {{1.0f, 1.0f, 0.005f, 0}, {0.7f, 0.9f, 0.0f, 20},
                                      {1.3f, 0.95f, 0.05f, 0}, {1.0f, 1.0f, 0.0f, 0}};
    std::mt19937_64 rng(12345);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    bool ok = true;
    int cases = 0;
    double worst_tv = 0.0, worst_tv_plain = 0.0, worst_acc_err = 0.0;
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<float> lg((size_t)V);
        for (auto& x : lg) x = nd(rng);
        for (const auto& sp : cfgs) {
            NcSamplingDist d;
            nc_sampling_dist(lg.data(), V, sp, d);
            std::vector<double> p((size_t)V, 0.0);
            for (size_t i = 0; i < d.ids.size(); ++i) p[(size_t)d.ids[i]] = d.w[i] / d.total;
            int outside = -1;   // a token the filters removed: must always be rejected
            for (int t = 0; t < V && outside < 0; ++t) if (p[(size_t)t] == 0.0) outside = t;
            const int drafts[3] = {d.ids[0], d.ids[d.ids.size() / 2], outside};
            for (int draft : drafts) {
                if (draft < 0) continue;
                std::vector<long> cnt((size_t)V, 0), cnt_plain((size_t)V, 0);
                long acc = 0;
                for (long n = 0; n < N; ++n) {
                    bool a = false;
                    cnt[(size_t)nc_spec_accept_or_resample(d, draft, rng, a)]++;
                    acc += a;
                    cnt_plain[(size_t)nc_sample_dist(d, rng)]++;
                }
                long leaked = 0;
                for (int t = 0; t < V; ++t) if (p[(size_t)t] == 0.0) leaked += cnt[(size_t)t];
                const double tv = ut_total_variation(p, cnt, N);
                const double tv_plain = ut_total_variation(p, cnt_plain, N);
                const double acc_err = std::fabs((double)acc / (double)N - p[(size_t)draft]);
                worst_tv = std::max(worst_tv, tv);
                worst_tv_plain = std::max(worst_tv_plain, tv_plain);
                worst_acc_err = std::max(worst_acc_err, acc_err);
                if (!(tv < 0.006) || leaked != 0 || !(acc_err < 0.004)) ok = false;
                ++cases;
            }
        }
    }
    std::printf("[PASS/CHECK] MTP speculative sampling, one step (%d cases x %ld draws): max TV %.5f (plain sampling %.5f), "
                "max |accept rate - p(draft)| %.5f: %s\n", cases, N, worst_tv, worst_tv_plain, worst_acc_err, ok ? "OK" : "FAIL");
    return ok;
}

// Whole draft chains through nc_spec_verify_drafts on a toy model: the joint distribution of the first three emitted
// tokens must equal the product of the target conditionals, whatever the draft depth.
static bool test_mtp_spec_sampling_chain() {
    const int V = 8, L = 3;
    const long N = 1000000;
    const NcSamplingParams sp{0.8f, 0.95f, 0.02f, 0};
    auto mix = [](uint64_t x) {   // splitmix64 finalizer
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    auto ctx_hash = [&](const std::vector<int>& ctx) {
        uint64_t h = 0x243F6A8885A308D3ull;
        for (int t : ctx) h = mix(h ^ (uint64_t)(t + 1));
        return h;
    };
    auto toy_logits = [&](const std::vector<int>& ctx, std::vector<float>& out) {   // logits in [-3, 3)
        uint64_t h = ctx_hash(ctx);
        out.resize((size_t)V);
        for (auto& x : out) { h = mix(h); x = (float)((double)(h >> 11) * 0x1.0p-53 * 6.0 - 3.0); }
    };
    auto toy_draft = [&](const std::vector<int>& ctx) {   // deterministic drafter: usually the argmax, sometimes not
        std::vector<float> lg;
        toy_logits(ctx, lg);
        const uint64_t h = ctx_hash(ctx) >> 7;
        return (h % 3 == 0) ? (int)((h >> 3) % V) : nc_argmax_logits(lg.data(), V);
    };
    std::vector<double> p_ref((size_t)V * V * V, 0.0);
    {
        std::vector<float> lg;
        NcSamplingDist d0, d1, d2;
        toy_logits({}, lg);
        nc_sampling_dist(lg.data(), V, sp, d0);
        for (size_t a = 0; a < d0.ids.size(); ++a) {
            toy_logits({d0.ids[a]}, lg);
            nc_sampling_dist(lg.data(), V, sp, d1);
            for (size_t b = 0; b < d1.ids.size(); ++b) {
                toy_logits({d0.ids[a], d1.ids[b]}, lg);
                nc_sampling_dist(lg.data(), V, sp, d2);
                for (size_t c = 0; c < d2.ids.size(); ++c) {
                    p_ref[((size_t)d0.ids[a] * V + (size_t)d1.ids[b]) * V + (size_t)d2.ids[c]] =
                        (d0.w[a] / d0.total) * (d1.w[b] / d1.total) * (d2.w[c] / d2.total);
                }
            }
        }
    }
    bool ok = true;
    std::mt19937_64 rng(777);
    for (int depth = 0; depth <= 3; ++depth) {   // depth 0: no drafts, i.e. plain sampling (the control)
        std::vector<long> cnt(p_ref.size(), 0);
        long drafted = 0, accepted = 0;
        bool depth_ok = true;
        std::vector<int> out, drafts, step, ctx;
        std::vector<std::vector<float>> rows;
        for (long n = 0; n < N; ++n) {
            out.clear();
            while ((int)out.size() < L) {
                drafts.clear();
                ctx = out;
                for (int k = 0; k < depth; ++k) { drafts.push_back(toy_draft(ctx)); ctx.push_back(drafts.back()); }
                rows.assign((size_t)depth + 1, {});
                auto target = [&](int i) -> const float* {
                    std::vector<int> c = out;
                    c.insert(c.end(), drafts.begin(), drafts.begin() + i);
                    toy_logits(c, rows[(size_t)i]);
                    return rows[(size_t)i].data();
                };
                step.clear();
                const int acc = nc_spec_verify_drafts(drafts, V, sp, target, rng, step);
                if (acc < 0 || (int)step.size() != acc + 1) { depth_ok = false; break; }
                drafted += depth;
                accepted += acc;
                out.insert(out.end(), step.begin(), step.end());
            }
            if (!depth_ok) break;
            cnt[((size_t)out[0] * V + (size_t)out[1]) * V + (size_t)out[2]]++;
        }
        long leaked = 0;
        for (size_t i = 0; i < p_ref.size(); ++i) if (p_ref[i] == 0.0) leaked += cnt[i];
        const double tv = ut_total_variation(p_ref, cnt, N);
        depth_ok = depth_ok && tv < 0.01 && leaked == 0;
        ok &= depth_ok;
        std::printf("[PASS/CHECK] MTP speculative sampling, draft chains depth %d (%ld x %d tokens): TV %.5f over %zu "
                    "outcomes, accept %.1f%%: %s\n", depth, N, L, tv, p_ref.size(),
                    100.0 * (double)accepted / (double)std::max(1L, drafted), depth_ok ? "OK" : "FAIL");
    }
    return ok;
}

static bool test_tekken_consecutive_turns() {
    using Msg = TekkenTokenizer::ChatMessage;
    using TC  = TekkenTokenizer::ToolCall;
    std::vector<Msg> in = {
        {"system", "sys", "", {}},
        {"user", "x", "", {}},
        {"user", "y", "", {}},
        {"user", "", "", {}},
        {"assistant", "a", "think1", {}},
        {"assistant", "b", "", {TC{"f", "{}"}}},
        {"tool", "res1", "", {}},
        {"tool", "res2", "", {}},
    };
    auto out = TekkenTokenizer::normalize_v15_messages(in);
    bool pass = (out.size() == 4) &&
                (out[0].role == "user" && out[0].content == "x\n\ny") &&
                (out[1].role == "assistant" && out[1].content == "a\n\nb" &&
                 out[1].reasoning_content == "think1" && out[1].tool_calls.size() == 1 &&
                 out[1].tool_calls[0].name == "f") &&
                (out[2].role == "tool" && out[2].content == "res1") &&
                (out[3].role == "tool" && out[3].content == "res2");
    std::printf("[%s] Tekken v15 consecutive user/assistant normalization (8->4 turns)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_tekken_available_tools_placement() {
    using Msg = TekkenTokenizer::ChatMessage;
    TekkenTokenizer tok;
    const std::string tools_json = "[{\"type\":\"function\"}]";
    auto idx_of = [](const std::vector<int>& v, int id) -> ptrdiff_t {
        auto it = std::find(v.begin(), v.end(), id);
        return it == v.end() ? -1 : (it - v.begin());
    };

    // 1. System + tools: [SYSTEM_PROMPT]...[/SYSTEM_PROMPT][AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS][MODEL_SETTINGS]...
    std::vector<Msg> both = {
        {"system", "Be brief", "", {}},
        {"user", "Hi", "", {}},
    };
    auto ids_both = tok.encode_chat_v15_messages(both, "low", tools_json);
    const ptrdiff_t p_sys = idx_of(ids_both, TekkenTokenizer::ID_SYS);
    const ptrdiff_t p_sys_end = idx_of(ids_both, TekkenTokenizer::ID_SYS_END);
    const ptrdiff_t p_tools = idx_of(ids_both, TekkenTokenizer::ID_AVAIL_TOOLS);
    const ptrdiff_t p_tools_end = idx_of(ids_both, TekkenTokenizer::ID_AVAIL_TOOLS_END);
    const ptrdiff_t p_settings = idx_of(ids_both, TekkenTokenizer::ID_SETTINGS);
    bool pass = (p_sys == 1) && (p_sys_end > p_sys) &&
                (p_tools == p_sys_end + 1) && (p_tools_end > p_tools) &&
                (p_settings == p_tools_end + 1);

    // 2. Tools without system: no [SYSTEM_PROMPT] wrapper, [AVAILABLE_TOOLS] directly after BOS
    std::vector<Msg> tools_only = {{"user", "Hi", "", {}}};
    auto ids_only = tok.encode_chat_v15_messages(tools_only, "low", tools_json);
    pass &= (idx_of(ids_only, TekkenTokenizer::ID_SYS) == -1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_SYS_END) == -1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_AVAIL_TOOLS) == 1) &&
            (idx_of(ids_only, TekkenTokenizer::ID_SETTINGS) == idx_of(ids_only, TekkenTokenizer::ID_AVAIL_TOOLS_END) + 1);

    std::printf("[%s] Tekken v15 [AVAILABLE_TOOLS] placed after [/SYSTEM_PROMPT] before [MODEL_SETTINGS]\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_f32_to_bf16_cpu() {
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);
    const size_t N = 1029; // non-multiple of 8 to test scalar tail too
    std::vector<float> src(N);
    for (size_t i = 0; i < N; ++i) src[i] = dist(rng);
    // Inject edge cases: 0, -0, ties, inf, -inf, NaN
    src[0] = 0.0f;
    src[1] = -0.0f;
    uint32_t tie_even = 0x3F808000u; std::memcpy(&src[2], &tie_even, 4);
    uint32_t tie_odd  = 0x3F818000u; std::memcpy(&src[3], &tie_odd, 4);
    src[4] = std::numeric_limits<float>::infinity();
    src[5] = -std::numeric_limits<float>::infinity();
    src[6] = std::numeric_limits<float>::quiet_NaN();

    std::vector<uint16_t> dst(N, 0);
    nc_f32_to_bf16_cpu(src.data(), dst.data(), N);
    int bad = 0;
    for (size_t i = 0; i < N; ++i) {
        uint32_t u = 0; std::memcpy(&u, &src[i], 4);
        uint16_t ref = ((u & 0x7FFFFFFFu) > 0x7F800000u)
                       ? static_cast<uint16_t>((u >> 16) | 0x0040u)
                       : static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
        if (dst[i] != ref) ++bad;
    }
    bool pass = (bad == 0);
    std::printf("[%s] AVX2 f32->bf16 CPU staging parity (N=%zu): bad=%d\n",
                pass ? "PASS/CHECK" : "FAIL", N, bad);
    return pass;
}

static bool test_prefill_bf16_f16_linear() {
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(202612);
    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K), h_w_bf16(N * K), h_w_f16(N * K);
    std::vector<float> ref_bf16(M * N, 0.0f), ref_f16(M * N, 0.0f);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));
    for (int i = 0; i < N * K; ++i) {
        float v = nd(rng);
        h_w_bf16[i] = f32_to_bf16(v);
        h_w_f16[i] = ut_f32_to_f16(v);
    }
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double sb = 0.0, sf = 0.0;
            for (int k = 0; k < K; ++k) {
                double a = bf16_to_f32(h_a[m * K + k]);
                sb += a * bf16_to_f32(h_w_bf16[n * K + k]);
                sf += a * nc_dq::fp16_to_f32(h_w_f16[n * K + k]);
            }
            ref_bf16[m * N + n] = (float)sb;
            ref_f16[m * N + n]  = (float)sf;
        }
    }

    cublasHandle_t handle = nullptr;
    cublasCreate(&handle);
    const size_t scr_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    __nv_bfloat16 *da = nullptr, *dw_bf16 = nullptr, *dc_bf16 = nullptr, *dscr = nullptr;
    uint8_t* dw_f16 = nullptr;
    float* dc_f32 = nullptr;
    cudaMalloc(&da, M * K * 2);
    cudaMalloc(&dw_bf16, N * K * 2);
    cudaMalloc(&dw_f16, N * K * 2);
    cudaMalloc(&dc_bf16, M * N * 2);
    cudaMalloc(&dc_f32, M * N * 4);
    cudaMalloc(&dscr, scr_elems * 2);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_bf16, h_w_bf16.data(), N * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw_f16, h_w_f16.data(), N * K * 2, cudaMemcpyHostToDevice);

    auto cos_f32 = [&](const std::vector<float>& ref) -> double {
        std::vector<float> got(M * N);
        cudaMemcpy(got.data(), dc_f32, M * N * 4, cudaMemcpyDeviceToHost);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < M * N; ++i) { d += got[i] * ref[i]; na += got[i] * got[i]; nb += ref[i] * ref[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };
    auto cos_bf16 = [&](const std::vector<float>& ref) -> double {
        std::vector<uint16_t> got(M * N);
        cudaMemcpy(got.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
        double d = 0, na = 0, nb = 0;
        for (int i = 0; i < M * N; ++i) { float v = bf16_to_f32(got[i]); d += v * ref[i]; na += v * v; nb += ref[i] * ref[i]; }
        return d / (std::sqrt(na * nb) + 1e-12);
    };

    NcLinearWeight wb{}; wb.qtype = NcQuantType::BF16; wb.bf16 = dw_bf16; wb.N = N; wb.K = K;
    nc_linear(handle, da, wb, dc_bf16, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    nc_linear_f32(handle, da, wb, dc_f32, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();
    double cb_b = cos_bf16(ref_bf16), cb_f = cos_f32(ref_bf16);

    NcLinearWeight wf{}; wf.qtype = NcQuantType::F16; wf.raw = dw_f16; wf.N = N; wf.K = K;
    nc_linear(handle, da, wf, dc_bf16, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    nc_linear_f32(handle, da, wf, dc_f32, M, dscr, nullptr, nullptr, nullptr, scr_elems);
    cudaDeviceSynchronize();
    double cf_b = cos_bf16(ref_f16), cf_f = cos_f32(ref_f16);

    cudaFree(da); cudaFree(dw_bf16); cudaFree(dw_f16); cudaFree(dc_bf16); cudaFree(dc_f32); cudaFree(dscr);
    cublasDestroy(handle);
    bool pass = (cb_b > 0.9999) && (cb_f > 0.99999) && (cf_b > 0.9999) && (cf_f > 0.99999);
    std::printf("[%s] Prefill Linear BF16/F16 (M=%d): BF16(bf16=%.7f f32=%.7f) F16(bf16=%.7f f32=%.7f)\n",
                pass ? "PASS/CHECK" : "FAIL", M, cb_b, cb_f, cf_b, cf_f);
    return pass;
}

static bool test_http_json_escape_utf8() {
    // Valid ASCII, 2-byte (é), 3-byte (€), 4-byte (😀), plus invalid/truncated bytes (0x9c, 0xc5)
    std::string raw = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 ";
    raw.push_back((char)0x9C);
    raw.push_back((char)0xC5);
    std::string esc = http_detail::json_escape(raw);
    std::string expected = "hi \xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80 \xEF\xBF\xBD\xEF\xBF\xBD";
    bool pass = (esc == expected);
    std::printf("[%s] HTTP json_escape UTF-8 sanitization (valid + 0x9c/0xc5)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

static bool test_gdp_wy_prefill_parity() {
    const int H = 24, dk = 128, dv = 64, hh = 3;
    const float decay_lb = -0.35f;
    bool ok = true;

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    const size_t ws_bytes = nc_gdp_wy_workspace_bytes(128, H);
    void* d_ws = nullptr;
    cudaMalloc(&d_ws, ws_bytes);

    for (int mode = 0; mode < 2; ++mode) {
        const bool is_gguf = (mode == 1);
        const int T = (mode == 0) ? 96 : 77; // test both exact multiple of 32 and partial tail chunk
        std::mt19937 rng(77700 + mode);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        auto rand_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
            return v;
        };
        auto hq   = rand_bf16((size_t)T * H * dk);
        auto hk   = rand_bf16((size_t)T * H * hh * dk);
        auto hv   = rand_bf16((size_t)T * H * hh * dv);
        auto hdec = rand_bf16((size_t)T * H);
        auto hbet = rand_bf16((size_t)T * H * hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) {
            float alog = -0.6f + 0.08f * h;
            hA[h]  = is_gguf ? -std::exp(alog) : alog;
            hdt[h] = -0.8f + 0.04f * h;
        }
        for (auto& x : hssm0) x = nd(rng) * 0.25f;

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *do_ref, *do_wy;
        float *dA, *ddt, *ds_ref, *ds_wy;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2);
        cudaMalloc(&do_ref, (size_t)T * H * dv * 2); cudaMalloc(&do_wy, (size_t)T * H * dv * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&ds_ref, hssm0.size() * 4); cudaMalloc(&ds_wy, hssm0.size() * 4);

        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_ref, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ds_wy,  hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, ds_ref, do_ref,
                          T, H, dk, dv, hh, decay_lb, nullptr, nullptr, is_gguf, is_gguf);
        bool ran = nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, dq, dkp, dvp, ddec, dbet,
                                     dA, ddt, ds_wy, do_wy, T, H, decay_lb, nullptr, is_gguf, is_gguf);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref((size_t)T * H * dv), ho_wy((size_t)T * H * dv);
        std::vector<float> hs_ref(hssm0.size()), hs_wy(hssm0.size());
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_wy.data(),  do_wy,  ho_wy.size() * 2,  cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_ref.data(), ds_ref, hs_ref.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hs_wy.data(),  ds_wy,  hs_wy.size() * 4,  cudaMemcpyDeviceToHost);

        double o_dot = 0, o_na = 0, o_nb = 0, o_max = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_wy[i]);
            o_dot += a * b; o_na += a * a; o_nb += b * b;
            o_max = std::max(o_max, std::abs(a - b));
        }
        double o_cos = o_dot / (std::sqrt(o_na * o_nb) + 1e-12);

        double s_dot = 0, s_na = 0, s_nb = 0, s_max = 0;
        for (size_t i = 0; i < hs_ref.size(); ++i) {
            double a = hs_ref[i], b = hs_wy[i];
            s_dot += a * b; s_na += a * a; s_nb += b * b;
            s_max = std::max(s_max, std::abs(a - b));
        }
        double s_cos = s_dot / (std::sqrt(s_na * s_nb) + 1e-12);
        bool pass = ran && o_cos > 0.99999 && s_cos > 0.99999 && o_max < 2e-2 && s_max < 2e-3;
        std::printf("[%s] GDP WY Chunked Prefill (%s, T=%d): out_cos=%.7f max=%.5f | ssm_cos=%.7f max=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", is_gguf ? "GGUF" : "ST", T, o_cos, o_max, s_cos, s_max);
        ok &= pass;

        if (mode == 0) {
            // Timing check on T=256 (standard prefill chunk)
            const int Tb = 256;
            __nv_bfloat16 *bq, *bk, *bv, *bdec, *bbet, *bo;
            cudaMalloc(&bq, (size_t)Tb * H * dk * 2);
            cudaMalloc(&bk, (size_t)Tb * H * hh * dk * 2);
            cudaMalloc(&bv, (size_t)Tb * H * hh * dv * 2);
            cudaMalloc(&bdec, (size_t)Tb * H * 2);
            cudaMalloc(&bbet, (size_t)Tb * H * hh * 2);
            cudaMalloc(&bo, (size_t)Tb * H * dv * 2);
            cudaMemset(bq, 0x3C, (size_t)Tb * H * dk * 2);
            cudaMemset(bk, 0x3C, (size_t)Tb * H * hh * dk * 2);
            cudaMemset(bv, 0x3C, (size_t)Tb * H * hh * dv * 2);
            cudaMemset(bdec, 0, (size_t)Tb * H * 2);
            cudaMemset(bbet, 0, (size_t)Tb * H * hh * 2);
            nc_gdp_recurrence(bq, bk, bv, bdec, bbet, dA, ddt, ds_ref, bo, Tb, H, dk, dv, hh, decay_lb, nullptr);
            nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, bq, bk, bv, bdec, bbet, dA, ddt, ds_wy, bo, Tb, H, decay_lb, nullptr);
            cudaDeviceSynchronize();
            cudaEvent_t e0, e1, e2;
            cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
            cudaEventRecord(e0);
            for (int it = 0; it < 5; ++it)
                nc_gdp_recurrence(bq, bk, bv, bdec, bbet, dA, ddt, ds_ref, bo, Tb, H, dk, dv, hh, decay_lb, nullptr);
            cudaEventRecord(e1);
            for (int it = 0; it < 5; ++it)
                nc_gdp_wy_prefill(cublas, d_ws, ws_bytes, bq, bk, bv, bdec, bbet, dA, ddt, ds_wy, bo, Tb, H, decay_lb, nullptr);
            cudaEventRecord(e2);
            cudaEventSynchronize(e2);
            float ms_ref = 0.0f, ms_wy = 0.0f;
            cudaEventElapsedTime(&ms_ref, e0, e1);
            cudaEventElapsedTime(&ms_wy,  e1, e2);
            std::printf("[BENCH] GDP Prefill (T=%d, H=%d): seq=%.3fms wy=%.3fms (%.2fx)\n",
                        Tb, H, ms_ref * 0.2f, ms_wy * 0.2f, ms_ref / (ms_wy + 1e-6f));
            cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
            cudaFree(bq); cudaFree(bk); cudaFree(bv); cudaFree(bdec); cudaFree(bbet); cudaFree(bo);
        }

        cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet);
        cudaFree(do_ref); cudaFree(do_wy); cudaFree(dA); cudaFree(ddt); cudaFree(ds_ref); cudaFree(ds_wy);
    }

    cudaFree(d_ws);
    cublasDestroy(cublas);
    return ok;
}

static bool test_mqa_tiled_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 8) {
        std::printf("[PASS/CHECK] MQA Tiled MMA TC Prefill: skipped on sm_%d (< sm_80)\n", cc_major * 10);
        return true;
    }

    bool ok = true;
    const int D = 256, topk = 2048;
    struct Case { int T; int pos_start; int H; bool sparse; const char* tag; };
    const Case cases[] = {
        {64,  2048, 16, false, "dense-H16"},
        {64,  1024, 32, false, "dense-H32"},
        {64,  4096, 16, true,  "sparse-H16"},
    };
    for (const auto& tc : cases) {
        const int kv_len = tc.pos_start + tc.T;
        std::mt19937 rng(88800 + tc.H + (tc.sparse ? 100 : 0));
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        std::vector<uint16_t> hq((size_t)tc.T * tc.H * D);
        std::vector<uint16_t> hk((size_t)kv_len * D);
        std::vector<uint16_t> hv((size_t)kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));
        std::vector<int32_t> hsp;
        if (tc.sparse) {
            hsp.resize((size_t)tc.T * topk);
            for (int t = 0; t < tc.T; ++t) {
                const int max_p = tc.pos_start + t;
                for (int i = 0; i < topk; ++i) {
                    hsp[(size_t)t * topk + i] = (i * 2) % (max_p + 1);
                }
            }
        }

        __nv_bfloat16 *dq, *dk, *dv, *do_ref, *do_tc;
        int32_t* dsp = nullptr;
        float *dso, *dsml;
        cudaMalloc(&dq, hq.size() * 2);
        cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2);
        cudaMalloc(&do_ref, hq.size() * 2);
        cudaMalloc(&do_tc,  hq.size() * 2);
        cudaMalloc(&dso, (size_t)tc.H * 32 * D * 4);
        cudaMalloc(&dsml, (size_t)tc.H * 32 * 2 * 4);
        if (tc.sparse) {
            cudaMalloc(&dsp, hsp.size() * 4);
            cudaMemcpy(dsp, hsp.data(), hsp.size() * 4, cudaMemcpyHostToDevice);
        }
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, false);
        nc_mqa_attention(dq, dk, dv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, true);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref(hq.size()), ho_tc(hq.size());
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_tc.data(),  do_tc,  ho_tc.size() * 2,  cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_d = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_tc[i]);
            dot += a * b; na += a * a; nb += b * b;
            max_d = std::max(max_d, std::abs(a - b));
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);

        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, dk, dv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, false);
        cudaEventRecord(e1);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, dk, dv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, true);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float ms_ref = 0.0f, ms_tc = 0.0f;
        cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventElapsedTime(&ms_tc,  e1, e2);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);

        bool pass = (cos_s > 0.99999 && max_d < 2e-2);
        std::printf("[%s] MQA Tiled MMA TC (%s, T=%d, kv=%d): cos=%.7f max=%.5f | ref=%.3fms tc=%.3fms (%.2fx)\n",
                    pass ? "PASS/CHECK" : "FAIL", tc.tag, tc.T, kv_len, cos_s, max_d,
                    ms_ref * 0.2f, ms_tc * 0.2f, ms_ref / (ms_tc + 1e-6f));
        ok &= pass;

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_ref); cudaFree(do_tc);
        cudaFree(dso); cudaFree(dsml);
        if (dsp) cudaFree(dsp);
    }
    return ok;
}

static bool test_gdp_warp_fast_paths() {
    bool ok = true;
    /* 1. nc_gdp_recurrence with ssm_hist != nullptr (MTP rollback snapshots) + hh_outer + prebaked A */
    {
        const int T = 4, H = 24, dk = 128, dv = 64, n_hh = 3;
        const float decay_lb = -20.0f;
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        auto mk_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = f32_to_bf16(dist(rng));
            return v;
        };
        auto hq = mk_bf16((size_t)T * H * dk);
        auto hk = mk_bf16((size_t)T * H * n_hh * dk);
        auto hv = mk_bf16((size_t)T * H * n_hh * dv);
        auto hdec = mk_bf16((size_t)T * H);
        auto hbet = mk_bf16((size_t)T * H * n_hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) { hA[h] = -std::exp(dist(rng)); hdt[h] = dist(rng); }
        for (auto& x : hssm0) x = dist(rng) * 0.25f;

        std::vector<float> ref_s = hssm0;
        std::vector<float> ref_hist((size_t)T * H * dv * dk, 0.0f);
        std::vector<float> ref_o((size_t)T * H * dv, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                float d_in = bf16_to_f32(hdec[(size_t)t * H + h]) + hdt[h];
                float sp = (d_in <= 20.0f) ? std::log1p(std::exp(d_in)) : d_in;
                float dec_f = std::exp(std::max(hA[h] * sp, decay_lb));
                float* S = ref_s.data() + (size_t)h * dv * dk;
                for (int i = 0; i < dv * dk; ++i) S[i] *= dec_f;
                for (int hh = 0; hh < n_hh; ++hh) {
                    size_t kh = ((size_t)t * n_hh + hh) * H + h;
                    double ksq = 0.0;
                    std::vector<double> kf(dk);
                    for (int i = 0; i < dk; ++i) { kf[i] = bf16_to_f32(hk[kh * dk + i]); ksq += kf[i] * kf[i]; }
                    double kinv = 1.0 / std::sqrt(ksq + 1e-6);
                    for (int i = 0; i < dk; ++i) kf[i] *= kinv;
                    double bet = 1.0 / (1.0 + std::exp(-(double)bf16_to_f32(hbet[kh])));
                    for (int r = 0; r < dv; ++r) {
                        double kv = 0.0;
                        for (int i = 0; i < dk; ++i) kv += (double)S[(size_t)r * dk + i] * kf[i];
                        double delta = ((double)bf16_to_f32(hv[kh * dv + r]) - kv) * bet;
                        for (int i = 0; i < dk; ++i) S[(size_t)r * dk + i] = (float)((double)S[(size_t)r * dk + i] + delta * kf[i]);
                    }
                }
                double qsq = 0.0;
                std::vector<double> qf(dk);
                for (int i = 0; i < dk; ++i) { qf[i] = bf16_to_f32(hq[((size_t)t * H + h) * dk + i]); qsq += qf[i] * qf[i]; }
                double qinv = 1.0 / (std::sqrt(qsq + 1e-6) * std::sqrt((double)dk));
                for (int i = 0; i < dk; ++i) qf[i] *= qinv;
                for (int r = 0; r < dv; ++r) {
                    double acc = 0.0;
                    for (int i = 0; i < dk; ++i) acc += (double)S[(size_t)r * dk + i] * qf[i];
                    ref_o[((size_t)t * H + h) * dv + r] = (float)acc;
                }
                std::memcpy(ref_hist.data() + ((size_t)t * H + h) * dv * dk, S, (size_t)dv * dk * sizeof(float));
            }
        }

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
        float *dA, *ddt, *dssm, *dhist;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_o.size() * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&dssm, hssm0.size() * 4); cudaMalloc(&dhist, ref_hist.size() * 4);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dssm, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout,
                          T, H, dk, dv, n_hh, decay_lb, nullptr, dhist, true, true);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(ref_o.size());
        std::vector<float> gs(ref_s.size()), gh(ref_hist.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(gs.data(), dssm, gs.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gh.data(), dhist, gh.size() * 4, cudaMemcpyDeviceToHost);
        double max_o = 0.0, max_s = 0.0, max_h = 0.0;
        for (size_t i = 0; i < go.size(); ++i)
            max_o = std::max(max_o, (double)std::abs(bf16_to_f32(go[i]) - bf16_to_f32(f32_to_bf16(ref_o[i]))));
        for (size_t i = 0; i < gs.size(); ++i) max_s = std::max(max_s, (double)std::abs(gs[i] - ref_s[i]));
        for (size_t i = 0; i < gh.size(); ++i) max_h = std::max(max_h, (double)std::abs(gh[i] - ref_hist[i]));
        bool pass = (max_o <= 1e-2 && max_s < 1e-4 && max_h < 1e-4);
        std::printf("[%s] GDP warp128x8 MTP+ssm_hist+hh_outer (T=4, H=24): max_o=%.6f max_s=%.2e max_hist=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", max_o, max_s, max_h);
        ok &= pass;
        cudaFree(dhist); cudaFree(dssm); cudaFree(ddt); cudaFree(dA);
        cudaFree(dout); cudaFree(dbet); cudaFree(ddec); cudaFree(dvp); cudaFree(dkp); cudaFree(dq);
    }

    /* 2. nc_gdp_o_norm_gated prefill warp64 path (T=64, H=24, dv=64, out_act_q8=nullptr) */
    {
        const int T = 64, H = 24, dv = 64;
        const float eps = 1e-5f;
        std::mt19937 rng(5151);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<uint16_t> hx((size_t)T * H * dv), hz((size_t)T * H * dv), hw((size_t)H * dv);
        for (auto& x : hx) x = f32_to_bf16(dist(rng));
        for (auto& x : hz) x = f32_to_bf16(dist(rng));
        for (auto& x : hw) x = f32_to_bf16(dist(rng) + 1.0f);
        __nv_bfloat16 *dx, *dz, *dw, *dout;
        cudaMalloc(&dx, hx.size() * 2); cudaMalloc(&dz, hz.size() * 2);
        cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dout, hx.size() * 2);
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dz, hz.data(), hz.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        nc_gdp_o_norm_gated(dx, dz, dw, dout, T, H, dv, eps, nullptr, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(hx.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        double max_d = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                size_t base = ((size_t)t * H + h) * dv;
                double ss = 0.0;
                double g[64];
                for (int i = 0; i < dv; ++i) {
                    double zv = bf16_to_f32(hz[base + i]);
                    g[i] = bf16_to_f32(hx[base + i]) * (zv / (1.0 + std::exp(-zv)));
                    ss += g[i] * g[i];
                }
                double inv = 1.0 / std::sqrt(ss / (double)dv + (double)eps);
                for (int i = 0; i < dv; ++i) {
                    float ref = bf16_to_f32(f32_to_bf16((float)(g[i] * inv * (double)bf16_to_f32(hw[(size_t)h * dv + i]))));
                    max_d = std::max(max_d, (double)std::abs(bf16_to_f32(go[base + i]) - ref));
                }
            }
        }
        bool pass = (max_d <= 1e-2);
        std::printf("[%s] GDP o_norm_gated warp64 prefill (T=64, H=24, dv=64): max_abs=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", max_d);
        ok &= pass;
        cudaFree(dout); cudaFree(dw); cudaFree(dz); cudaFree(dx);
    }
    return ok;
}

static bool test_prefix_split_pos() {
    constexpr int EOS = 2, INST = 3, INST_END = 4, THINK = 34, THINK_END = 35;
    bool ok = true;
    // Turn 1 reasoning_effort=none: ends with [/INST][THINK][/THINK] -> split right after [/INST]
    const std::vector<int> t1_none = {1, INST, 100, 101, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t1_none.data(), (int)t1_none.size(), 0, EOS, INST_END) == 5);
    // Turn 2 reasoning_effort=none: prefers deeper Turn 2 [/INST] over Turn 1 EOS
    const std::vector<int> t2_none = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t2_none.data(), (int)t2_none.size(), 4, EOS, INST_END) == 9);
    // Turn 1 reasoning_effort=low: ends right on [/INST] -> 0 (end-of-prefill checkpoints it)
    const std::vector<int> t1_low = {1, INST, 100, 101, INST_END};
    ok &= (nc_prefix_split_pos(t1_low.data(), (int)t1_low.size(), 0, EOS, INST_END) == 0);
    // Turn 2 reasoning_effort=low: splits right after Turn 1 EOS
    const std::vector<int> t2_low = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END};
    ok &= (nc_prefix_split_pos(t2_low.data(), (int)t2_low.size(), 4, EOS, INST_END) == 6);
    // Boundary/empty cases
    ok &= (nc_prefix_split_pos(nullptr, 0, 0, EOS, INST_END) == 0);
    ok &= (nc_prefix_split_pos(t1_low.data(), 2, 0, EOS, INST_END) == 0);
    std::printf("[%s] Prefix split boundary (reasoning=none / low, turn 1-2): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_gdp_halo_plan_11047() {
    bool ok = true;
    // Short prompts (6-8 tokens, T <= 256) route to dedicated fixed small halo buffer (never reallocated).
    ok &= ncx::gdppp::gdp_halo_use_small(6);
    ok &= ncx::gdppp::gdp_halo_use_small(8);
    ok &= ncx::gdppp::gdp_halo_use_small(256);
    ok &= !ncx::gdppp::gdp_halo_use_small(257);
    ok &= !ncx::gdppp::gdp_halo_use_small(4096);
    ok &= (ncx::gdppp::gdp_halo_small_elems() == (size_t)3 * 16896u);
    // Multi-tile halo floor is 16 tiles (4096 tokens) and grows cleanly past 4096.
    ok &= (ncx::gdppp::gdp_halo_target_cap(8) == (size_t)16 * 3 * 16896u);
    ok &= (ncx::gdppp::gdp_halo_target_cap(4096) == (size_t)16 * 3 * 16896u);
    ok &= (ncx::gdppp::gdp_halo_target_cap(4097) == (size_t)17 * 3 * 16896u);
    std::printf("[%s] GDP halo capture-safe sizing & small-tile isolation (#11047): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_decode_serve_path() {
    bool ok = true;
    ok &= (nc_decode_serve_path("/tmp/a.png") == "/tmp/a.png");
    ok &= (nc_decode_serve_path("/tmp/my%20pic%251.png") == "/tmp/my pic%1.png");
    // Single-pass decode: `%2520` must become literal `%20`, never a space.
    ok &= (nc_decode_serve_path("a%2520b") == "a%20b");
    ok &= (nc_decode_serve_path("trail%") == "trail%");
    ok &= (nc_decode_serve_path("") == "");
    std::printf("[%s] Serve image path percent-decoding: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_gpu_batched_spec_filter_parity() {
    const int V = 262144;
    const int n_rows = 4;
    const int max_extra = 4096;
    const NcSamplingParams sp{1.0f, 1.0f, 0.005f, 0};
    const float min_off = sp.temp * std::log(sp.min_p);

    std::mt19937 rng_data(9001);
    std::uniform_real_distribution<float> bg(-12.0f, -6.0f);
    std::vector<float> h_logits((size_t)n_rows * V);
    for (int r = 0; r < n_rows; ++r) {
        float* row = h_logits.data() + (size_t)r * V;
        for (int i = 0; i < V; ++i) row[i] = bg(rng_data);
        // Row 0: ~20 hot tokens (normal inline path); Row 1: ~350 hot tokens (extra overflow path >256);
        // Row 2: sharp single peak (1 candidate); Row 3: tied top logits
        if (r == 0) {
            for (int k = 0; k < 24; ++k) row[(k * 9973 + 17) % V] = 4.0f - 0.25f * k;
        } else if (r == 1) {
            for (int k = 0; k < 350; ++k) row[(k * 733 + 5) % V] = 5.0f - 0.01f * k;
        } else if (r == 2) {
            row[123456] = 15.0f;
        } else {
            row[100] = 6.0f; row[200] = 6.0f; row[300] = 5.5f; row[400] = 2.0f;
        }
    }

    float *d_logits = nullptr, *d_blk_v = nullptr, *d_ext_v = nullptr;
    int32_t *d_blk_i = nullptr, *d_ext_i = nullptr;
    NcSpecRowFast* d_fast = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_blk_v, (size_t)n_rows * 32 * sizeof(float));
    cudaMalloc(&d_blk_i, (size_t)n_rows * 32 * sizeof(int32_t));
    cudaMalloc(&d_fast, (size_t)n_rows * sizeof(NcSpecRowFast));
    cudaMalloc(&d_ext_v, (size_t)n_rows * max_extra * sizeof(float));
    cudaMalloc(&d_ext_i, (size_t)n_rows * max_extra * sizeof(int32_t));
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    nc_filter_logits_batched_f32(d_logits, V, n_rows, min_off, d_blk_v, d_blk_i, d_fast, d_ext_v, d_ext_i, max_extra, nullptr);
    cudaDeviceSynchronize();

    std::vector<NcSpecRowFast> h_fast((size_t)n_rows);
    cudaMemcpy(h_fast.data(), d_fast, (size_t)n_rows * sizeof(NcSpecRowFast), cudaMemcpyDeviceToHost);

    bool ok = true;
    int mismatches = 0;
    for (int r = 0; r < n_rows; ++r) {
        NcSamplingDist d_cpu, d_gpu;
        nc_sampling_dist(h_logits.data() + (size_t)r * V, V, sp, d_cpu);

        const NcSpecRowFast& rf = h_fast[(size_t)r];
        std::vector<std::pair<float, int>> cands((size_t)rf.cnt);
        const int n_inl = std::min(rf.cnt, NcSpecRowFast::INLINE_MAX);
        for (int k = 0; k < n_inl; ++k) cands[(size_t)k] = {rf.val[k], rf.id[k]};
        if (rf.cnt > NcSpecRowFast::INLINE_MAX) {
            const int n_ext = rf.cnt - NcSpecRowFast::INLINE_MAX;
            std::vector<float> ev((size_t)n_ext);
            std::vector<int32_t> ei((size_t)n_ext);
            cudaMemcpy(ev.data(), d_ext_v + (size_t)r * max_extra, (size_t)n_ext * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(ei.data(), d_ext_i + (size_t)r * max_extra, (size_t)n_ext * sizeof(int32_t), cudaMemcpyDeviceToHost);
            for (int k = 0; k < n_ext; ++k) cands[(size_t)(NcSpecRowFast::INLINE_MAX + k)] = {ev[(size_t)k], ei[(size_t)k]};
        }
        nc_sampling_dist_from_cands(cands, rf.max_val, rf.argmax_id, sp, d_gpu);

        if (d_cpu.ids != d_gpu.ids || std::fabs(d_cpu.total - d_gpu.total) > 1e-12) {
            ok = false;
            mismatches++;
        }
        std::mt19937_64 r1(777 + r), r2(777 + r);
        for (int s = 0; s < 64; ++s) {
            if (nc_sample_dist(d_cpu, r1) != nc_sample_dist(d_gpu, r2)) {
                ok = false;
                mismatches++;
                break;
            }
        }
    }
    cudaFree(d_logits); cudaFree(d_blk_v); cudaFree(d_blk_i);
    cudaFree(d_fast); cudaFree(d_ext_v); cudaFree(d_ext_i);
    std::printf("[%s] GPU Batched Spec Filter Parity (V=%d, rows=%d, inline+overflow): mismatches=%d\n",
                ok ? "PASS/CHECK" : "FAIL", V, n_rows, mismatches);
    return ok;
}

static bool test_peer_direct_nvlink_p2p() {
    int ndev = 0;
    cudaGetDeviceCount(&ndev);
    if (ndev < 2) {
        std::printf("[PASS/CHECK] Peer Direct NVLink/P2P VRAM signal: skipped (1 GPU)\n");
        return true;
    }
    int can01 = 0, can10 = 0;
    cudaDeviceCanAccessPeer(&can01, 0, 1);
    cudaDeviceCanAccessPeer(&can10, 1, 0);
    if (!can01 || !can10) {
        std::printf("[PASS/CHECK] Peer Direct NVLink/P2P VRAM signal: skipped (no P2P)\n");
        return true;
    }
    cudaSetDevice(0);
    cudaError_t e0 = cudaDeviceEnablePeerAccess(1, 0);
    cudaSetDevice(1);
    cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
    cudaGetLastError();
    if ((e0 != cudaSuccess && e0 != cudaErrorPeerAccessAlreadyEnabled) ||
        (e1 != cudaSuccess && e1 != cudaErrorPeerAccessAlreadyEnabled)) {
        std::printf("[PASS/CHECK] Peer Direct NVLink/P2P VRAM signal: skipped (enable failed)\n");
        return true;
    }

    const int N = 4096;
    std::vector<float> h_src((size_t)N), h_got((size_t)N, 0.0f);
    for (int i = 0; i < N; ++i) h_src[(size_t)i] = (float)(i % 97) * 0.125f - 5.0f;

    cudaSetDevice(0);
    float *d_dst0 = nullptr, *d_acc0 = nullptr;
    uint32_t *d_flag0 = nullptr, *d_to0 = nullptr;
    cudaStream_t s0 = nullptr;
    cudaStreamCreate(&s0);
    cudaMalloc(&d_dst0, (size_t)N * sizeof(float));
    cudaMalloc(&d_acc0, (size_t)N * sizeof(float));
    cudaMalloc(&d_flag0, sizeof(uint32_t));
    cudaMalloc(&d_to0, sizeof(uint32_t));
    cudaMemset(d_dst0, 0, (size_t)N * sizeof(float));
    cudaMemset(d_acc0, 0, (size_t)N * sizeof(float));
    cudaMemset(d_flag0, 0, sizeof(uint32_t));
    cudaMemset(d_to0, 0, sizeof(uint32_t));

    cudaSetDevice(1);
    float* d_src1 = nullptr;
    int* d_bf1 = nullptr;
    cudaStream_t s1 = nullptr;
    cudaStreamCreate(&s1);
    cudaMalloc(&d_src1, (size_t)N * sizeof(float));
    cudaMalloc(&d_bf1, sizeof(int));
    cudaMemcpy(d_src1, h_src.data(), (size_t)N * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_bf1, 0, sizeof(int));

    // GPU 0 waits on its own VRAM flag; GPU 1 copies & signals directly into GPU 0 VRAM over P2P/NVLink
    cudaSetDevice(0);
    nc_wait_flag_ge(d_flag0, 1u, s0, nullptr, 5000000000ULL, d_to0);
    nc_add_f32(d_acc0, d_dst0, N, s0);

    cudaSetDevice(1);
    nc_peer_copy_and_signal(d_src1, d_dst0, N, d_bf1, d_flag0, 1u, s1);

    cudaSetDevice(0);
    cudaStreamSynchronize(s0);
    cudaSetDevice(1);
    cudaStreamSynchronize(s1);

    cudaSetDevice(0);
    uint32_t timed_out = 99;
    cudaMemcpy(h_got.data(), d_acc0, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&timed_out, d_to0, sizeof(uint32_t), cudaMemcpyDeviceToHost);

    double max_abs = 0.0;
    for (int i = 0; i < N; ++i) max_abs = std::max(max_abs, (double)std::fabs(h_got[(size_t)i] - h_src[(size_t)i]));
    bool ok = (timed_out == 0 && max_abs == 0.0);

    cudaFree(d_dst0); cudaFree(d_acc0); cudaFree(d_flag0); cudaFree(d_to0); cudaStreamDestroy(s0);
    cudaSetDevice(1);
    cudaFree(d_src1); cudaFree(d_bf1); cudaStreamDestroy(s1);
    cudaSetDevice(0);
    std::printf("[%s] Peer Direct NVLink/P2P VRAM signal (GPU1->GPU0, N=%d): max_abs=%.6f timeout=%u\n",
                ok ? "PASS/CHECK" : "FAIL", N, max_abs, timed_out);
    return ok;
}

static bool test_bf16_to_q4_0_parity() {
    const int N = 256, K = 3072;
    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    std::vector<uint16_t> h_w((size_t)N * K), h_x((size_t)K);
    for (auto& v : h_w) v = f32_to_bf16(dist(rng));
    for (auto& v : h_x) v = f32_to_bf16(dist(rng));

    __nv_bfloat16 *d_w = nullptr, *d_x = nullptr;
    uint8_t *d_q4 = nullptr, *d_act = nullptr;
    float *d_ref = nullptr, *d_got = nullptr;
    cudaMalloc(&d_w, h_w.size() * 2);
    cudaMalloc(&d_x, h_x.size() * 2);
    cudaMalloc(&d_q4, (size_t)N * (K / 32) * 18u);
    cudaMalloc(&d_act, nc_act_img_col_bytes(K));
    cudaMalloc(&d_ref, (size_t)N * sizeof(float));
    cudaMalloc(&d_got, (size_t)N * sizeof(float));
    cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);

    cublasHandle_t cb = nullptr;
    cublasCreate(&cb);
    nc_bf16_linear_f32(cb, d_x, d_w, d_ref, 1, N, K, nullptr, nullptr);
    nc_quant_bf16_to_q4_0(d_w, d_q4, N, K, nullptr);
    NcLinearWeight wq4{};
    wq4.qtype = NcQuantType::Q4_0; wq4.raw = d_q4; wq4.N = N; wq4.K = K;
    nc_linear_f32(cb, d_x, wq4, d_got, 1, nullptr, nullptr, nullptr, d_act, 0);
    cudaDeviceSynchronize();

    std::vector<float> hr((size_t)N), hg((size_t)N);
    cudaMemcpy(hr.data(), d_ref, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(hg.data(), d_got, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < N; ++i) { dot += (double)hr[i] * hg[i]; na += (double)hr[i] * hr[i]; nb += (double)hg[i] * hg[i]; }
    double cos = dot / (std::sqrt(na * nb) + 1e-12);
    bool ok = (cos >= 0.99);

    cublasDestroy(cb);
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_q4); cudaFree(d_act); cudaFree(d_ref); cudaFree(d_got);
    std::printf("[%s] GPU BF16->Q4_0 Draft Head Quant Parity (N=%d, K=%d): cos=%.6f\n",
                ok ? "PASS/CHECK" : "FAIL", N, K, cos);
    return ok;
}

static bool test_bf16_to_q8_0_and_f16_dense_parity() {
    const int N = 512, K = 3072;
    const int M_max = 32;
    std::mt19937 rng(27182);
    std::uniform_real_distribution<float> dist(-0.35f, 0.35f);
    std::vector<uint16_t> h_w((size_t)N * K), h_x((size_t)M_max * K);
    for (auto& v : h_w) v = f32_to_bf16(dist(rng));
    for (auto& v : h_x) v = f32_to_bf16(dist(rng));

    // 1. Overflow guard check: single element > 65504 must return false and leave buffer bit-identical
    std::vector<uint16_t> h_ovf = h_w;
    h_ovf[12345] = f32_to_bf16(70000.0f);
    __nv_bfloat16* d_ovf = nullptr;
    cudaMalloc(&d_ovf, h_ovf.size() * 2);
    cudaMemcpy(d_ovf, h_ovf.data(), h_ovf.size() * 2, cudaMemcpyHostToDevice);
    bool ovf_converted = nc_bf16_to_f16_inplace_checked(d_ovf, (int64_t)h_ovf.size(), nullptr);
    std::vector<uint16_t> h_ovf_after(h_ovf.size());
    cudaMemcpy(h_ovf_after.data(), d_ovf, h_ovf.size() * 2, cudaMemcpyDeviceToHost);
    cudaFree(d_ovf);
    bool ok = (!ovf_converted && h_ovf_after == h_ovf);

    // 2. Valid range: Q8_0 and in-place F16 parity across M=1, M=4 (GEMV) and M=32 (prefill GEMM)
    __nv_bfloat16 *d_w = nullptr, *d_wf16 = nullptr, *d_x = nullptr, *d_scratch = nullptr;
    __nv_bfloat16 *d_ref_bf = nullptr, *d_got_bf = nullptr;
    float *d_ref_f32 = nullptr, *d_got_f32 = nullptr;
    uint8_t *d_q8 = nullptr, *d_act = nullptr;
    const size_t scratch_elems = (size_t)N * K + (size_t)M_max * (size_t)(N + K) * 2u;
    cudaMalloc(&d_w, h_w.size() * 2);
    cudaMalloc(&d_wf16, h_w.size() * 2);
    cudaMalloc(&d_x, h_x.size() * 2);
    cudaMalloc(&d_scratch, scratch_elems * 2);
    cudaMalloc(&d_ref_bf, (size_t)M_max * N * 2);
    cudaMalloc(&d_got_bf, (size_t)M_max * N * 2);
    cudaMalloc(&d_ref_f32, (size_t)M_max * N * sizeof(float));
    cudaMalloc(&d_got_f32, (size_t)M_max * N * sizeof(float));
    cudaMalloc(&d_q8, (size_t)N * (K / 32) * 34u);
    cudaMalloc(&d_act, (size_t)6 * nc_act_img_col_bytes(K));
    cudaMemcpy(d_w, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wf16, h_w.data(), h_w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);

    bool f16_ok = nc_bf16_to_f16_inplace_checked(d_wf16, (int64_t)h_w.size(), nullptr);
    ok &= f16_ok;
    nc_quant_bf16_to_q8_0(d_w, d_q8, N, K, nullptr);

    NcLinearWeight wf16{}, wq8{};
    wf16.qtype = NcQuantType::F16;  wf16.raw = reinterpret_cast<uint8_t*>(d_wf16); wf16.N = N; wf16.K = K;
    wq8.qtype  = NcQuantType::Q8_0; wq8.raw  = d_q8;                                wq8.N  = N; wq8.K  = K;

    cublasHandle_t cb = nullptr;
    cublasCreate(&cb);
    double min_cos_f16 = 1.0, min_cos_q8 = 1.0;
    const int test_ms[3] = {1, 4, 32};
    for (int M : test_ms) {
        nc_bf16_linear(cb, d_x, d_w, d_ref_bf, M, N, K, nullptr, d_scratch);
        nc_bf16_linear_f32(cb, d_x, d_w, d_ref_f32, M, N, K, nullptr, d_scratch);

        auto check_weight = [&](const NcLinearWeight& wt, double& min_cos) {
            nc_linear(cb, d_x, wt, d_got_bf, M, d_scratch, nullptr, nullptr, d_act, scratch_elems);
            nc_linear_f32(cb, d_x, wt, d_got_f32, M, d_scratch, nullptr, nullptr, d_act, scratch_elems);
            cudaDeviceSynchronize();
            std::vector<uint16_t> hrb((size_t)M * N), hgb((size_t)M * N);
            std::vector<float> hrf((size_t)M * N), hgf((size_t)M * N);
            cudaMemcpy(hrb.data(), d_ref_bf, hrb.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgb.data(), d_got_bf, hgb.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(hrf.data(), d_ref_f32, hrf.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hgf.data(), d_got_f32, hgf.size() * 4, cudaMemcpyDeviceToHost);
            double d1 = 0, a1 = 0, b1 = 0, d2 = 0, a2 = 0, b2 = 0;
            for (size_t i = 0; i < hrb.size(); ++i) {
                double rb = bf16_to_f32(hrb[i]), gb = bf16_to_f32(hgb[i]);
                d1 += rb * gb; a1 += rb * rb; b1 += gb * gb;
                double rf = hrf[i], gf = hgf[i];
                d2 += rf * gf; a2 += rf * rf; b2 += gf * gf;
            }
            min_cos = std::min(min_cos, d1 / (std::sqrt(a1 * b1) + 1e-12));
            min_cos = std::min(min_cos, d2 / (std::sqrt(a2 * b2) + 1e-12));
        };
        check_weight(wf16, min_cos_f16);
        check_weight(wq8, min_cos_q8);
    }
    ok &= (min_cos_f16 >= 0.9999 && min_cos_q8 >= 0.9995);

    cublasDestroy(cb);
    cudaFree(d_w); cudaFree(d_wf16); cudaFree(d_x); cudaFree(d_scratch);
    cudaFree(d_ref_bf); cudaFree(d_got_bf); cudaFree(d_ref_f32); cudaFree(d_got_f32);
    cudaFree(d_q8); cudaFree(d_act);
    std::printf("[%s] GPU BF16->F16/Q8_0 Dense Parity (M=1,4,32 N=%d K=%d): ovf_guard=%d f16_cos=%.6f q8_cos=%.6f\n",
                ok ? "PASS/CHECK" : "FAIL", N, K, (int)(!ovf_converted), min_cos_f16, min_cos_q8);
    return ok;
}

static bool test_wave3_cpu_blocked_and_wmma32_parity() {
    const int T = 45, L = 768, I = 1024;
    const float clamp_scale = 16.0f;
    std::mt19937 rng(424242);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

    // 1. CPU unsplit large group (cnt=25 > 8) + zero-tls_out Phase 1 + 4x3 AVX2 blocked GEMM vs single-task exact ref
    std::vector<float> lat((size_t)T * L);
    for (auto& v : lat) v = dist(rng);

    const size_t w1p_b = (size_t)I * (L / 2), w1s_b = (size_t)I * (L / 32);
    const size_t w2p_b = (size_t)L * (I / 2), w2s_b = (size_t)L * (I / 32);
    std::vector<uint8_t> w1p(w1p_b), w1s(w1s_b), w2p(w2p_b), w2s(w2s_b);
    std::uniform_int_distribution<int> bdist(0, 255), sdist(120, 129);
    for (auto& b : w1p) b = (uint8_t)bdist(rng);
    for (auto& b : w1s) b = (uint8_t)sdist(rng);
    for (auto& b : w2p) b = (uint8_t)bdist(rng);
    for (auto& b : w2s) b = (uint8_t)sdist(rng);

    std::vector<int> tok_idx;
    std::vector<float> wts;
    for (int t = 0; t < 25; ++t) { tok_idx.push_back((t * 7 + 3) % T); wts.push_back(0.05f * (float)(t + 1)); }

    CpuExpertGroup grp{};
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = (int)tok_idx.size();
    grp.tok_ptr = tok_idx.data();
    grp.wt_ptr  = wts.data();

    std::vector<CpuExpertTask> tasks;
    for (size_t i = 0; i < tok_idx.size(); ++i) {
        CpuExpertTask tk{};
        tk.w1_packed = w1p.data(); tk.w1_scale = w1s.data();
        tk.w2_packed = w2p.data(); tk.w2_scale = w2s.data();
        tk.latent_in = lat.data() + (size_t)tok_idx[i] * L;
        tk.weight = wts[i];
        tk.token_idx = tok_idx[i];
        tasks.push_back(tk);
    }

    CpuMxfp4Pool pool_mt(6, 8);
    CpuMxfp4Pool pool_ref(1, 1);
    std::vector<float> out_grp((size_t)T * L, 0.0f), out_ref((size_t)T * L, 0.0f);
    pool_mt.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, clamp_scale);
    pool_ref.run_tasks(tasks.data(), (int)tasks.size(), out_ref.data(), T, L, I, clamp_scale);

    double dot = 0, na = 0, nb = 0, max_abs = 0;
    for (size_t i = 0; i < out_grp.size(); ++i) {
        dot += (double)out_grp[i] * out_ref[i];
        na  += (double)out_grp[i] * out_grp[i];
        nb  += (double)out_ref[i] * out_ref[i];
        max_abs = std::max(max_abs, (double)std::fabs(out_grp[i] - out_ref[i]));
    }
    const double cpu_cos = dot / (std::sqrt(na * nb) + 1e-12);
    const double cpu_rel = max_abs / (std::sqrt(nb / (double)out_grp.size()) + 1e-12);

    // 2. GPU 32-token WMMA TC grouped kernel (cnt=45 -> 32 + 13 tail) vs GPU non-TC exact ref (chunks of <=8)
    std::vector<uint16_t> h_lat_bf((size_t)T * L);
    for (size_t i = 0; i < lat.size(); ++i) h_lat_bf[i] = f32_to_bf16(lat[i]);
    std::vector<int32_t> g_toks(T);
    std::vector<float> g_wts(T);
    for (int t = 0; t < T; ++t) { g_toks[t] = t; g_wts[t] = 0.02f * (float)(t + 1); }

    __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr, *d_w2p = nullptr, *d_w2s = nullptr;
    int32_t* d_toks = nullptr;
    float *d_wts = nullptr, *d_acc_ref = nullptr, *d_acc_tc = nullptr;
    GpuExpertGroup *d_grp_tc = nullptr, *d_grp_ref = nullptr;
    cudaMalloc(&d_lat, h_lat_bf.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_w1p, w1p_b); cudaMalloc(&d_w1s, w1s_b);
    cudaMalloc(&d_w2p, w2p_b); cudaMalloc(&d_w2s, w2s_b);
    cudaMalloc(&d_toks, (size_t)T * sizeof(int32_t));
    cudaMalloc(&d_wts, (size_t)T * sizeof(float));
    cudaMalloc(&d_acc_ref, (size_t)T * L * sizeof(float));
    cudaMalloc(&d_acc_tc, (size_t)T * L * sizeof(float));
    std::vector<GpuExpertGroup> h_grps_ref;
    for (int t0 = 0; t0 < T; t0 += 8) {
        h_grps_ref.push_back(GpuExpertGroup{d_w1p, d_w1s, d_w2p, d_w2s, t0, std::min(8, T - t0)});
    }
    cudaMalloc(&d_grp_tc, sizeof(GpuExpertGroup));
    cudaMalloc(&d_grp_ref, h_grps_ref.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_lat, h_lat_bf.data(), h_lat_bf.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, w1p.data(), w1p_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, w1s.data(), w1s_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, w2p.data(), w2p_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, w2s.data(), w2s_b, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, g_toks.data(), (size_t)T * sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, g_wts.data(), (size_t)T * sizeof(float), cudaMemcpyHostToDevice);
    GpuExpertGroup h_grp_tc{d_w1p, d_w1s, d_w2p, d_w2s, 0, T};
    cudaMemcpy(d_grp_tc, &h_grp_tc, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp_ref, h_grps_ref.data(), h_grps_ref.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemset(d_acc_ref, 0, (size_t)T * L * sizeof(float));
    cudaMemset(d_acc_tc, 0, (size_t)T * L * sizeof(float));

    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_ref, (int)h_grps_ref.size(), d_toks, d_wts, d_inter, d_acc_ref, L, I, clamp_scale, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_tc,  1,                     d_toks, d_wts, d_inter, d_acc_tc,  L, I, clamp_scale, nullptr, true);
    cudaDeviceSynchronize();

    std::vector<float> gr((size_t)T * L), gt((size_t)T * L);
    cudaMemcpy(gr.data(), d_acc_ref, gr.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gt.data(), d_acc_tc,  gt.size() * 4, cudaMemcpyDeviceToHost);
    double gdot = 0, gna = 0, gnb = 0;
    for (size_t i = 0; i < gr.size(); ++i) {
        gdot += (double)gr[i] * gt[i]; gna += (double)gr[i] * gr[i]; gnb += (double)gt[i] * gt[i];
    }
    const double gpu_cos = gdot / (std::sqrt(gna * gnb) + 1e-12);

    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_acc_ref); cudaFree(d_acc_tc); cudaFree(d_grp_tc); cudaFree(d_grp_ref);

    bool ok = (cpu_cos >= 0.999999 && cpu_rel < 1e-3 && gpu_cos >= 0.99999);
    std::printf("[%s] Wave3 CPU Blocked AVX2 (cnt=25, zero-tls_out) + GPU WMMA-32 (cnt=45): cpu_cos=%.7f rel=%.2e gpu_cos=%.7f\n",
                ok ? "PASS/CHECK" : "FAIL", cpu_cos, cpu_rel, gpu_cos);
    return ok;
}

static bool test_dsa_topk_fast_and_tc64_parity() {
    bool ok = true;
    const int K = 2048;

    // 1) Continuous + heavy-tie + non-multiple-of-4 stride parity (k_dsa_topk_fast vs k_dsa_radix_topk)
    {
        const int T = 16;
        const int pos_start = 8179; // max_kv = 8195 (non-multiple-of-4!)
        const int stride = pos_start + T;
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        std::vector<float> hsc((size_t)T * stride, -1e9f);
        for (int t = 0; t < T; ++t) {
            const int kv = pos_start + t + 1;
            for (int j = 0; j < kv; ++j) {
                if (t == 0) {
                    // Heavy tie case: only 5 distinct values so threshold bin has thousands of ties
                    hsc[(size_t)t * stride + j] = (float)((j % 5) - 2);
                } else if (t == 1) {
                    // All identical values (tests s_bmin == s_bmax short-circuit!)
                    hsc[(size_t)t * stride + j] = 1.25f;
                } else if (t == 2) {
                    // Sparse high values + many zeros (tests b1_cnt <= 1024 SMEM candidate cache!)
                    hsc[(size_t)t * stride + j] = (j % 17 == 0) ? (10.0f + dist(rng)) : 0.0f;
                } else {
                    hsc[(size_t)t * stride + j] = dist(rng);
                }
            }
        }
        float* d_sc = nullptr;
        int32_t *d_ref = nullptr, *d_fast = nullptr;
        cudaMalloc(&d_sc, hsc.size() * sizeof(float));
        cudaMalloc(&d_ref, (size_t)T * K * sizeof(int32_t));
        cudaMalloc(&d_fast, (size_t)T * K * sizeof(int32_t));
        cudaMemcpy(d_sc, hsc.data(), hsc.size() * sizeof(float), cudaMemcpyHostToDevice);

        nc_dsa_topk_select(d_sc, stride, d_ref, pos_start, T, K, nullptr, false);
        nc_dsa_topk_select(d_sc, stride, d_fast, pos_start, T, K, nullptr, true);
        cudaDeviceSynchronize();

        std::vector<int32_t> href((size_t)T * K), hfast((size_t)T * K);
        cudaMemcpy(href.data(), d_ref, href.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hfast.data(), d_fast, hfast.size() * 4, cudaMemcpyDeviceToHost);

        for (int t = 0; t < T; ++t) {
            const int kv = pos_start + t + 1;
            std::vector<float> ref_vals(K), fast_vals(K);
            for (int i = 0; i < K; ++i) {
                int ridx = href[(size_t)t * K + i];
                int fidx = hfast[(size_t)t * K + i];
                if (fidx < 0 || fidx >= kv) ok = false;
                if (i > 0 && hfast[(size_t)t * K + i] <= hfast[(size_t)t * K + i - 1]) ok = false; // strictly ascending!
                ref_vals[i] = hsc[(size_t)t * stride + ridx];
                fast_vals[i] = hsc[(size_t)t * stride + fidx];
            }
            std::sort(ref_vals.begin(), ref_vals.end());
            std::sort(fast_vals.begin(), fast_vals.end());
            for (int i = 0; i < K; ++i) {
                if (ref_vals[i] != fast_vals[i]) { ok = false; break; }
            }
            if (t == 1) {
                // All tied: lowest-index tie-breaking must select 0..K-1
                for (int i = 0; i < K; ++i) if (hfast[(size_t)t * K + i] != i) { ok = false; break; }
            }
        }
        cudaFree(d_sc); cudaFree(d_ref); cudaFree(d_fast);
    }

    // 2) Long-context 240K speed benchmark (T=64, kv=245760) + non-mult64 TC64 parity (T=97)
    float ref_ms = 0.0f, fast_ms = 0.0f;
    {
        const int T = 64;
        const int kv = 245760;
        const int pos_start = kv - T;
        std::mt19937 rng(9911);
        std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
        std::vector<float> hsc((size_t)T * kv);
        for (size_t i = 0; i < hsc.size(); ++i) hsc[i] = dist(rng);
        float* d_sc = nullptr;
        int32_t *d_ref = nullptr, *d_fast = nullptr;
        cudaMalloc(&d_sc, hsc.size() * sizeof(float));
        cudaMalloc(&d_ref, (size_t)T * K * sizeof(int32_t));
        cudaMalloc(&d_fast, (size_t)T * K * sizeof(int32_t));
        cudaMemcpy(d_sc, hsc.data(), hsc.size() * sizeof(float), cudaMemcpyHostToDevice);
        nc_dsa_topk_select(d_sc, kv, d_ref, pos_start, T, K, nullptr, false);
        nc_dsa_topk_select(d_sc, kv, d_fast, pos_start, T, K, nullptr, true);
        cudaDeviceSynchronize();

        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0);
        for (int it = 0; it < 3; ++it) nc_dsa_topk_select(d_sc, kv, d_ref, pos_start, T, K, nullptr, false);
        cudaEventRecord(e1);
        for (int it = 0; it < 3; ++it) nc_dsa_topk_select(d_sc, kv, d_fast, pos_start, T, K, nullptr, true);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        cudaEventElapsedTime(&ref_ms, e0, e1);
        cudaEventElapsedTime(&fast_ms, e1, e2);
        ref_ms /= 3.0f; fast_ms /= 3.0f;
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
        cudaFree(d_sc); cudaFree(d_ref); cudaFree(d_fast);
    }

    int tc64_mm = 0;
    {
        int cc_major = 0;
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
        if (cc_major >= 7) {
            const int T = 97, kv_len = 8195, stride = (kv_len + 3) & ~3, H = 4, D = 128;
            const int pos_start = kv_len - T;
            std::mt19937 rng(31337);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
            for (auto& v : hq) v = f32_to_bf16(dist(rng));
            for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
            for (auto& v : hk) v = f32_to_bf16(dist(rng));
            __nv_bfloat16 *dq, *dw, *dk;
            float* d_sc;
            int32_t *d_top_ref, *d_top_tc;
            cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
            cudaMalloc(&d_sc, (size_t)T * stride * sizeof(float));
            cudaMalloc(&d_top_ref, (size_t)T * K * sizeof(int32_t));
            cudaMalloc(&d_top_tc, (size_t)T * K * sizeof(int32_t));
            cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
            nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false, false, stride);
            nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true,  false, stride);
            cudaDeviceSynchronize();
            std::vector<int32_t> href((size_t)T * K), htc((size_t)T * K);
            cudaMemcpy(href.data(), d_top_ref, href.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(htc.data(),  d_top_tc,  htc.size() * 4,  cudaMemcpyDeviceToHost);
            for (int t = 0; t < T; ++t) {
                std::set<int32_t> sref(href.begin() + (size_t)t * K, href.begin() + (size_t)(t + 1) * K);
                for (int i = 0; i < K; ++i) if (!sref.count(htc[(size_t)t * K + i])) tc64_mm++;
            }
            if (tc64_mm > T * 4) ok = false;
            cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_sc); cudaFree(d_top_ref); cudaFree(d_top_tc);
        }
    }

    std::printf("[%s] DSA TopK-Fast (240K T=64: ref=%.2fms fast=%.2fms %.2fx) + TC64 non-mult64 (T=97 mm=%d)\n",
                ok ? "PASS/CHECK" : "FAIL", ref_ms, fast_ms, ref_ms / (fast_ms + 1e-6f), tc64_mm);
    return ok;
}

// STRATA_NC_DSA_TILE64: one 64-token indexer group must pick the same positions in the same order as two 32-token groups.
static bool test_dsa_tile64_vs_tile32() {
    const int T = 64, kv_len = 270336, H = 4, D = 128, K = 2048, reps = 5;
    const int pos_start = kv_len - T;
    const bool use_tc = nc_device_sm_version(0) >= 70;
    std::mt19937 rng(6432);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
    for (auto& v : hk) v = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float* d_sc = nullptr;
    int32_t* d_top[2] = {nullptr, nullptr};
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&d_sc, (size_t)T * kv_len * sizeof(float));
    for (auto& p : d_top) cudaMalloc(&p, (size_t)T * K * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    // Same group loop and row stride as run_dsa_mixer
    auto run = [&](int tile, int32_t* out) {
        for (int t0 = 0; t0 < T; t0 += tile) {
            nc_dsa_indexer_topk(dq + (size_t)t0 * H * D, dw + (size_t)t0 * H, dk, d_sc, out + (size_t)t0 * K,
                                pos_start + t0, tile, H, D, K, nullptr, nullptr, use_tc, false,
                                (pos_start + t0 + tile + 3) & ~3);
        }
    };
    float ms[2] = {0.0f, 0.0f};
    for (int m = 0; m < 2; ++m) {
        const int tile = m ? 64 : 32;
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        run(tile, d_top[m]);
        cudaEventRecord(e0);
        for (int i = 0; i < reps; ++i) run(tile, d_top[m]);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        cudaEventElapsedTime(&ms[m], e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    std::vector<int32_t> h32((size_t)T * K, -2), h64((size_t)T * K, -3);
    cudaMemcpy(h32.data(), d_top[0], h32.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h64.data(), d_top[1], h64.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_sc); cudaFree(d_top[0]); cudaFree(d_top[1]);

    const bool ok = h32 == h64 && cudaGetLastError() == cudaSuccess;
    std::printf("[%s] DSA indexer group 64 vs 2x32 (%d positions): %s | 2x32=%.2fms 64=%.2fms (%.2fx)\n",
                ok ? "PASS/CHECK" : "FAIL", kv_len, ok ? "identical" : "DIFFERENT",
                ms[0] / reps, ms[1] / reps, ms[0] / (ms[1] + 1e-6f));
    return ok;
}

// STRATA_NC_EXPERT_PLAN: slots per layer by learned use, and a pool whose end is the least used expert of any layer.
static bool test_expert_plan() {
    const int E = 64;
    const size_t EB = 100;
    // Layer 0 lives on a few experts, layer 1 is flat, layer 2 is in between.
    std::vector<std::vector<uint64_t>> use(3, std::vector<uint64_t>((size_t)E));
    for (int e = 0; e < E; ++e) {
        use[0][(size_t)((e * 7) % E)] = (uint64_t)(100000.0 * std::pow(0.6, e)) + 1;
        use[1][(size_t)((e * 5) % E)] = 1000 - e;
        use[2][(size_t)((e * 3) % E)] = (uint64_t)(10000.0 * std::pow(0.93, e)) + 1;
    }
    const std::vector<const uint64_t*> up = {use[0].data(), use[1].data(), use[2].data()};
    const std::vector<size_t> eb = {EB, EB, EB};
    const size_t gpu_b = 3 * 16 * EB + 50, peer_b = 3 * 24 * EB + 50;   // uniform: 16 + 24 of 64 per layer
    auto covered = [&](int layer, int slots) {                          // part of the layer's lookups its hottest slots serve
        std::vector<uint64_t> v = use[(size_t)layer];
        std::sort(v.rbegin(), v.rend());
        double a = 0, t = 0;
        for (int i = 0; i < E; ++i) { t += (double)v[(size_t)i]; if (i < slots) a += (double)v[(size_t)i]; }
        return a / t;
    };
    const NcExpertPlan p = nc_plan_expert_slots(up, eb, E, gpu_b, peer_b);
    bool ok = p.gpu_slots.size() == 3 && p.peer_slots.size() == 3;
    size_t g = 0, q = 0;
    double planned = 0, uniform = 0;
    for (int i = 0; ok && i < 3; ++i) {
        const int n = p.gpu_slots[(size_t)i] + p.peer_slots[(size_t)i];
        ok &= p.gpu_slots[(size_t)i] >= 0 && p.peer_slots[(size_t)i] >= 0 && n >= 19 && n <= E;
        g += (size_t)p.gpu_slots[(size_t)i] * EB;
        q += (size_t)p.peer_slots[(size_t)i] * EB;
        planned += covered(i, n);
        uniform += covered(i, 40);
    }
    ok &= g <= gpu_b && q <= peer_b && g + q >= 118 * EB;               // both budgets kept, and used
    ok &= planned > uniform + 0.05 && p.gpu_slots[0] + p.peer_slots[0] < p.gpu_slots[1] + p.peer_slots[1];

    // Nothing learned yet: exactly the uniform split.
    const NcExpertPlan u = nc_plan_expert_slots({nullptr, nullptr, nullptr}, eb, E, gpu_b, peer_b);
    ok &= u.gpu_slots == std::vector<int>(3, 16) && u.peer_slots == std::vector<int>(3, 24);
    // Room for everything: every expert is placed once.
    const NcExpertPlan all = nc_plan_expert_slots(up, eb, E, 3 * E * EB, 3 * E * EB);
    for (int i = 0; ok && i < 3; ++i) ok &= all.gpu_slots[(size_t)i] + all.peer_slots[(size_t)i] == E;

    // The layout: every slot once, no overlap, ascending in each layer, and the pool's end is the least used.
    const int tail = 5;
    std::vector<std::vector<double>> su;
    for (int i = 0; i < 3; ++i) {
        su.push_back(nc_gpu_slot_use(use[(size_t)i].data(), E, p.gpu_slots[(size_t)i], p.peer_slots[(size_t)i],
                                     std::min(tail, p.gpu_slots[(size_t)i])));
    }
    const auto off = nc_layout_elastic_slots(su, eb);
    std::vector<int> seen(g / EB, 0);
    for (size_t i = 0; ok && i < 3; ++i) {
        for (size_t s = 0; s < off[i].size(); ++s) {
            ok &= off[i][s] % EB == 0 && off[i][s] < g && (s == 0 || off[i][s] > off[i][s - 1]);
            if (ok) seen[off[i][s] / EB]++;
        }
    }
    for (int n : seen) ok &= n == 1;
    // Lend a quarter of the pool: what is left serves more than when whole layers were lent from the end.
    const size_t keep_b = g * 3 / 4;
    double spread = 0, by_layer = 0;
    size_t at = 0;
    for (size_t i = 0; ok && i < 3; ++i) {
        for (size_t s = 0; s < off[i].size(); ++s, at += EB) {
            if (off[i][s] + EB <= keep_b) spread += su[i][s];
            if (at + EB <= keep_b) by_layer += su[i][s];
        }
    }
    ok &= spread > by_layer;

    // The tail holds the layer's coldest placed experts; without a tail the placement is the one from before.
    std::vector<int> order((size_t)E);
    for (int e = 0; e < E; ++e) order[(size_t)e] = e;
    auto place = [&](int gpu_tail) {
        std::vector<int> e2s((size_t)E, -1), s2e(16, -1), pe2s((size_t)E, -1), ps2e(24, -1);
        std::vector<uint64_t> last(16, 0);
        std::vector<bool> a((size_t)E, false), b((size_t)E, false);
        nc_assign_vram_peer_slots(order, 16, 24, true, e2s, s2e, last, pe2s, ps2e, a, b, gpu_tail);
        for (int e = 0; e < 40; ++e) ok &= a[(size_t)e] != b[(size_t)e];
        return s2e;
    };
    const std::vector<int> plain = place(0), tailed = place(4);
    for (int s = 0; s < 16; ++s) ok &= plain[(size_t)s] == 2 * s;
    for (int s = 0; s < 12; ++s) ok &= tailed[(size_t)s] == 2 * s;
    for (int s = 12; s < 16; ++s) ok &= tailed[(size_t)s] == 24 + s;    // ranks 36..39 of the 40 placed
    std::printf("test_expert_plan: slots %d+%d / %d+%d / %d+%d, served %.3f (uniform %.3f), after lending %.3f (by layer %.3f): %s\n",
                p.gpu_slots[0], p.peer_slots[0], p.gpu_slots[1], p.peer_slots[1], p.gpu_slots[2], p.peer_slots[2],
                planned / 3, uniform / 3, spread / 3, by_layer / 3, ok ? "PASS" : "FAIL");
    return ok;
}

static bool test_smart_checkpoint_eviction_and_collection() {
    bool ok = true;
    struct MockCp {
        int pos = 0;
        NcCheckpointKind kind = NcCheckpointKind::TurnEnd;
        uint64_t last_used = 0;
    };

    // 1) Simulate 8-step tool loop overflowing a 6-slot pool:
    //    SystemPrefix + pre-loop TurnEnd MUST survive while older GenEnd (post-[THINK]) checkpoints get evicted first!
    std::vector<MockCp> cps;
    uint64_t clk = 0;
    auto push_cp = [&](int pos, NcCheckpointKind kd) {
        if (cps.size() >= 6) {
            size_t v = nc_select_checkpoint_victim(cps);
            cps.erase(cps.begin() + (ptrdiff_t)v);
        }
        cps.push_back({pos, kd, ++clk});
    };
    push_cp(10000, NcCheckpointKind::SystemPrefix);
    push_cp(12000, NcCheckpointKind::TurnEnd);   // start of tool loop (before first [THINK])
    push_cp(12500, NcCheckpointKind::GenEnd);
    for (int step = 1; step <= 6; ++step) {
        int p = 12000 + step * 5000;
        push_cp(p, NcCheckpointKind::TurnEnd);
        push_cp(p + 600, NcCheckpointKind::GenEnd);
    }
    bool has_sys = false, has_first_turn = false, has_deepest = false;
    int gen_cnt = 0;
    for (const auto& c : cps) {
        if (c.pos == 10000 && c.kind == NcCheckpointKind::SystemPrefix) has_sys = true;
        if (c.pos == 12000 && c.kind == NcCheckpointKind::TurnEnd) has_first_turn = true;
        if (c.pos == 42600) has_deepest = true;
        if (c.kind == NcCheckpointKind::GenEnd) gen_cnt++;
    }
    ok &= has_sys && has_first_turn && has_deepest && (gen_cnt <= 2);

    // 2) Verify Periodic eviction drops tightest neighbor span first
    std::vector<MockCp> pcps = {
        {10000, NcCheckpointKind::SystemPrefix, 1},
        {16384, NcCheckpointKind::Periodic, 2},
        {18000, NcCheckpointKind::Periodic, 3}, // tightest span: [16384..24576] = 8192 vs [10000..18000] = 8000 -> wait 16384 has span 8000, 18000 has span 8192
        {24576, NcCheckpointKind::Periodic, 4},
        {40960, NcCheckpointKind::TurnEnd, 5},
    };
    // Make 18000 strictly tightest: neighbors 16384 and 20000 -> span 3616
    pcps[3].pos = 20000;
    size_t pv = nc_select_checkpoint_victim(pcps);
    ok &= (pcps[pv].pos == 18000);

    // 3) Verify nc_collect_checkpoint_points places SystemPrefix, TurnEnd, and 8192-stride Periodic checkpoints
    constexpr int EOS = 2, INST = 3, INST_END = 4, TOOLS_END = 6, SYS_END = 18, SET_END = 37;
    std::vector<int> ids(22000, 500);
    ids[0] = 1;
    ids[99] = SYS_END;
    ids[199] = TOOLS_END;
    ids[249] = SET_END;  // SystemPrefix must land at 250!
    ids[250] = INST;
    ids[20999] = INST_END; // TurnEnd at 21000
    auto pts = nc_collect_checkpoint_points(ids.data(), (int)ids.size(), 0, EOS, INST, INST_END, SET_END, TOOLS_END, SYS_END, 8192);
    bool got_sys = false, got_p8k = false, got_p16k = false, got_turn = false;
    for (const auto& pt : pts) {
        if (pt.pos == 250 && pt.kind == NcCheckpointKind::SystemPrefix) got_sys = true;
        if (pt.pos == 8192 && pt.kind == NcCheckpointKind::Periodic) got_p8k = true;
        if (pt.pos == 16384 && pt.kind == NcCheckpointKind::Periodic) got_p16k = true;
        if (pt.pos == 21000 && pt.kind == NcCheckpointKind::TurnEnd) got_turn = true;
    }
    ok &= got_sys && got_p8k && got_p16k && got_turn;

    std::printf("[%s] Smart checkpoint eviction (sys=%d first_turn=%d deepest=%d gen=%d) + point collection: %s\n",
                ok ? "PASS/CHECK" : "FAIL", (int)has_sys, (int)has_first_turn, (int)has_deepest, gen_cnt, ok ? "OK" : "FAIL");
    return ok;
}

static bool test_bf16_to_f16_nan_and_http_cors() {
    bool ok = true;
    // 1. BF16 -> FP16 conversion must preserve NaN (not clamp to -65504) while saturating finite overflow.
    std::vector<uint16_t> h_in(16, f32_to_bf16(1.5f));
    h_in[0] = 0x7FC0u;                // BF16 quiet NaN
    h_in[1] = f32_to_bf16(1e6f);      // finite +overflow -> +65504
    h_in[2] = f32_to_bf16(-1e6f);     // finite -overflow -> -65504
    h_in[3] = 0xFFC0u;                // negative BF16 quiet NaN
    __nv_bfloat16* d_in = nullptr;
    __half* d_out = nullptr;
    cudaMalloc(&d_in, h_in.size() * sizeof(uint16_t));
    cudaMalloc(&d_out, h_in.size() * sizeof(uint16_t));
    cudaMemcpy(d_in, h_in.data(), h_in.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
    // Test vec8 path (n=16, aligned)
    nc_bf16_to_f16(d_in, d_out, (int64_t)h_in.size(), nullptr);
    cudaDeviceSynchronize();
    std::vector<__half> h_out(h_in.size());
    cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(__half), cudaMemcpyDeviceToHost);
    const float o0 = __half2float(h_out[0]);
    const float o1 = __half2float(h_out[1]);
    const float o2 = __half2float(h_out[2]);
    const float o3 = __half2float(h_out[3]);
    ok &= std::isnan(o0) && std::isnan(o3) && (o1 == 65504.0f) && (o2 == -65504.0f);
    // Test scalar path (n=5, non-multiple of 8)
    cudaMemset(d_out, 0, h_in.size() * sizeof(uint16_t));
    nc_bf16_to_f16(d_in, d_out, 5, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(h_out.data(), d_out, 5 * sizeof(__half), cudaMemcpyDeviceToHost);
    ok &= std::isnan(__half2float(h_out[0])) && std::isnan(__half2float(h_out[3]))
       && (__half2float(h_out[1]) == 65504.0f) && (__half2float(h_out[2]) == -65504.0f);
    cudaFree(d_in);
    cudaFree(d_out);

    // 2. HTTP CORS & Host header checks on loopback.
    const std::string cors_evil = http_detail::build_cors_headers(true, "https://evil.example");
    const std::string cors_local = http_detail::build_cors_headers(true, "http://localhost:3000");
    ok &= (cors_evil.find("Access-Control-Allow-Origin") == std::string::npos);
    ok &= (cors_local.find("Access-Control-Allow-Origin: http://localhost:3000") != std::string::npos);
    ok &= http_detail::is_loopback_host_header("127.0.0.1:8080");
    ok &= http_detail::is_loopback_host_header("localhost:5801");
    ok &= http_detail::is_loopback_host_header("[::1]:8080");
    ok &= !http_detail::is_loopback_host_header("evil.example:8080");
    NcHttpServerConfig def_cfg;
    ok &= !def_cfg.has_default_seed;
    const uint64_t rs1 = nc_random_seed();
    const uint64_t rs2 = nc_random_seed();
    ok &= (rs1 != 0 && rs2 != 0);

    // 3. MTP stop_token / max_emit clamping (prevents post-EOS GPU state overshoot).
    {
        std::vector<int> v1 = {10, 2, 30, 40}; // EOS=2 at index 1 of accepted=3
        const int a1 = nc_clamp_mtp_accepted(v1, 3, 2, 100);
        ok &= (a1 == 1 && v1.size() == 2 && v1[0] == 10 && v1[1] == 2);

        std::vector<int> v2 = {2, 30, 40}; // EOS=2 at index 0 of accepted=2
        const int a2 = nc_clamp_mtp_accepted(v2, 2, 2, 100);
        ok &= (a2 == 0 && v2.size() == 1 && v2[0] == 2);

        std::vector<int> v3 = {10, 20, 2}; // EOS=2 at bonus token (index 2 == accepted): no clamp needed
        const int a3 = nc_clamp_mtp_accepted(v3, 2, 2, 100);
        ok &= (a3 == 2 && v3.size() == 3);

        std::vector<int> v4 = {10, 20, 30, 40}; // max_emit=2 stops at index 1
        const int a4 = nc_clamp_mtp_accepted(v4, 3, 2, 2);
        ok &= (a4 == 1 && v4.size() == 2 && v4[0] == 10 && v4[1] == 20);

        std::vector<int> v5 = {10, 20, 30}; // max_emit=1 stops at index 0
        const int a5 = nc_clamp_mtp_accepted(v5, 2, 2, 1);
        ok &= (a5 == 0 && v5.size() == 1 && v5[0] == 10);
    }

    std::printf("[%s] BF16->FP16 NaN preservation + HTTP loopback CORS/Host guards + MTP EOS clamp: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_serve_hold_bounds() {
    bool ok = true;
    int hn = -1, hid = -1;
    ok &= nc_parse_serve_hold("49152:35", hn, hid) && hn == 49152 && hid == 35;
    ok &= nc_parse_serve_hold("1:0", hn, hid) && hn == 1 && hid == 0;
    hn = 7; hid = 9;
    ok &= !nc_parse_serve_hold("0:35", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("-5:35", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10:-1", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold(":35", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10:", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10:abc", hn, hid) && hn == 7 && hid == 9;

    // Draft cap near hold / max_new: guarantees gen_cnt + k + 1 <= cap and cur_pos == prompt + cap - 1.
    ok &= (nc_serve_max_drafts(10, 10) == 0);
    ok &= (nc_serve_max_drafts(9, 10) == 0);   // 1 token left -> plain 1-token step, no draft
    ok &= (nc_serve_max_drafts(8, 10) == 1);   // 2 tokens left -> at most 1 draft (+ 1 bonus = 2)
    ok &= (nc_serve_max_drafts(7, 10) == 2);
    ok &= (nc_serve_max_drafts(4, 10) == 5);
    ok &= (nc_serve_max_drafts(0, 100) == 5);

    // Simulate hold lifecycle with SlotHold: stops at hold_n unless hold_id (35 = [/THINK]) is emitted first.
    auto h = strata::core::slot_hold_from(5, 35, true);
    ok &= (strata::core::slot_cap(64, h) == 5);
    ok &= !strata::core::slot_hold_reached(h, 4, 64);
    ok &= strata::core::slot_hold_reached(h, 5, 64);
    strata::core::slot_hold_emitted(h, 35);
    ok &= !h.on && (strata::core::slot_cap(64, h) == 64);
    ok &= !strata::core::slot_hold_reached(h, 5, 64);

    std::printf("[%s] Serve GEN hold=N:ID parse and draft cap: %s\n", ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "BAD");
    return ok;
}

static bool test_random_default_seed() {
    std::vector<uint64_t> seeds(64);
    for (uint64_t& s : seeds) s = nc_random_seed();
    std::sort(seeds.begin(), seeds.end());
    const size_t uniq = (size_t)(std::unique(seeds.begin(), seeds.end()) - seeds.begin());
    bool ok = (uniq == seeds.size());
    std::printf("[%s] Random default seed per serve/HTTP request (64 consecutive draws): unique=%zu/%zu\n",
                ok ? "PASS/CHECK" : "FAIL", uniq, seeds.size());
    return ok;
}

static bool test_ncx_tmax_clamp_11238() {
    bool ok = true;
    // Engine::load() clamped Tmax 512 -> 256 at 128K on tight VRAM; callers holding stale 512 must clamp to 256.
    ok &= (ncx::clamp_prefill_tmax(512, 256) == 256);
    ok &= (ncx::clamp_prefill_tmax(1024, 256) == 256);
    ok &= (ncx::clamp_prefill_tmax(128, 256) == 128);
    ok &= (ncx::clamp_prefill_tmax(0, 256) == 256);
    ok &= (ncx::clamp_prefill_tmax(-1, 256) == 256);

    // Cold prompts (reused = 0) across all #11238 failure lengths when pp_on = false and Tmax was clamped 512 -> 256.
    const int lens[] = {19, 62, 256, 282, 371, 512, 720, 4096, 4099, 35022};
    for (int n : lens) {
        int o = 0;
        const int pre_tail = (n >= 20) ? (n - 2) : -1;
        while (o < n) {
            // Even if caller mistakenly passed stale ppc=512, hard_cap=engine_tmax=256 clamps every chunk.
            const int T = ncx::next_serve_prefill_chunk(o, n, pre_tail, 512, 256, false, 0, 256);
            ok &= (T >= 1 && T <= 256 && o + T <= n);
            o += T;
        }
        ok &= (o == n);
    }

    // Borrowed pool active (pp_on = true, pp_cap = 1024): allows chunks up to 1024 and avoids T <= 8 mid-prefill.
    {
        int o = 0;
        const int n = 4100;
        while (o < n) {
            const int T = ncx::next_serve_prefill_chunk(o, n, -1, 1024, 256, true, 1024, 256);
            ok &= (T >= 1 && T <= 1024 && o + T <= n);
            o += T;
        }
        ok &= (o == n);
    }

    std::printf("[%s] ncx clamped Tmax prefill chunking (#11238): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_mmproj_token_probe_and_spill_v4() {
    bool ok = true;
    // Verify Pixtral/NemoChonk deterministic image token count formula (patch=14, merge=2, image_size=1540):
    // 100x100 -> unit=28 -> dst=112x112 -> mh=4, mw=4 -> M=16, with img_break=16+3=19
    ok &= (NcMmprojEncoder::compute_image_tokens_for_cfg(100, 100, 14, 2, 1540, false) == 16);
    ok &= (NcMmprojEncoder::compute_image_tokens_for_cfg(100, 100, 14, 2, 1540, true) == 19);
    // 1920x1080 -> ratio=1920/1540=1.24675 -> dst_w=1540 (mw=55), dst_h=868 (mh=31) -> M=1705, with img_break=1735
    ok &= (NcMmprojEncoder::compute_image_tokens_for_cfg(1920, 1080, 14, 2, 1540, false) == 55 * 31);
    ok &= (NcMmprojEncoder::compute_image_tokens_for_cfg(1920, 1080, 14, 2, 1540, true) == 55 * 31 + 30);
    // Edge: zero/negative dims must return 0
    ok &= (NcMmprojEncoder::compute_image_tokens_for_cfg(0, 100, 14, 2, 1540, true) == 0);
    ok &= (NcMmprojEncoder::compute_image_tokens_for_cfg(100, -5, 14, 2, 1540, true) == 0);

    std::string serr;
    const bool v4_ok = nc_test_spill_v4_codec(serr);
    ok &= v4_ok;
    std::printf("[%s] mmproj token probe formula + NCSPIL04 async/split-checksum codec: %s%s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL",
                v4_ok ? "" : (" (" + serr + ")").c_str());
    return ok;
}

static bool test_iq1s_codec_parity() {
    bool ok = true;
    ok &= ncx::is_gguf_iq_code(ncx::DC_IQ1_S);
    ok &= (ncx::iq_sb_bytes(ncx::DC_IQ1_S) == 50);
    ok &= (ncx::iq_sb_bytes(ncx::DC_R4_IQ1_32) == 144);
#if !defined(__CUDACC__) && !defined(STRATA_USE_HIP)
    std::mt19937 rng(0x191919u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    double max_err = 0.0;
    for (int trial = 0; trial < 32; ++trial) {
        uint8_t sb[50];
        for (int i = 0; i < 50; ++i) sb[i] = static_cast<uint8_t>(rng() & 0xFFu);
        // Valid finite FP16 super-scale (0x3400 = 0.25f)
        sb[0] = 0x00; sb[1] = 0x34;
        // Exercise all 8 scale levels & both delta signs across the 8 sub-blocks
        for (int ib = 0; ib < 8; ++ib) {
            uint16_t hw = static_cast<uint16_t>((rng() & 0x0FFFu) | ((ib & 7) << 12) | ((ib & 1) ? 0x8000u : 0u));
            sb[34 + ib * 2 + 0] = static_cast<uint8_t>(hw & 0xFFu);
            sb[34 + ib * 2 + 1] = static_cast<uint8_t>(hw >> 8);
        }
        float x[256];
        for (int i = 0; i < 256; ++i) x[i] = dist(rng);

        // Independent bit-exact reference per GGUF IQ1_S (type 19) spec
        const double d = 0.25;
        double ref = 0.0;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t hw = static_cast<uint16_t>(sb[34 + ib * 2]) | (static_cast<uint16_t>(sb[35 + ib * 2]) << 8);
            const double dl = d * static_cast<double>(2 * ((hw >> 12) & 7u) + 1);
            const double delta = (hw & 0x8000u) ? -0.125 : 0.125;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) | (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
                const uint64_t gv = ncx::iqtab::iq1s_grid[idx];
                const auto* b = reinterpret_cast<const int8_t*>(&gv);
                for (int j = 0; j < 8; ++j)
                    ref += dl * (static_cast<double>(b[j]) + delta) * static_cast<double>(x[ib * 32 + l * 8 + j]);
            }
        }
        const float got = ncx::iq_dot_sb_host(ncx::DC_IQ1_S, sb, x);
        max_err = std::max(max_err, std::fabs(static_cast<double>(got) - ref));
    }
    ok &= (max_err < 1e-4);
    std::printf("[%s] IQ1_S (type 19) host dequant+dot parity: max_err=%.3g\n",
                ok ? "PASS/CHECK" : "FAIL", max_err);
#else
    std::printf("[%s] IQ1_S (type 19) codec metadata check: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
#endif
    return ok;
}

static bool test_stale_spill_tmp_cleanup() {
#ifdef __linux__
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("nc-stale-spill-" + std::to_string((long long)::getpid()));
    fs::create_directories(dir);
    const std::string state = (dir / "state.bin").string();
    const std::string dead = state + ".tmp.999999999", live = state + ".tmp." + std::to_string((long long)::getpid());
    const std::string other = state + ".tmp.x1";
    for (const auto& f : {state, dead, live, other}) std::ofstream(f) << "x";
    const int n = nc_remove_stale_spill_tmp(state);
    const bool ok = n == 1 && !fs::exists(dead) && fs::exists(state) && fs::exists(live) && fs::exists(other) &&
                    nc_remove_stale_spill_tmp((dir / "missing" / "state.bin").string()) == 0;
    fs::remove_all(dir);
    std::printf("[%s] half-written spill cleanup: removes only the files of ended processes\n", ok ? "PASS/CHECK" : "FAIL");
    return ok;
#else
    return true;
#endif
}

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = true;
    ok &= test_auto_cpu_threads();
    ok &= test_f32_to_bf16_cpu();
    ok &= test_mxfp4_cpu_gpu_parity();
    ok &= test_grouped_gpu_vs_cpu_mxfp4();
    ok &= test_gdp_recurrence_parity();
    ok &= test_gdp_warp_fast_paths();
    ok &= test_gdp_wy_prefill_parity();
    ok &= test_dsa_radix_topk_and_mqa();
    ok &= test_fp8_block32_linear();
    ok &= test_prefill_bf16_f16_linear();
    ok &= test_grouped_cpu_mxfp4();
    ok &= test_sk_gpu_vs_cpu_parity();
    ok &= test_parallel_moe_router();
    ok &= test_kquant_cuda_and_cpu_parity();
    ok &= test_fused_q8_epilogues();
    ok &= test_mqa16_and_256k_dsa_topk();
    ok &= test_mqa_tiled_tc_parity();
    ok &= test_q8_1_subnormal_zero();
    ok &= test_mxfp4_w1_grouped_non_mult16();
    ok &= test_router_topk_nonfinite_logits();
    ok &= test_prefix_kv_invalidation();
    ok &= test_elastic_vmm();
    ok &= test_eprof_peer_interleave_placement();
    ok &= test_gpu_sampling();
    ok &= test_gumbel_top_draw_clamp();
    ok &= test_mxfp4_tc_grouped_parity();
    ok &= test_mmproj_gguf();
    ok &= test_dsa_indexer_tc_parity();
    ok &= test_dense_bf16_prefill_cache();
    ok &= test_dsa_kv_quant_parity();
    ok &= test_mtp_spec_sampling_single_step();
    ok &= test_mtp_spec_sampling_chain();
    ok &= test_tekken_consecutive_turns();
    ok &= test_tekken_available_tools_placement();
    ok &= test_http_json_escape_utf8();
    ok &= test_peer_link_decision();
    ok &= test_max_verify_drafts();
    ok &= test_rollback_copy();
    ok &= test_prefix_split_pos();
    ok &= test_gdp_halo_plan_11047();
    ok &= test_decode_serve_path();
    ok &= test_gpu_batched_spec_filter_parity();
    ok &= test_peer_direct_nvlink_p2p();
    ok &= test_bf16_to_q4_0_parity();
    ok &= test_bf16_to_q8_0_and_f16_dense_parity();
    ok &= test_wave3_cpu_blocked_and_wmma32_parity();
    ok &= test_dsa_topk_fast_and_tc64_parity();
    ok &= test_dsa_tile64_vs_tile32();
    ok &= test_expert_plan();
    ok &= test_smart_checkpoint_eviction_and_collection();
    ok &= test_bf16_to_f16_nan_and_http_cors();
    ok &= test_mmproj_token_probe_and_spill_v4();
    ok &= test_stale_spill_tmp_cleanup();
    ok &= test_peer_direct_signal_mxfp4();
    ok &= test_serve_hold_bounds();
    ok &= test_random_default_seed();
    ok &= test_ncx_tmax_clamp_11238();
    ok &= test_iq1s_codec_parity();
    std::printf("ALL UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
