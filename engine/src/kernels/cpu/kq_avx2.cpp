// src/kernels/cpu/kq_avx2.cpp - Unsloth UD-Q4_K_XL's expert rows (Q4_K gate/up, Q5_1 and Q8_0 down) for several tokens at once, and the BF16
// router dots of the routing-aware prefetch.
//
// The dot kernels themselves (one weight row against up to 8 tokens' quantised activations, every token's result bit-identical to the
// single-token Avx2 dot of the quant layer) are in kq_dots_avx2.cpp; this file is the glue: the token-group loop, the SwiGLU of the gate / up
// rows and the BF16 router dots (an estimate only: no bit contract).
//
// The gain over one-token dots is the weight-side work and the weight bytes, read once per verify window instead of once per token.
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "kq_dots_avx2.hpp"   // kqd::q4k_dot, q5_1_dot_nt, q8_0_dot_nt (and the block types)

#include <immintrin.h>

#include <cmath>
#include <cstdlib>
#include <cstring>

namespace strata::kernels::cpu {
namespace {

constexpr int MAXT = 8;   // the verify window's tokens per group (kVerifyMaxT)

// sum of the 8 lanes: (high half + low half), then the two 64-bit halves, then the two lanes
inline float bf16_hsum8(const __m256 x) {
    __m128 r = _mm_add_ps(_mm256_extractf128_ps(x, 1), _mm256_castps256_ps128(x));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    r = _mm_add_ss(r, _mm_movehdup_ps(r));
    return _mm_cvtss_f32(r);
}

inline float h2f(ggml_half h) {
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) u)));
}

inline __m256 mul_sum_us8_pairs_float(const __m256i ax, const __m256i sy) {
    const __m256i ones = _mm256_set1_epi16(1);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, _mm256_maddubs_epi16(ax, sy)));
}

// STRATA_Q8_CPU_PAIR=1: paired Q8_0 gate+up dot reusing the loaded Q8_0 activation row
template <int NT>
void q8_0_dot_pair(const block_q8_0* gate, const block_q8_0* up, int nb, const void* const* act,
                   float* gate_res, float* up_res) {
    __m256 g_acc[NT]{}, u_acc[NT]{};
    for (int ib = 0; ib < nb; ++ib) {
        const float gd = h2f(gate[ib].d);
        const __m256i qg = _mm256_loadu_si256((const __m256i*) gate[ib].qs);
        const __m256i ag = _mm256_sign_epi8(qg, qg);
        const float ud = h2f(up[ib].d);
        const __m256i qu = _mm256_loadu_si256((const __m256i*) up[ib].qs);
        const __m256i au = _mm256_sign_epi8(qu, qu);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const float yd = h2f(y->d);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            const __m256 gq = mul_sum_us8_pairs_float(ag, _mm256_sign_epi8(qy, qg));
            g_acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(gd * yd), gq, g_acc[t]);
            const __m256 uq = mul_sum_us8_pairs_float(au, _mm256_sign_epi8(qy, qu));
            u_acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(ud * yd), uq, u_acc[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        gate_res[t] = bf16_hsum8(g_acc[t]);
        up_res[t] = bf16_hsum8(u_acc[t]);
    }
}

// STRATA_Q8_ROW2=1: 2-row interleaved Q8_0 down-proj dot for nt=1..2 (reuses loaded Q8_0 activation block
// across 2 weight rows, breaks Haswell's 5-cycle FMA chain, bit-exact per row).
template <int NT>
void q8_0_dot_2rows(const block_q8_0* x0, const block_q8_0* x1, int nb, const void* const* act,
                    float* res0, float* res1) {
    __m256 acc0[NT]{}, acc1[NT]{};
    for (int ib = 0; ib < nb; ++ib) {
        if (ib + 4 < nb) {
            _mm_prefetch((const char*) (x0 + ib + 4), _MM_HINT_T0);
            _mm_prefetch((const char*) (x1 + ib + 4), _MM_HINT_T0);
        }
        const float d0 = h2f(x0[ib].d);
        const __m256i w0 = _mm256_loadu_si256((const __m256i*) x0[ib].qs);
        const __m256i aw0 = _mm256_sign_epi8(w0, w0);
        const float d1 = h2f(x1[ib].d);
        const __m256i w1 = _mm256_loadu_si256((const __m256i*) x1[ib].qs);
        const __m256i aw1 = _mm256_sign_epi8(w1, w1);
        for (int t = 0; t < NT; ++t) {
            const block_q8_0* y = (const block_q8_0*) act[t] + ib;
            const float yd = h2f(y->d);
            const __m256i qy = _mm256_loadu_si256((const __m256i*) y->qs);
            acc0[t] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * yd), mul_sum_us8_pairs_float(aw0, _mm256_sign_epi8(qy, w0)), acc0[t]);
            acc1[t] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * yd), mul_sum_us8_pairs_float(aw1, _mm256_sign_epi8(qy, w1)), acc1[t]);
        }
    }
    for (int t = 0; t < NT; ++t) {
        res0[t] = bf16_hsum8(acc0[t]);
        res1[t] = bf16_hsum8(acc1[t]);
    }
}

void dot_rows(int type, const uint8_t* row, int n, const void* const* act, int nt, float* res) {
    switch (type) {
        case 12: kqd::q4k_dot((const block_q4_K*) row, n / QK_K, act, nt, res); break;
        case 14: kqd::q6k_dot((const block_q6_K*) row, n / QK_K, act, nt, res); break;
        case 7: kqd::q5_1_dot_nt((const block_q5_1*) row, n / QK5_1, act, nt, res); break;
        case 8: kqd::q8_0_dot_nt((const block_q8_0*) row, n / QK8_0, act, nt, res); break;
        default: break;
    }
}

}  // namespace

void bf16_rows_dot_multi(const uint16_t* w, int rows, int cols, const float* x, int nt, float* out) {
    for (int t0 = 0; t0 < nt; t0 += 4) {
        const int m = nt - t0 < 4 ? nt - t0 : 4;
        const float* x0 = x + (size_t) t0 * cols;
        const float* x1 = x0 + cols;
        const float* x2 = x1 + cols;
        const float* x3 = x2 + cols;
        for (int r = 0; r < rows; ++r) {
            const uint16_t* wr = w + (size_t) r * (size_t) cols;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(),
                   a3 = _mm256_setzero_ps();
            for (int c = 0; c + 8 <= cols; c += 8) {
                const __m256 wf = _mm256_castsi256_ps(
                    _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c))), 16));
                a0 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x0 + c), a0);
                if (m > 1) a1 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x1 + c), a1);
                if (m > 2) a2 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x2 + c), a2);
                if (m > 3) a3 = _mm256_fmadd_ps(wf, _mm256_loadu_ps(x3 + c), a3);
            }
            out[(size_t) t0 * rows + r] = bf16_hsum8(a0);
            if (m > 1) out[(size_t) (t0 + 1) * rows + r] = bf16_hsum8(a1);
            if (m > 2) out[(size_t) (t0 + 2) * rows + r] = bf16_hsum8(a2);
            if (m > 3) out[(size_t) (t0 + 3) * rows + r] = bf16_hsum8(a3);
        }
    }
}

void bf16_rows_dot(const uint16_t* w, int rows, int cols, const float* x, float* out) {
    for (int r = 0; r < rows; ++r) {
        const uint16_t* wr = w + (size_t) r * (size_t) cols;
        __m256 acc = _mm256_setzero_ps();
        int c = 0;
        for (; c + 8 <= cols; c += 8) {
            const __m256i h = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*) (wr + c)));
            acc = _mm256_fmadd_ps(_mm256_castsi256_ps(_mm256_slli_epi32(h, 16)), _mm256_loadu_ps(x + c), acc);
        }
        float s = bf16_hsum8(acc);
        for (; c < cols; ++c) {
            const uint32_t b = (uint32_t) wr[c] << 16;
            float f;
            std::memcpy(&f, &b, 4);
            s += f * x[c];
        }
        out[r] = s;
    }
}

void kq256_gu_rows(int type, const uint8_t* blob, size_t gu_row, size_t up_off, int n, const void* const* act, int nt,
                   float* const* ff, int r0, int r1) {
    if (kqd::kq256_zen3_enabled()) {
        if (type == 12) { kqd::q4k_gu_rows_zen3(blob, gu_row, up_off, n, act, nt, ff, r0, r1); return; }
        if (type == 14) { kqd::q6k_gu_rows_zen3(blob, gu_row, up_off, n, act, nt, ff, r0, r1); return; }
    }
    static const bool pair = [] {
        const char* v = std::getenv("STRATA_Q8_CPU_PAIR");
        return v && v[0] == '1';
    }();
    if (pair && type == 8 && nt >= 1 && nt <= MAXT) {
        const int nb = n / QK8_0;
        for (int r = r0; r < r1; ++r) {
            const auto* gate = (const block_q8_0*) (blob + (size_t) r * gu_row);
            const auto* up = (const block_q8_0*) (blob + up_off + (size_t) r * gu_row);
            float g[MAXT], u[MAXT];
            switch (nt) {
                case 1: q8_0_dot_pair<1>(gate, up, nb, act, g, u); break;
                case 2: q8_0_dot_pair<2>(gate, up, nb, act, g, u); break;
                case 3: q8_0_dot_pair<3>(gate, up, nb, act, g, u); break;
                case 4: q8_0_dot_pair<4>(gate, up, nb, act, g, u); break;
                case 5: q8_0_dot_pair<5>(gate, up, nb, act, g, u); break;
                case 6: q8_0_dot_pair<6>(gate, up, nb, act, g, u); break;
                case 7: q8_0_dot_pair<7>(gate, up, nb, act, g, u); break;
                case 8: q8_0_dot_pair<8>(gate, up, nb, act, g, u); break;
            }
            for (int t = 0; t < nt; ++t) ff[t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float g[MAXT], u[MAXT];
        for (int r = r0; r < r1; ++r) {
            dot_rows(type, blob + (size_t) r * gu_row, n, act + t0, m, g);
            dot_rows(type, blob + up_off + (size_t) r * gu_row, n, act + t0, m, u);
            // native_gu_rows' own SwiGLU expression: the same bits as the per-token ggml path
            for (int t = 0; t < m; ++t) ff[t0 + t][r] = (g[t] / (1.f + std::exp(-g[t]))) * u[t];
        }
    }
}

void kq256_rows(int type, const uint8_t* w, size_t row_bytes, int n, const void* const* act, int nt, float* const* out,
                int r0, int r1) {
    if (kqd::kq256_zen3_enabled()) {
        if (type == 12) { kqd::q4k_rows_zen3(w, row_bytes, n, act, nt, out, r0, r1); return; }
        if (type == 14) { kqd::q6k_rows_zen3(w, row_bytes, n, act, nt, out, r0, r1); return; }
    }
    static const bool row2 = [] {
        const char* v = std::getenv("STRATA_Q8_ROW2");
        return v != nullptr && v[0] == '1';
    }();
    if (row2 && type == 8 && (nt == 1 || nt == 2)) {
        const int nb = n / QK8_0;
        int r = r0;
        for (; r + 1 < r1; r += 2) {
            const auto* x0 = (const block_q8_0*) (w + (size_t) r * row_bytes);
            const auto* x1 = (const block_q8_0*) (w + (size_t) (r + 1) * row_bytes);
            float s0[2], s1[2];
            if (nt == 1) q8_0_dot_2rows<1>(x0, x1, nb, act, s0, s1);
            else q8_0_dot_2rows<2>(x0, x1, nb, act, s0, s1);
            for (int t = 0; t < nt; ++t) {
                out[t][r] = s0[t];
                out[t][r + 1] = s1[t];
            }
        }
        if (r < r1) {
            float s[2];
            dot_rows(type, w + (size_t) r * row_bytes, n, act, nt, s);
            for (int t = 0; t < nt; ++t) out[t][r] = s[t];
        }
        return;
    }
    for (int t0 = 0; t0 < nt; t0 += MAXT) {
        const int m = nt - t0 < MAXT ? nt - t0 : MAXT;
        float s[MAXT];
        for (int r = r0; r < r1; ++r) {
            dot_rows(type, w + (size_t) r * row_bytes, n, act + t0, m, s);
            for (int t = 0; t < m; ++t) out[t0 + t][r] = s[t];
        }
    }
}

}  // namespace strata::kernels::cpu
