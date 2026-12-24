// engine/src/nemochonk/nc_mmproj.hpp - Native Pixtral vision encoder (mmproj tensors in a GGUF file) for NemoChonk.
#pragma once

#include "nc_gguf.hpp"
#include "nc_kernels.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(NC_MMPROJ_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

inline std::array<uint8_t, 32> nc_sha256(const uint8_t* data, size_t len) noexcept {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t H[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) noexcept -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t* blk) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)blk[4 * i] << 24) | ((uint32_t)blk[4 * i + 1] << 16) |
                   ((uint32_t)blk[4 * i + 2] << 8) | (uint32_t)blk[4 * i + 3];
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = H[0], b = H[1], c = H[2], d = H[3], e = H[4], f = H[5], g = H[6], h = H[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        H[0] += a; H[1] += b; H[2] += c; H[3] += d;
        H[4] += e; H[5] += f; H[6] += g; H[7] += h;
    };

    size_t pos = 0;
    while (pos + 64 <= len) {
        compress(data + pos);
        pos += 64;
    }
    uint8_t tail[128] = {};
    const size_t rem = len - pos;
    if (rem > 0 && data) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem + 9 <= 64) ? 1u : 2u;
    const uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) {
        tail[pad_blocks * 64 - 1 - i] = (uint8_t)((bit_len >> (8 * i)) & 0xFFu);
    }
    compress(tail);
    if (pad_blocks == 2u) compress(tail + 64);

    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[(size_t)(4 * i + 0)] = (uint8_t)((H[i] >> 24) & 0xFFu);
        out[(size_t)(4 * i + 1)] = (uint8_t)((H[i] >> 16) & 0xFFu);
        out[(size_t)(4 * i + 2)] = (uint8_t)((H[i] >> 8) & 0xFFu);
        out[(size_t)(4 * i + 3)] = (uint8_t)(H[i] & 0xFFu);
    }
    return out;
}

inline uint16_t nc_f32_to_fp16_rn(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x477FE000u) {
        if (absx > 0x7F800000u) return (uint16_t)(sign | 0x7E00u);
        return (uint16_t)(sign | 0x7BFFu);
    }
    if (absx < 0x38800000u) {
        if (absx < 0x33000000u) return (uint16_t)sign;
        const uint32_t exp = absx >> 23;
        const uint32_t mant = (absx & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t rem = mant & ((1u << shift) - 1u);
        uint32_t q = mant >> shift;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) q += 1u;
        return (uint16_t)(sign | q);
    }
    uint32_t h_exp = ((absx >> 23) - 112u) << 10;
    const uint32_t mant = absx & 0x007FFFFFu;
    uint32_t q = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        q += 1u;
        if (q == 0x0400u) { q = 0; h_exp += 0x0400u; }
    }
    return (uint16_t)(sign | h_exp | q);
}

#ifdef __CUDACC__
__global__ void k_mmproj_softmax_rows(float* __restrict__ scores, int N, float scale) {
    const int row = blockIdx.x;
    float* r = scores + (int64_t)row * N;
    float mx = -1e30f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float v = r[j] * scale;
        r[j] = v;
        if (v > mx) mx = v;
    }
    __shared__ float s_red[32];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : -1e30f;
        for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
        s_red[0] = v;
    }
    __syncthreads();
    const float row_max = s_red[0];
    __syncthreads();

    float sum_e = 0.0f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) {
        float e = __expf(r[j] - row_max);
        r[j] = e;
        sum_e += e;
    }
    for (int off = 16; off > 0; off >>= 1) sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, off);
    if (lane == 0) s_red[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float v = (threadIdx.x < (blockDim.x >> 5)) ? s_red[threadIdx.x] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
        s_red[0] = v;
    }
    __syncthreads();
    const float inv_sum = 1.0f / fmaxf(s_red[0], 1e-12f);
    for (int j = threadIdx.x; j < N; j += blockDim.x) r[j] *= inv_sum;
}
#endif

struct NcMmprojConfig {
    std::string projector_type = "pixtral";
    int projection_dim = 3072;
    int image_size = 1540;
    int patch_size = 14;
    int hidden_size = 2048;
    int ffn_size = 6144;
    int block_count = 30;
    int head_count = 16;
    int spatial_merge_size = 2;
    float norm_eps = 1e-5f;
    float rope_freq_base = 10000.0f;
    bool use_silu = true;
    float image_mean[3] = {0.48145467f, 0.45782751f, 0.40821072f};
    float image_std[3]  = {0.26862955f, 0.26130259f, 0.27577710f};
};

inline bool parse_mmproj_config(const NcGgufDir& gguf, NcMmprojConfig& cfg, std::string& err) {
    auto get_i = [&](const char* k, int def) -> int {
        const auto* v = gguf.get_meta(k);
        return v ? (int)v->as_i64(def) : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const auto* v = gguf.get_meta(k);
        return v ? (float)v->as_f64(def) : def;
    };
    const auto* arch = gguf.get_meta("general.architecture");
    if (!arch || arch->str != "clip") {
        err = "mmproj GGUF missing general.architecture='clip'";
        return false;
    }
    if (const auto* pt = gguf.get_meta("clip.projector_type")) {
        if (!pt->str.empty()) cfg.projector_type = pt->str;
    }
    cfg.projection_dim     = get_i("clip.vision.projection_dim", 3072);
    cfg.image_size         = get_i("clip.vision.preproc_image_size", get_i("clip.vision.image_size", 1540));
    cfg.patch_size         = get_i("clip.vision.patch_size", 14);
    cfg.hidden_size        = get_i("clip.vision.embedding_length", 2048);
    cfg.ffn_size           = get_i("clip.vision.feed_forward_length", 6144);
    cfg.block_count        = get_i("clip.vision.block_count", 30);
    cfg.head_count         = get_i("clip.vision.attention.head_count", 16);
    cfg.spatial_merge_size = get_i("clip.vision.spatial_merge_size", 2);
    cfg.norm_eps           = get_f("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    cfg.rope_freq_base     = get_f("clip.rope.freq_base", 10000.0f);
    cfg.use_silu           = get_i("clip.use_silu", 1) != 0;

    if (const auto* m = gguf.get_meta("clip.vision.image_mean")) {
        if (m->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_mean[c] = (float)m->arr_f64[(size_t)c];
        }
    }
    if (const auto* s = gguf.get_meta("clip.vision.image_std")) {
        if (s->arr_f64.size() == 3) {
            for (int c = 0; c < 3; ++c) cfg.image_std[c] = (float)s->arr_f64[(size_t)c];
        }
    }
    if (cfg.hidden_size <= 0 || cfg.head_count <= 0 || cfg.hidden_size % cfg.head_count != 0) {
        err = "invalid mmproj hidden_size/head_count";
        return false;
    }
    if (!gguf.has("v.patch_embd.weight") || !gguf.has("mm.patch_merger.weight")) {
        err = "mmproj GGUF missing Pixtral vision/merger tensors";
        return false;
    }
    return true;
}

class NcMmprojEncoder {
public:
    ~NcMmprojEncoder() { unload(); }

    bool is_loaded() const { return loaded_; }
    const NcMmprojConfig& config() const { return cfg_; }

    // Borrow the engine's already-initialized cuBLAS handle and streams on cuda_dev to avoid per-image
    // cublasCreate() overhead and extra cuBLAS workspace VRAM on tight GPUs. Borrowed handles are never destroyed.
    // Optional `reclaim_vram(want_free_bytes)` lets elastic engines free swappable expert chunks if free VRAM is tight.
    void attach_cuda_handles(int cuda_dev, cublasHandle_t cublas, cudaStream_t stream, cudaStream_t copy_stream,
                             std::function<bool(size_t)> reclaim_vram = {}) {
        cuda_dev_ = cuda_dev;
        ext_cublas_ = cublas;
        ext_stream_ = stream;
        ext_copy_stream_ = copy_stream;
        reclaim_vram_ = std::move(reclaim_vram);
    }

    bool load(const std::string& path, int cuda_dev, std::string& err) {
        unload();
        cuda_dev_ = cuda_dev;
        if (!gguf_.open(path, err)) return false;
        if (!parse_mmproj_config(gguf_, cfg_, err)) { gguf_.close(); return false; }

        // Preload small F32 vectors (norms, img_break); linear matrices are lazily cached in pinned 16-bit RAM on first encode.
        if (!gguf_.read_tensor_f32("v.pre_ln.weight", pre_ln_, err)) return false;
        if (!gguf_.read_tensor_f32("mm.input_norm.weight", mm_input_norm_, err)) return false;
        if (gguf_.has("v.token_embd.img_break")) {
            if (!gguf_.read_tensor_f32("v.token_embd.img_break", img_break_, err)) return false;
        }
        ln1_.resize((size_t)cfg_.block_count);
        ln2_.resize((size_t)cfg_.block_count);
        for (int i = 0; i < cfg_.block_count; ++i) {
            std::string p = "v.blk." + std::to_string(i);
            if (!gguf_.read_tensor_f32(p + ".ln1.weight", ln1_[(size_t)i], err)) return false;
            if (!gguf_.read_tensor_f32(p + ".ln2.weight", ln2_[(size_t)i], err)) return false;
        }
        loaded_ = true;
        return true;
    }

    void unload() {
        loaded_ = false;
        ext_cublas_ = nullptr;
        ext_stream_ = nullptr;
        ext_copy_stream_ = nullptr;
        reclaim_vram_ = {};
        gguf_.close();
        pre_ln_.clear();
        mm_input_norm_.clear();
        img_break_.clear();
        ln1_.clear();
        ln2_.clear();
        std::lock_guard<std::mutex> lk(cache_mu_);
        free_weight_cache_locked();
        img_lru_.clear();
        img_lru_bytes_ = 0;
    }

    void clear_image_cache() const {
        std::lock_guard<std::mutex> lk(cache_mu_);
        img_lru_.clear();
        img_lru_bytes_ = 0;
    }

    size_t image_cache_entries() const {
        std::lock_guard<std::mutex> lk(cache_mu_);
        return img_lru_.size();
    }

    static int compute_image_tokens_for_cfg(int src_w, int src_h, int patch_size,
                                            int spatial_merge_size, int image_size,
                                            bool has_img_break) {
        if (src_w <= 0 || src_h <= 0 || patch_size <= 0 || spatial_merge_size <= 0 || image_size <= 0) return 0;
        const int unit = patch_size * spatial_merge_size;
        const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)image_size);
        auto align_up = [&](int n) {
            int v = std::max(1, (int)std::nearbyint((double)n / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(src_w), dst_h = align_up(src_h);
        const int mh = (dst_h / patch_size) / spatial_merge_size;
        const int mw = (dst_w / patch_size) / spatial_merge_size;
        const int M = mh * mw;
        return has_img_break ? (M + std::max(0, mh - 1)) : M;
    }

    int compute_image_tokens(int src_w, int src_h) const {
        const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
        return compute_image_tokens_for_cfg(src_w, src_h, cfg_.patch_size, cfg_.spatial_merge_size,
                                            cfg_.image_size, has_brk);
    }

    // Cheaply compute SHA-256 + exact post-merge token count from file header without decoding pixels or loading weights.
    bool probe_image_file(const std::string& path, int& out_tokens,
                          std::array<uint8_t, 32>& out_sha256, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            err = "failed to open image file: " + path;
            return false;
        }
        const std::streamsize sz = ifs.tellg();
        if (sz <= 0 || sz > (128LL << 20)) {
            err = "invalid image file size: " + path;
            return false;
        }
        std::vector<uint8_t> raw((size_t)sz);
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
            err = "failed to read image file: " + path;
            return false;
        }
        out_sha256 = nc_sha256(raw.data(), raw.size());
        if (lookup_image_tokens(out_sha256, out_tokens)) return true;
        int w = 0, h = 0, ch = 0;
        constexpr uint64_t kMaxImagePixels = 64000000ULL;
        if (!stbi_info_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch) ||
            w <= 0 || h <= 0 || (uint64_t)w * (uint64_t)h > kMaxImagePixels) {
            err = "image dimensions invalid or exceed 64 MP limit: " + path;
            return false;
        }
        out_tokens = compute_image_tokens(w, h);
        return out_tokens > 0;
    }

    // Cheaply compute SHA-256 + exact post-merge token count from data URI without pixel decoding or running ViT.
    bool probe_image_url(const std::string& url, int& out_tokens,
                         std::array<uint8_t, 32>& out_sha256, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (url.rfind("data:image/", 0) != 0) {
            err = "image_url over HTTP must use a data:image/...;base64,... URI";
            return false;
        }
        const size_t comma = url.find(',');
        if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
        const char* b64 = url.data() + comma + 1;
        const size_t b64_len = url.size() - comma - 1;
        out_sha256 = nc_sha256(reinterpret_cast<const uint8_t*>(b64), b64_len);
        if (lookup_image_tokens(out_sha256, out_tokens)) return true;
        std::vector<uint8_t> raw = decode_base64(b64, b64_len);
        int w = 0, h = 0, ch = 0;
        constexpr uint64_t kMaxImagePixels = 64000000ULL;
        if (!stbi_info_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch) ||
            w <= 0 || h <= 0 || (uint64_t)w * (uint64_t)h > kMaxImagePixels) {
            err = "image dimensions invalid or exceed 64 MP limit";
            return false;
        }
        out_tokens = compute_image_tokens(w, h);
        return out_tokens > 0;
    }

    // Preload the 16-bit pinned vision weight slab (safe to call from a background thread after READY).
    bool preload_weights(std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        const char* ref_env = std::getenv("STRATA_NC_MMPROJ_REF");
        if ((ref_env && ref_env[0] == '1') || nc_use_fp32_prefill(cuda_dev_)) return true;
        const bool use_fp16 = !nc_device_has_bf16_tc(cuda_dev_);
        return ensure_weight_cache(use_fp16, err);
    }

    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err,
                           std::array<uint8_t, 32>* out_sha256 = nullptr) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs) {
            err = "failed to open image file: " + path;
            return false;
        }
        const std::streamsize sz = ifs.tellg();
        if (sz <= 0 || sz > (128LL << 20)) {
            err = "invalid image file size: " + path;
            return false;
        }
        std::vector<uint8_t> raw((size_t)sz);
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
            err = "failed to read image file: " + path;
            return false;
        }
        return encode_compressed_bytes(raw.data(), raw.size(), path, out_bf16, out_tokens, err, out_sha256);
    }

    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err,
                          std::array<uint8_t, 32>* out_sha256 = nullptr) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (url.rfind("data:image/", 0) == 0) {
            size_t comma = url.find(',');
            if (comma == std::string::npos) { err = "invalid data URI image"; return false; }
            const char* b64 = url.data() + comma + 1;
            const size_t b64_len = url.size() - comma - 1;
            // Fast path: hash raw base64 payload to check cache before even base64/image decoding
            const std::array<uint8_t, 32> b64_sha = nc_sha256(reinterpret_cast<const uint8_t*>(b64), b64_len);
            if (lookup_image_cache(b64_sha, out_bf16, out_tokens)) {
                if (out_sha256) *out_sha256 = b64_sha;
                return true;
            }
            std::vector<uint8_t> raw = decode_base64(b64, b64_len);
            int w = 0, h = 0, ch = 0;
            constexpr uint64_t kMaxImagePixels = 64000000ULL;
            if (!stbi_info_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch) ||
                w <= 0 || h <= 0 || (uint64_t)w * (uint64_t)h > kMaxImagePixels) {
                err = "image dimensions invalid or exceed 64 MP limit";
                return false;
            }
            uint8_t* rgb = stbi_load_from_memory(raw.data(), (int)raw.size(), &w, &h, &ch, 3);
            if (!rgb) { err = "failed to decode base64 image"; return false; }
            bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
            stbi_image_free(rgb);
            if (ok) {
                store_image_cache(b64_sha, out_bf16, out_tokens);
                if (out_sha256) *out_sha256 = b64_sha;
            }
            return ok;
        }
        err = "image_url over HTTP must use a data:image/...;base64,... URI";
        return false;
    }

    bool encode_rgb(const uint8_t* rgb, int src_w, int src_h,
                    std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }
        const char* ref_env = std::getenv("STRATA_NC_MMPROJ_REF");
        if ((ref_env && ref_env[0] == '1') || nc_use_fp32_prefill(cuda_dev_)) {
            return encode_rgb_ref(rgb, src_w, src_h, out_bf16, out_tokens, err);
        }
        return encode_rgb_gpu(rgb, src_w, src_h, out_bf16, out_tokens, err);
    }

    // Legacy FP32/CPU reference encoder kept for Pascal fallback and unit-test parity verification (STRATA_NC_MMPROJ_REF=1).
    bool encode_rgb_ref(const uint8_t* rgb, int src_w, int src_h,
                        std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        if (!loaded_) { err = "mmproj encoder not loaded"; return false; }
        if (!rgb || src_w <= 0 || src_h <= 0) { err = "invalid RGB image"; return false; }

        std::vector<float> patch_embd_f32, mm_patch_merger_f32;
        if (!gguf_.read_tensor_f32("v.patch_embd.weight", patch_embd_f32, err)) return false;
        if (!gguf_.read_tensor_f32("mm.patch_merger.weight", mm_patch_merger_f32, err)) return false;

        const int unit = cfg_.patch_size * cfg_.spatial_merge_size;
        const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)cfg_.image_size);
        auto align_up = [&](int n) {
            int v = std::max(1, (int)std::nearbyint((double)n / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(src_w), dst_h = align_up(src_h);
        const auto TX = build_bicubic_taps(src_w, dst_w), TY = build_bicubic_taps(src_h, dst_h);

        std::vector<float> img((size_t)3 * dst_h * dst_w);
        for (int y = 0; y < dst_h; ++y) {
            const Tap& ty = TY[(size_t)y];
            for (int x = 0; x < dst_w; ++x) {
                const Tap& tx = TX[(size_t)x];
                for (int c = 0; c < 3; ++c) {
                    float v = 0.0f;
                    for (int j = 0; j < 4; ++j)
                        for (int i = 0; i < 4; ++i)
                            v += (float)rgb[((size_t)ty.p[j] * src_w + tx.p[i]) * 3 + c] * (tx.w[i] * ty.w[j]);
                    img[(size_t)c * dst_h * dst_w + (size_t)y * dst_w + x] =
                        (v / 255.0f - cfg_.image_mean[c]) / cfg_.image_std[c];
                }
            }
        }

        const int ps = cfg_.patch_size;
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;

        std::vector<float> x((size_t)N * H, 0.0f);
        const int patch_elems = 3 * ps * ps;
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* dst = x.data() + (size_t)(py * nw + px) * H;
                for (int oc = 0; oc < H; ++oc) {
                    const float* w_oc = patch_embd_f32.data() + (size_t)oc * patch_elems;
                    double acc = 0.0;
                    for (int c = 0; c < 3; ++c) {
                        for (int ky = 0; ky < ps; ++ky) {
                            const float* im_row = img.data() + ((size_t)c * dst_h + py * ps + ky) * dst_w + px * ps;
                            const float* wk_row = w_oc + ((size_t)c * ps + ky) * ps;
                            for (int kx = 0; kx < ps; ++kx) acc += (double)im_row[kx] * wk_row[kx];
                        }
                    }
                    dst[oc] = (float)acc;
                }
            }
        }
        rmsnorm_inplace(x.data(), pre_ln_.data(), N, H, cfg_.norm_eps);

        std::vector<float> rope_cos((size_t)N * hd), rope_sin((size_t)N * hd);
        build_2d_rope(nh, nw, hd, cfg_.rope_freq_base, rope_cos.data(), rope_sin.data());

        cudaSetDevice(cuda_dev_);
        const bool use_bf16_tc = nc_device_has_bf16_tc(cuda_dev_);
        cublasHandle_t cublas = ext_cublas_;
        bool owns_cublas = false;
        if (!cublas) {
            if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
                err = "mmproj cublasCreate failed";
                return false;
            }
            owns_cublas = true;
        }
        const size_t max_w_elems = (size_t)std::max(H, F) * std::max(H, std::max(F, cfg_.projection_dim));
        const size_t max_act_elems = (size_t)N * std::max(H, F);
        const size_t elem_sz = use_bf16_tc ? 2u : 4u;
        void* d_w = nullptr; void* d_a = nullptr; void* d_b = nullptr;
        float* d_qh = nullptr; float* d_kh = nullptr; float* d_vh = nullptr; float* d_oh = nullptr; float* d_scores = nullptr;
        if (cudaMalloc(&d_w, max_w_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_a, max_act_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_b, max_act_elems * elem_sz) != cudaSuccess ||
            cudaMalloc(&d_qh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_kh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_vh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_oh, (size_t)N * H * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&d_scores, (size_t)N * N * sizeof(float)) != cudaSuccess) {
            if (d_w) cudaFree(d_w); if (d_a) cudaFree(d_a); if (d_b) cudaFree(d_b);
            if (d_qh) cudaFree(d_qh); if (d_kh) cudaFree(d_kh); if (d_vh) cudaFree(d_vh);
            if (d_oh) cudaFree(d_oh); if (d_scores) cudaFree(d_scores);
            if (owns_cublas) cublasDestroy(cublas);
            err = "mmproj temporary CUDA alloc failed";
            return false;
        }

        auto gpu_linear = [&](const std::string& tname, const std::vector<float>& in, int rows, int in_d, int out_d,
                              std::vector<float>& out) -> bool {
            std::vector<float> wf;
            if (!gguf_.read_tensor_f32(tname, wf, err)) return false;
            if ((int)wf.size() != out_d * in_d) { err = "mmproj linear dim mismatch for " + tname; return false; }
            float alpha = 1.0f, beta = 0.0f;
            if (use_bf16_tc) {
                std::vector<uint16_t> wb(wf.size()), ab((size_t)rows * in_d), bb((size_t)rows * out_d);
                for (size_t i = 0; i < wf.size(); ++i) wb[i] = nc_dq::f32_to_bf16_rn(wf[i]);
                for (size_t i = 0; i < ab.size(); ++i) ab[i] = nc_dq::f32_to_bf16_rn(in[i]);
                cudaMemcpy(d_w, wb.data(), wb.size() * 2, cudaMemcpyHostToDevice);
                cudaMemcpy(d_a, ab.data(), ab.size() * 2, cudaMemcpyHostToDevice);
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_16BF, in_d,
                                                 d_a, CUDA_R_16BF, in_d, &beta,
                                                 d_b, CUDA_R_16BF, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx failed"; return false; }
                cudaMemcpy(bb.data(), d_b, bb.size() * 2, cudaMemcpyDeviceToHost);
                out.resize(bb.size());
                for (size_t i = 0; i < bb.size(); ++i) {
                    uint32_t u = (uint32_t)bb[i] << 16;
                    std::memcpy(&out[i], &u, 4);
                }
            } else {
                cudaMemcpy(d_w, wf.data(), wf.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_a, in.data(), (size_t)rows * in_d * 4, cudaMemcpyHostToDevice);
                cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                                 out_d, rows, in_d, &alpha,
                                                 d_w, CUDA_R_32F, in_d,
                                                 d_a, CUDA_R_32F, in_d, &beta,
                                                 d_b, CUDA_R_32F, out_d,
                                                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
                if (st != CUBLAS_STATUS_SUCCESS) { err = "mmproj cublasGemmEx(F32) failed"; return false; }
                out.resize((size_t)rows * out_d);
                cudaMemcpy(out.data(), d_b, out.size() * 4, cudaMemcpyDeviceToHost);
            }
            return true;
        };

        std::vector<float> hnorm((size_t)N * H), q, k, v, attn_out((size_t)N * H), proj, gate, up, ff_in((size_t)N * F), ff_out;
        bool ok = true;
        for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
            const std::string bp = "v.blk." + std::to_string(bi);
            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln1_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".attn_q.weight", hnorm, N, H, H, q) &&
                 gpu_linear(bp + ".attn_k.weight", hnorm, N, H, H, k) &&
                 gpu_linear(bp + ".attn_v.weight", hnorm, N, H, H, v);
            if (!ok) break;

            apply_2d_rope(q.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());
            apply_2d_rope(k.data(), N, n_heads, hd, rope_cos.data(), rope_sin.data());

            const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);
            std::vector<float> qh((size_t)N * H), kh((size_t)N * H), vh((size_t)N * H), oh((size_t)N * H);
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < N; ++i) {
                    std::memcpy(&qh[((size_t)h * N + i) * hd], &q[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    std::memcpy(&kh[((size_t)h * N + i) * hd], &k[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                    std::memcpy(&vh[((size_t)h * N + i) * hd], &v[((size_t)i * n_heads + h) * hd], (size_t)hd * sizeof(float));
                }
            }
            cudaMemcpy(d_qh, qh.data(), qh.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_kh, kh.data(), kh.size() * sizeof(float), cudaMemcpyHostToDevice);
            cudaMemcpy(d_vh, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice);
            float alpha = 1.0f, beta = 0.0f;
            for (int h = 0; h < n_heads; ++h) {
                const size_t hoff = (size_t)h * N * hd;
                cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                             N, N, hd, &alpha,
                             d_kh + hoff, CUDA_R_32F, hd,
                             d_qh + hoff, CUDA_R_32F, hd, &beta,
                             d_scores, CUDA_R_32F, N,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
#ifdef __CUDACC__
                k_mmproj_softmax_rows<<<N, 256, 0, ext_stream_>>>(d_scores, N, inv_sqrt_d);
#else
                std::vector<float> h_sc((size_t)N * N);
                cudaMemcpy(h_sc.data(), d_scores, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost);
                for (int r = 0; r < N; ++r) {
                    float* rowp = h_sc.data() + (size_t)r * N;
                    float mx = -1e30f;
                    for (int j = 0; j < N; ++j) { rowp[j] *= inv_sqrt_d; if (rowp[j] > mx) mx = rowp[j]; }
                    float se = 0.0f;
                    for (int j = 0; j < N; ++j) { rowp[j] = std::exp(rowp[j] - mx); se += rowp[j]; }
                    const float isum = 1.0f / std::max(se, 1e-12f);
                    for (int j = 0; j < N; ++j) rowp[j] *= isum;
                }
                cudaMemcpy(d_scores, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice);
#endif
                cublasGemmEx(cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                             hd, N, N, &alpha,
                             d_vh + hoff, CUDA_R_32F, hd,
                             d_scores, CUDA_R_32F, N, &beta,
                             d_oh + hoff, CUDA_R_32F, hd,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
            }
            cudaMemcpy(oh.data(), d_oh, oh.size() * sizeof(float), cudaMemcpyDeviceToHost);
            for (int h = 0; h < n_heads; ++h) {
                for (int i = 0; i < N; ++i) {
                    std::memcpy(&attn_out[((size_t)i * n_heads + h) * hd], &oh[((size_t)h * N + i) * hd], (size_t)hd * sizeof(float));
                }
            }

            if (!gpu_linear(bp + ".attn_out.weight", attn_out, N, H, H, proj)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

            std::memcpy(hnorm.data(), x.data(), (size_t)N * H * sizeof(float));
            rmsnorm_inplace(hnorm.data(), ln2_[(size_t)bi].data(), N, H, cfg_.norm_eps);

            ok = gpu_linear(bp + ".ffn_gate.weight", hnorm, N, H, F, gate) &&
                 gpu_linear(bp + ".ffn_up.weight", hnorm, N, H, F, up);
            if (!ok) break;
            for (size_t i = 0; i < ff_in.size(); ++i) {
                float g = gate[i];
                ff_in[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
            if (!gpu_linear(bp + ".ffn_down.weight", ff_in, N, F, H, ff_out)) { ok = false; break; }
            for (size_t i = 0; i < x.size(); ++i) x[i] += ff_out[i];
        }

        if (ok) {
            rmsnorm_inplace(x.data(), mm_input_norm_.data(), N, H, cfg_.norm_eps);
            const int sm = cfg_.spatial_merge_size;
            const int mh = nh / sm;
            const int mw = nw / sm;
            const int M = mh * mw;
            const int merge_in_dim = sm * sm * H;
            std::vector<float> merged((size_t)M * H, 0.0f);
            for (int my = 0; my < mh; ++my) {
                for (int mx = 0; mx < mw; ++mx) {
                    float* dst = merged.data() + (size_t)(my * mw + mx) * H;
                    std::vector<float> cat((size_t)merge_in_dim);
                    for (int c = 0; c < H; ++c) {
                        for (int dy = 0; dy < sm; ++dy) {
                            for (int dx = 0; dx < sm; ++dx) {
                                const float* src = x.data() + (size_t)((my * sm + dy) * nw + (mx * sm + dx)) * H;
                                cat[(size_t)(c * sm * sm + dy * sm + dx)] = src[c];
                            }
                        }
                    }
                    for (int o = 0; o < H; ++o) {
                        const float* wrow = mm_patch_merger_f32.data() + (size_t)o * merge_in_dim;
                        double acc = 0.0;
                        for (int k_i = 0; k_i < merge_in_dim; ++k_i) acc += (double)cat[(size_t)k_i] * wrow[k_i];
                        dst[o] = (float)acc;
                    }
                }
            }

            std::vector<float> p1, p2;
            ok = gpu_linear("mm.1.weight", merged, M, H, cfg_.projection_dim, p1);
            if (ok) {
                for (float& v_i : p1) {
                    v_i = 0.5f * v_i * (1.0f + std::erff(v_i * 0.7071067811865475f));
                }
                ok = gpu_linear("mm.2.weight", p1, M, cfg_.projection_dim, cfg_.projection_dim, p2);
            }
            if (ok) {
                const bool has_brk = !img_break_.empty() && (int)img_break_.size() == cfg_.projection_dim;
                out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                out_bf16.resize((size_t)out_tokens * cfg_.projection_dim);
                size_t wpos = 0;
                for (int my = 0; my < mh; ++my) {
                    for (int mx = 0; mx < mw; ++mx) {
                        const float* src = p2.data() + (size_t)(my * mw + mx) * cfg_.projection_dim;
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(src[d]);
                        }
                    }
                    if (has_brk && my + 1 < mh) {
                        for (int d = 0; d < cfg_.projection_dim; ++d) {
                            out_bf16[wpos++] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                        }
                    }
                }
                double sum2 = 0.0; int nans = 0;
                for (float v_i : p2) {
                    if (!std::isfinite(v_i)) nans++;
                    else sum2 += (double)v_i * v_i;
                }
                std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d, ref)\n",
                             dst_w, dst_h, nw, nh, out_tokens, std::sqrt(sum2 / std::max<size_t>(1, p2.size())), nans);
            }
        }

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_b);
        cudaFree(d_qh); cudaFree(d_kh); cudaFree(d_vh); cudaFree(d_oh); cudaFree(d_scores);
        if (owns_cublas) cublasDestroy(cublas);
        return ok;
    }

private:
    struct Tap { int p[4]; float w[4]; };

    struct CachedMat {
        size_t off_elems = 0;
        int out_d = 0;
        int in_d = 0;
        float scale = 1.0f;
    };

    struct BlockMats {
        CachedMat wq, wk, wv, wo, wgate, wup, wdown;
    };

    struct WeightCache {
        bool ready = false;
        bool use_fp16 = false;
        bool pinned = false;
        uint16_t* host_ptr = nullptr;
        size_t total_elems = 0;
        std::vector<uint16_t> pageable_fallback;
        CachedMat patch_embd;
        std::vector<BlockMats> blocks;
        CachedMat patch_merger;
        CachedMat mm1;
        CachedMat mm2;
    };

    struct CachedImg {
        std::array<uint8_t, 32> sha256{};
        std::vector<uint16_t> bf16;
        int tokens = 0;
    };

    static constexpr size_t kMaxCachedImages = 16;
    static constexpr size_t kMaxCachedImgBytes = 256ULL << 20; // 256 MiB max encoded embedding LRU

    static std::vector<Tap> build_bicubic_taps(int n, int m) {
        std::vector<Tap> t((size_t)m);
        constexpr float A = -0.75f;
        for (int i = 0; i < m; ++i) {
            const double z = (i + 0.5) * ((double)n / m) - 0.5;
            const int b0 = (int)std::floor(z);
            const float x = (float)(z - b0), y = 1.0f - x;
            for (int j = 0; j < 4; ++j) t[(size_t)i].p[j] = std::clamp(b0 + j - 1, 0, n - 1);
            float* w = t[(size_t)i].w;
            w[0] = A * x * y * y;
            w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
            w[2] = ((A + 2) * y - (A + 3)) * y * y + 1;
            w[3] = 1 - w[0] - w[1] - w[2];
        }
        return t;
    }

    void free_weight_cache_locked() const {
        if (wcache_.pinned && wcache_.host_ptr) {
            cudaFreeHost(wcache_.host_ptr);
        }
        wcache_.host_ptr = nullptr;
        wcache_.pinned = false;
        wcache_.pageable_fallback.clear();
        wcache_.blocks.clear();
        wcache_.total_elems = 0;
        wcache_.ready = false;
    }

    bool lookup_image_tokens(const std::array<uint8_t, 32>& sha, int& out_tokens) const {
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (const auto& entry : img_lru_) {
            if (entry.sha256 == sha) {
                out_tokens = entry.tokens;
                return true;
            }
        }
        return false;
    }

    bool lookup_image_cache(const std::array<uint8_t, 32>& sha,
                            std::vector<uint16_t>& out_bf16, int& out_tokens) const {
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (auto it = img_lru_.begin(); it != img_lru_.end(); ++it) {
            if (it->sha256 == sha) {
                out_bf16 = it->bf16;
                out_tokens = it->tokens;
                if (it != img_lru_.begin()) img_lru_.splice(img_lru_.begin(), img_lru_, it);
                return true;
            }
        }
        return false;
    }

    void store_image_cache(const std::array<uint8_t, 32>& sha,
                           const std::vector<uint16_t>& bf16, int tokens) const {
        const size_t entry_bytes = bf16.size() * sizeof(uint16_t);
        if (entry_bytes > kMaxCachedImgBytes) return;
        std::lock_guard<std::mutex> lk(cache_mu_);
        for (auto it = img_lru_.begin(); it != img_lru_.end(); ++it) {
            if (it->sha256 == sha) {
                img_lru_bytes_ -= it->bf16.size() * sizeof(uint16_t);
                it->bf16 = bf16;
                it->tokens = tokens;
                img_lru_bytes_ += entry_bytes;
                if (it != img_lru_.begin()) img_lru_.splice(img_lru_.begin(), img_lru_, it);
                return;
            }
        }
        while (!img_lru_.empty() &&
               (img_lru_.size() >= kMaxCachedImages || img_lru_bytes_ + entry_bytes > kMaxCachedImgBytes)) {
            img_lru_bytes_ -= img_lru_.back().bf16.size() * sizeof(uint16_t);
            img_lru_.pop_back();
        }
        img_lru_.push_front(CachedImg{sha, bf16, tokens});
        img_lru_bytes_ += entry_bytes;
    }

    bool encode_compressed_bytes(const uint8_t* raw, size_t raw_len, const std::string& label,
                                 std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err,
                                 std::array<uint8_t, 32>* out_sha256) const {
        const std::array<uint8_t, 32> sha = nc_sha256(raw, raw_len);
        if (lookup_image_cache(sha, out_bf16, out_tokens)) {
            if (out_sha256) *out_sha256 = sha;
            return true;
        }
        int w = 0, h = 0, ch = 0;
        constexpr uint64_t kMaxImagePixels = 64000000ULL;
        if (!stbi_info_from_memory(raw, (int)raw_len, &w, &h, &ch) ||
            w <= 0 || h <= 0 || (uint64_t)w * (uint64_t)h > kMaxImagePixels) {
            err = "image dimensions invalid or exceed 64 MP limit: " + label;
            return false;
        }
        uint8_t* rgb = stbi_load_from_memory(raw, (int)raw_len, &w, &h, &ch, 3);
        if (!rgb) {
            err = "failed to decode image file: " + label;
            return false;
        }
        bool ok = encode_rgb(rgb, w, h, out_bf16, out_tokens, err);
        stbi_image_free(rgb);
        if (ok) {
            store_image_cache(sha, out_bf16, out_tokens);
            if (out_sha256) *out_sha256 = sha;
        }
        return ok;
    }

    // Lazily load all 214 linear weights once into a contiguous pinned 16-bit host slab (FP16 on sm_70..79, BF16 on sm_80+).
    bool ensure_weight_cache(bool use_fp16, std::string& err) const {
        std::lock_guard<std::mutex> lk(cache_mu_);
        if (wcache_.ready && wcache_.use_fp16 == use_fp16) return true;
        free_weight_cache_locked();

        const auto t0 = std::chrono::steady_clock::now();
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int ps = cfg_.patch_size;
        const int sm = cfg_.spatial_merge_size;
        const int P = cfg_.projection_dim;

        struct LoadDesc {
            std::string name;
            CachedMat* dst;
            int out_d;
            int in_d;
        };
        wcache_.blocks.resize((size_t)cfg_.block_count);
        std::vector<LoadDesc> list;
        list.reserve((size_t)cfg_.block_count * 7 + 4);
        list.push_back({"v.patch_embd.weight", &wcache_.patch_embd, H, 3 * ps * ps});
        for (int bi = 0; bi < cfg_.block_count; ++bi) {
            const std::string bp = "v.blk." + std::to_string(bi);
            BlockMats& bm = wcache_.blocks[(size_t)bi];
            list.push_back({bp + ".attn_q.weight",   &bm.wq,    H, H});
            list.push_back({bp + ".attn_k.weight",   &bm.wk,    H, H});
            list.push_back({bp + ".attn_v.weight",   &bm.wv,    H, H});
            list.push_back({bp + ".attn_out.weight", &bm.wo,    H, H});
            list.push_back({bp + ".ffn_gate.weight", &bm.wgate, F, H});
            list.push_back({bp + ".ffn_up.weight",   &bm.wup,   F, H});
            list.push_back({bp + ".ffn_down.weight", &bm.wdown, H, F});
        }
        list.push_back({"mm.patch_merger.weight", &wcache_.patch_merger, H, sm * sm * H});
        list.push_back({"mm.1.weight", &wcache_.mm1, P, H});
        list.push_back({"mm.2.weight", &wcache_.mm2, P, P});

        size_t total = 0;
        for (auto& d : list) {
            d.dst->off_elems = total;
            d.dst->out_d = d.out_d;
            d.dst->in_d = d.in_d;
            d.dst->scale = 1.0f;
            const size_t n = (size_t)d.out_d * (size_t)d.in_d;
            total += (n + 127u) & ~size_t(127); // 256-byte aligned
        }

        const size_t total_bytes = total * sizeof(uint16_t);
        const char* pin_env = std::getenv("STRATA_NC_MMPROJ_PINNED");
        const bool try_pinned = !(pin_env && pin_env[0] == '0');
        uint16_t* slab = nullptr;
        bool is_pinned = false;
        if (try_pinned) {
            cudaSetDevice(cuda_dev_);
            void* p = nullptr;
            if (cudaHostAlloc(&p, total_bytes, cudaHostAllocPortable) == cudaSuccess) {
                slab = reinterpret_cast<uint16_t*>(p);
                is_pinned = true;
            } else {
                cudaGetLastError();
            }
        }
        if (!slab) {
            try {
                wcache_.pageable_fallback.resize(total);
                slab = wcache_.pageable_fallback.data();
            } catch (...) {
                err = "mmproj host weight cache allocation failed";
                return false;
            }
        }

        const int n_thr = std::max(1, std::min<int>(8, (int)std::thread::hardware_concurrency()));
        auto convert_bf16_to_fp16_inplace = [&](uint16_t* buf, size_t n, float& out_scale) {
            std::vector<float> t_max((size_t)n_thr, 0.0f);
            auto run_max = [&](int tid) {
                const size_t i0 = (n * (size_t)tid) / (size_t)n_thr;
                const size_t i1 = (n * (size_t)(tid + 1)) / (size_t)n_thr;
                float mx = 0.0f;
                for (size_t i = i0; i < i1; ++i) {
                    const float v = std::fabs(nc_dq::bf16_to_f32(buf[i]));
                    if (v > mx) mx = v;
                }
                t_max[(size_t)tid] = mx;
            };
            if (n >= 262144 && n_thr > 1) {
                std::vector<std::thread> th;
                th.reserve((size_t)n_thr);
                for (int t = 0; t < n_thr; ++t) th.emplace_back(run_max, t);
                for (auto& x : th) x.join();
            } else {
                run_max(0);
            }
            float amax = 0.0f;
            for (float m : t_max) if (m > amax) amax = m;
            const bool need_scale = (amax > 32768.0f);
            out_scale = need_scale ? (amax / 16384.0f) : 1.0f;
            const float inv_s = need_scale ? (1.0f / out_scale) : 1.0f;
            auto run_cv = [&](int tid) {
                const size_t i0 = (n * (size_t)tid) / (size_t)n_thr;
                const size_t i1 = (n * (size_t)(tid + 1)) / (size_t)n_thr;
                if (need_scale) {
                    for (size_t i = i0; i < i1; ++i) buf[i] = nc_f32_to_fp16_rn(nc_dq::bf16_to_f32(buf[i]) * inv_s);
                } else {
                    for (size_t i = i0; i < i1; ++i) buf[i] = nc_f32_to_fp16_rn(nc_dq::bf16_to_f32(buf[i]));
                }
            };
            if (n >= 262144 && n_thr > 1) {
                std::vector<std::thread> th;
                th.reserve((size_t)n_thr);
                for (int t = 0; t < n_thr; ++t) th.emplace_back(run_cv, t);
                for (auto& x : th) x.join();
            } else {
                run_cv(0);
            }
        };

        std::vector<float> tmp_f32;
        for (const auto& d : list) {
            const auto* ti = gguf_.find(d.name);
            if (!ti) {
                if (is_pinned) cudaFreeHost(slab);
                wcache_.pageable_fallback.clear();
                err = "mmproj missing tensor: " + d.name;
                return false;
            }
            const size_t n = (size_t)d.out_d * (size_t)d.in_d;
            uint16_t* dst = slab + d.dst->off_elems;
            if (ti->qtype == NcQuantType::BF16 && ti->nbytes == n * 2u) {
                if (!gguf_.read_tensor(d.name, dst, n * 2u, err)) {
                    if (is_pinned) cudaFreeHost(slab);
                    wcache_.pageable_fallback.clear();
                    return false;
                }
                if (use_fp16) convert_bf16_to_fp16_inplace(dst, n, d.dst->scale);
            } else if (ti->qtype == NcQuantType::F16 && ti->nbytes == n * 2u) {
                if (!gguf_.read_tensor(d.name, dst, n * 2u, err)) {
                    if (is_pinned) cudaFreeHost(slab);
                    wcache_.pageable_fallback.clear();
                    return false;
                }
                if (!use_fp16) {
                    for (size_t i = 0; i < n; ++i) dst[i] = nc_dq::f32_to_bf16_rn(nc_dq::fp16_to_f32(dst[i]));
                }
            } else {
                if (!gguf_.read_tensor_f32(d.name, tmp_f32, err)) {
                    if (is_pinned) cudaFreeHost(slab);
                    wcache_.pageable_fallback.clear();
                    return false;
                }
                if (tmp_f32.size() != n) {
                    if (is_pinned) cudaFreeHost(slab);
                    wcache_.pageable_fallback.clear();
                    err = "mmproj linear dim mismatch for " + d.name;
                    return false;
                }
                if (use_fp16) {
                    float amax = 0.0f;
                    for (size_t i = 0; i < n; ++i) {
                        const float v = std::fabs(tmp_f32[i]);
                        if (v > amax) amax = v;
                    }
                    const bool need_scale = (amax > 32768.0f);
                    d.dst->scale = need_scale ? (amax / 16384.0f) : 1.0f;
                    const float inv_s = need_scale ? (1.0f / d.dst->scale) : 1.0f;
                    for (size_t i = 0; i < n; ++i) dst[i] = nc_f32_to_fp16_rn(tmp_f32[i] * inv_s);
                } else {
                    for (size_t i = 0; i < n; ++i) dst[i] = nc_dq::f32_to_bf16_rn(tmp_f32[i]);
                }
            }
        }

        wcache_.host_ptr = slab;
        wcache_.pinned = is_pinned;
        wcache_.total_elems = total;
        wcache_.use_fp16 = use_fp16;
        wcache_.ready = true;
        const double load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[mmproj] cached %.2f GiB %s vision weights in %.1f ms (%s host RAM)\n",
                     (double)total_bytes / (1024.0 * 1024.0 * 1024.0),
                     use_fp16 ? "FP16" : "BF16", load_ms, is_pinned ? "pinned" : "pageable");
        return true;
    }

    // Full-GPU FP16/BF16 Tensor-Core Pixtral vision encoder with overlapped double-buffered H2D weight streaming,
    // zero-extra-VRAM F-split FFN, tiled attention (<24 MiB scores), and zero mid-pass CPU roundtrips.
    bool encode_rgb_gpu(const uint8_t* rgb, int src_w, int src_h,
                        std::vector<uint16_t>& out_bf16, int& out_tokens, std::string& err) const {
        const auto t_start = std::chrono::steady_clock::now();
        const bool use_fp16 = !nc_device_has_bf16_tc(cuda_dev_);
        if (!ensure_weight_cache(use_fp16, err)) return false;

        const int ps = cfg_.patch_size;
        const int sm = cfg_.spatial_merge_size;
        const int unit = ps * sm;
        const double ratio = std::max(1.0, (double)std::max(src_w, src_h) / (double)cfg_.image_size);
        auto align_up = [&](int n) {
            int v = std::max(1, (int)std::nearbyint((double)n / ratio));
            return (v + unit - 1) / unit * unit;
        };
        const int dst_w = align_up(src_w), dst_h = align_up(src_h);
        const int nh = dst_h / ps;
        const int nw = dst_w / ps;
        const int N = nh * nw;
        const int H = cfg_.hidden_size;
        const int F = cfg_.ffn_size;
        const int n_heads = cfg_.head_count;
        const int hd = H / n_heads;
        const int mh = nh / sm;
        const int mw = nw / sm;
        const int M = mh * mw;
        const int Pdim = cfg_.projection_dim;
        const int patch_elems = 3 * ps * ps;

        // 1. Separable 2-pass bicubic resize + normalize + direct im2col into 16-bit patches [N, 3*ps*ps]
        const auto TX = build_bicubic_taps(src_w, dst_w);
        const auto TY = build_bicubic_taps(src_h, dst_h);
        std::vector<float> hpass((size_t)src_h * (size_t)dst_w * 3u);
        const int n_prep_thr = std::max(1, std::min<int>(8, (int)std::thread::hardware_concurrency()));
        auto run_hpass = [&](int tid) {
            const int y0 = (src_h * tid) / n_prep_thr;
            const int y1 = (src_h * (tid + 1)) / n_prep_thr;
            for (int y = y0; y < y1; ++y) {
                const uint8_t* src_row = rgb + (size_t)y * (size_t)src_w * 3u;
                float* dst_row = hpass.data() + (size_t)y * (size_t)dst_w * 3u;
                for (int x = 0; x < dst_w; ++x) {
                    const Tap& tx = TX[(size_t)x];
                    const uint8_t* p0 = src_row + (size_t)tx.p[0] * 3u;
                    const uint8_t* p1 = src_row + (size_t)tx.p[1] * 3u;
                    const uint8_t* p2 = src_row + (size_t)tx.p[2] * 3u;
                    const uint8_t* p3 = src_row + (size_t)tx.p[3] * 3u;
                    const float w0 = tx.w[0], w1 = tx.w[1], w2 = tx.w[2], w3 = tx.w[3];
                    dst_row[(size_t)x * 3u + 0] = p0[0] * w0 + p1[0] * w1 + p2[0] * w2 + p3[0] * w3;
                    dst_row[(size_t)x * 3u + 1] = p0[1] * w0 + p1[1] * w1 + p2[1] * w2 + p3[1] * w3;
                    dst_row[(size_t)x * 3u + 2] = p0[2] * w0 + p1[2] * w1 + p2[2] * w2 + p3[2] * w3;
                }
            }
        };
        if (src_h >= 64 && n_prep_thr > 1) {
            std::vector<std::thread> th;
            th.reserve((size_t)n_prep_thr);
            for (int t = 0; t < n_prep_thr; ++t) th.emplace_back(run_hpass, t);
            for (auto& x : th) x.join();
        } else {
            run_hpass(0);
        }

        std::vector<uint16_t> h_patches((size_t)N * (size_t)patch_elems);
        const float inv255 = 1.0f / 255.0f;
        const float inv_std[3] = {1.0f / cfg_.image_std[0], 1.0f / cfg_.image_std[1], 1.0f / cfg_.image_std[2]};
        auto run_vpass = [&](int tid) {
            const int py0 = (nh * tid) / n_prep_thr;
            const int py1 = (nh * (tid + 1)) / n_prep_thr;
            for (int py = py0; py < py1; ++py) {
                for (int ky = 0; ky < ps; ++ky) {
                    const int dy = py * ps + ky;
                    const Tap& ty = TY[(size_t)dy];
                    const float* r0 = hpass.data() + (size_t)ty.p[0] * (size_t)dst_w * 3u;
                    const float* r1 = hpass.data() + (size_t)ty.p[1] * (size_t)dst_w * 3u;
                    const float* r2 = hpass.data() + (size_t)ty.p[2] * (size_t)dst_w * 3u;
                    const float* r3 = hpass.data() + (size_t)ty.p[3] * (size_t)dst_w * 3u;
                    const float w0 = ty.w[0], w1 = ty.w[1], w2 = ty.w[2], w3 = ty.w[3];
                    for (int px = 0; px < nw; ++px) {
                        uint16_t* pdst = h_patches.data() + (size_t)(py * nw + px) * (size_t)patch_elems;
                        for (int kx = 0; kx < ps; ++kx) {
                            const size_t x3 = (size_t)(px * ps + kx) * 3u;
                            for (int c = 0; c < 3; ++c) {
                                const float v = r0[x3 + c] * w0 + r1[x3 + c] * w1 + r2[x3 + c] * w2 + r3[x3 + c] * w3;
                                const float norm_v = (v * inv255 - cfg_.image_mean[c]) * inv_std[c];
                                const size_t dst_off = (size_t)(c * ps * ps + ky * ps + kx);
                                pdst[dst_off] = use_fp16 ? nc_f32_to_fp16_rn(norm_v) : nc_dq::f32_to_bf16_rn(norm_v);
                            }
                        }
                    }
                }
            }
        };
        if (nh >= 8 && n_prep_thr > 1) {
            std::vector<std::thread> th;
            th.reserve((size_t)n_prep_thr);
            for (int t = 0; t < n_prep_thr; ++t) th.emplace_back(run_vpass, t);
            for (auto& x : th) x.join();
        } else {
            run_vpass(0);
        }
        hpass.clear();
        hpass.shrink_to_fit();

        // 2. Setup CUDA handles (borrow engine's cublas/streams when attached, avoiding cublasCreate OOM/latency)
        if (cudaSetDevice(cuda_dev_) != cudaSuccess) {
            err = "mmproj cudaSetDevice failed";
            return false;
        }
        cublasHandle_t cublas = ext_cublas_;
        cudaStream_t cstream = ext_stream_;
        cudaStream_t xstream = ext_copy_stream_;
        bool owns_cublas = false, owns_cstream = false, owns_xstream = false;
        if (!cstream) {
            if (cudaStreamCreateWithFlags(&cstream, cudaStreamNonBlocking) != cudaSuccess) {
                err = "mmproj cudaStreamCreate failed";
                return false;
            }
            owns_cstream = true;
        }
        if (!xstream) {
            if (cudaStreamCreateWithFlags(&xstream, cudaStreamNonBlocking) != cudaSuccess) {
                if (owns_cstream) cudaStreamDestroy(cstream);
                err = "mmproj copy stream create failed";
                return false;
            }
            owns_xstream = true;
        }
        if (!cublas) {
            if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
                if (owns_xstream) cudaStreamDestroy(xstream);
                if (owns_cstream) cudaStreamDestroy(cstream);
                err = "mmproj cublasCreate failed";
                return false;
            }
            cublasSetStream(cublas, cstream);
            owns_cublas = true;
        }

        // 3. Plan single contiguous temporary GPU arena sized dynamically to available VRAM
        auto align256 = [](size_t b) noexcept -> size_t { return (b + 255u) & ~size_t(255); };
        const size_t slot_elems = std::max({
            (size_t)H * (size_t)H,
            (size_t)F * (size_t)H,
            (size_t)H * (size_t)patch_elems,
            (size_t)Pdim * (size_t)H,
            (size_t)Pdim * (size_t)Pdim
        });
        const size_t slot_bytes = align256(slot_elems * 2u);
        const size_t merger_bytes = align256((size_t)H * (size_t)(sm * sm * H) * 2u);

        int k_splits = std::max(1, (2 * F + 3 * H - 1) / (3 * H));
        int f_chunk = ((F + k_splits - 1) / k_splits + 15) & ~15;
        while (k_splits > 1 && 2 * f_chunk > 3 * H) {
            k_splits++;
            f_chunk = ((F + k_splits - 1) / k_splits + 15) & ~15;
        }
        if (f_chunk > F) f_chunk = F;

        const size_t nh_bytes = align256((size_t)N * (size_t)H * 2u);
        const size_t hnorm_bytes = align256(std::max((size_t)N * (size_t)H, (size_t)M * (size_t)Pdim) * 2u);
        const size_t p1_bytes = align256((size_t)M * (size_t)Pdim * 2u);
        const size_t p2_f32_bytes = align256((size_t)M * (size_t)Pdim * 4u);
        const size_t qkv_elems = std::max({
            (size_t)3 * (size_t)N * (size_t)H,
            (size_t)N * (size_t)(f_chunk + std::max(f_chunk, H)),
            (size_t)N * (size_t)patch_elems
        });
        const size_t d_g_bytes = align256((size_t)N * (size_t)f_chunk * 2u);
        const size_t qkv_bytes = align256(std::max({
            qkv_elems * 2u,
            p1_bytes + p2_f32_bytes,
            d_g_bytes + align256(std::max((size_t)N * (size_t)f_chunk * 2u, (size_t)H * 4u)),
            (size_t)N * (size_t)H * 4u
        }));
        const size_t norms_floats = (size_t)(2 + 2 * cfg_.block_count) * (size_t)H;
        const int qtr = hd / 4;
        const size_t norms_bytes = align256((norms_floats + (size_t)(2 * qtr) + 4u) * sizeof(float));

        auto plan_layout = [&](bool dbl_buf, size_t score_budget, size_t& out_w_bytes, int& out_bq, int& out_hc, size_t& out_total) {
            out_w_bytes = dbl_buf ? std::max(2u * slot_bytes, merger_bytes) : std::max(slot_bytes, merger_bytes);
            int bq = std::min(N, 256);
            if ((size_t)bq * (size_t)N * 6u > score_budget) {
                bq = std::max(32, (int)(score_budget / std::max<size_t>(1u, (size_t)N * 6u)));
            }
            int hc = std::max(1, std::min(n_heads, (int)(score_budget / std::max<size_t>(1u, (size_t)bq * (size_t)N * 6u))));
            out_bq = bq;
            out_hc = hc;
            const size_t s_bytes = align256((size_t)hc * (size_t)bq * (size_t)N * 4u);
            const size_t p_bytes = align256((size_t)hc * (size_t)bq * (size_t)N * 2u);
            out_total = out_w_bytes + nh_bytes + hnorm_bytes + qkv_bytes + s_bytes + p_bytes + norms_bytes;
        };

        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);
        bool use_double_buf = wcache_.pinned;
        size_t w_slab_bytes = 0, arena_bytes = 0;
        int bq = 256, hc = 1;
        plan_layout(use_double_buf, 24ULL << 20, w_slab_bytes, bq, hc, arena_bytes);
        if (free_b > 0 && arena_bytes + (24ULL << 20) > free_b) {
            plan_layout(use_double_buf, 12ULL << 20, w_slab_bytes, bq, hc, arena_bytes);
        }
        if (free_b > 0 && arena_bytes + (16ULL << 20) > free_b) {
            use_double_buf = false;
            plan_layout(false, 8ULL << 20, w_slab_bytes, bq, hc, arena_bytes);
        }
        if (reclaim_vram_ && arena_bytes + (16ULL << 20) > free_b) {
            reclaim_vram_(arena_bytes + (32ULL << 20));
            cudaMemGetInfo(&free_b, &tot_b);
        }

        uint8_t* d_arena = nullptr;
        cudaError_t ce = cudaMalloc(&d_arena, arena_bytes);
        if (ce != cudaSuccess && use_double_buf) {
            cudaGetLastError();
            use_double_buf = false;
            plan_layout(false, 8ULL << 20, w_slab_bytes, bq, hc, arena_bytes);
            if (reclaim_vram_) {
                reclaim_vram_(arena_bytes + (32ULL << 20));
                cudaMemGetInfo(&free_b, &tot_b);
            }
            ce = cudaMalloc(&d_arena, arena_bytes);
        }
        if (ce != cudaSuccess && reclaim_vram_) {
            cudaGetLastError();
            reclaim_vram_(arena_bytes + (48ULL << 20));
            cudaMemGetInfo(&free_b, &tot_b);
            ce = cudaMalloc(&d_arena, arena_bytes);
        }
        if (ce != cudaSuccess) {
            if (owns_cublas) cublasDestroy(cublas);
            if (owns_xstream) cudaStreamDestroy(xstream);
            if (owns_cstream) cudaStreamDestroy(cstream);
            err = "mmproj temporary CUDA alloc failed (need " +
                  std::to_string(arena_bytes >> 20) + " MiB, free " + std::to_string(free_b >> 20) + " MiB)";
            return false;
        }

        size_t off = 0;
        auto take = [&](size_t b) -> uint8_t* {
            uint8_t* p = d_arena + off;
            off += align256(b);
            return p;
        };
        uint8_t* d_w_slab = take(w_slab_bytes);
        uint8_t* d_w[2] = {d_w_slab, use_double_buf ? (d_w_slab + slot_bytes) : d_w_slab};
        __nv_bfloat16* d_x = reinterpret_cast<__nv_bfloat16*>(take(nh_bytes));
        uint16_t* d_hnorm = reinterpret_cast<uint16_t*>(take(hnorm_bytes));
        uint16_t* d_qkv = reinterpret_cast<uint16_t*>(take(qkv_bytes));
        float* d_S = reinterpret_cast<float*>(take((size_t)hc * (size_t)bq * (size_t)N * 4u));
        uint16_t* d_P = reinterpret_cast<uint16_t*>(take((size_t)hc * (size_t)bq * (size_t)N * 2u));
        float* d_norms_base = reinterpret_cast<float*>(take(norms_bytes));

        // Pack & upload all F32 norm vectors + 2D RoPE inverse frequencies in one H2D transfer (~500 KiB)
        std::vector<float> h_norms(norms_floats + (size_t)(2 * qtr));
        size_t np = 0;
        auto pack_norm = [&](const std::vector<float>& v) -> float* {
            float* dev_p = d_norms_base + np;
            std::memcpy(h_norms.data() + np, v.data(), v.size() * sizeof(float));
            np += v.size();
            return dev_p;
        };
        float* d_pre_ln = pack_norm(pre_ln_);
        std::vector<float*> d_ln1((size_t)cfg_.block_count), d_ln2((size_t)cfg_.block_count);
        for (int bi = 0; bi < cfg_.block_count; ++bi) {
            d_ln1[(size_t)bi] = pack_norm(ln1_[(size_t)bi]);
            d_ln2[(size_t)bi] = pack_norm(ln2_[(size_t)bi]);
        }
        float* d_mm_in_norm = pack_norm(mm_input_norm_);
        float* d_inv_h = d_norms_base + np;
        float* d_inv_w = d_inv_h + qtr;
        uint32_t* d_amax_u32 = reinterpret_cast<uint32_t*>(d_inv_w + qtr);
        float* d_sw_scale = reinterpret_cast<float*>(d_amax_u32 + 1);
        for (int i = 0; i < qtr; ++i) {
            h_norms[np + (size_t)i] = 1.0f / std::pow(cfg_.rope_freq_base, (4.0f * i) / (float)hd);
            h_norms[np + (size_t)qtr + (size_t)i] = 1.0f / std::pow(cfg_.rope_freq_base, (4.0f * i + 2.0f) / (float)hd);
        }
        cudaMemcpyAsync(d_norms_base, h_norms.data(), h_norms.size() * sizeof(float), cudaMemcpyHostToDevice, cstream);

        cudaEvent_t ev_copy_done[2] = {nullptr, nullptr};
        cudaEvent_t ev_comp_done[2] = {nullptr, nullptr};
        if (use_double_buf) {
            for (int i = 0; i < 2; ++i) {
                cudaEventCreateWithFlags(&ev_copy_done[i], cudaEventDisableTiming);
                cudaEventCreateWithFlags(&ev_comp_done[i], cudaEventDisableTiming);
                cudaEventRecord(ev_copy_done[i], xstream);
                cudaEventRecord(ev_comp_done[i], cstream);
            }
        }

        const cudaDataType_t dt = use_fp16 ? CUDA_R_16F : CUDA_R_16BF;
        const cublasGemmAlgo_t algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;

        auto stage_slice = [&](int slot, const CachedMat& m, int row_off, int row_cnt) {
            const uint16_t* src = wcache_.host_ptr + m.off_elems + (size_t)row_off * (size_t)m.in_d;
            const size_t bytes = (size_t)row_cnt * (size_t)m.in_d * 2u;
            if (use_double_buf) {
                cudaStreamWaitEvent(xstream, ev_comp_done[slot], 0);
                cudaMemcpyAsync(d_w[slot], src, bytes, cudaMemcpyHostToDevice, xstream);
                cudaEventRecord(ev_copy_done[slot], xstream);
            } else {
                cudaMemcpyAsync(d_w[0], src, bytes, cudaMemcpyHostToDevice, cstream);
            }
        };
        auto stage_mat = [&](int slot, const CachedMat& m) { stage_slice(slot, m, 0, m.out_d); };
        auto wait_w = [&](int slot) {
            if (use_double_buf) cudaStreamWaitEvent(cstream, ev_copy_done[slot], 0);
        };
        auto done_w = [&](int slot) {
            if (use_double_buf) cudaEventRecord(ev_comp_done[slot], cstream);
        };
        auto wptr = [&](int slot) -> const void* { return use_double_buf ? d_w[slot] : d_w[0]; };

        bool ok = true;
        auto gemm_tn = [&](const void* W, int out_d, int rows, int in_d, int lda_w,
                           const void* X, int ldx, void* Y, cudaDataType_t y_dt, float alpha) -> bool {
            const float beta = 0.0f;
            cublasStatus_t st = cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                                             out_d, rows, in_d, &alpha,
                                             W, dt, lda_w,
                                             X, dt, ldx, &beta,
                                             Y, y_dt, out_d,
                                             CUBLAS_COMPUTE_32F, algo);
            if (st != CUBLAS_STATUS_SUCCESS) {
                err = "mmproj cublasGemmEx failed (status=" + std::to_string((int)st) + ")";
                return false;
            }
            return true;
        };

        // 4. Patch embedding conv2d via GEMM + pre_ln -> BF16 residual stream d_x
        cudaMemcpyAsync(d_qkv, h_patches.data(), h_patches.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, cstream);
        stage_mat(0, wcache_.patch_embd);
        wait_w(0);
        ok = gemm_tn(wptr(0), H, N, patch_elems, patch_elems, d_qkv, patch_elems, d_hnorm, dt, wcache_.patch_embd.scale);
        done_w(0);
        if (ok) {
            nc_mmproj_rmsnorm(d_hnorm, use_fp16, d_pre_ln, d_x, /*y_is_fp16=*/false, N, H, cfg_.norm_eps, cstream);
        }

        // 5. 30 Pixtral Transformer blocks (all on GPU, double-buffered async weight H2D overlapped with TC compute)
        uint16_t* d_q = d_qkv;
        uint16_t* d_k = d_qkv + (size_t)N * (size_t)H;
        uint16_t* d_v = d_qkv + (size_t)2 * (size_t)N * (size_t)H;
        uint16_t* d_g = d_qkv;
        uint16_t* d_u = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(d_qkv) + d_g_bytes);
        float* d_u_f32 = reinterpret_cast<float*>(d_u);
        const int ff_out_row_cap = std::max(1, (int)((qkv_bytes - d_g_bytes) / ((size_t)H * 4u)));
        const float inv_sqrt_d = 1.0f / std::sqrt((float)hd);

        if (ok && cfg_.block_count > 0 && use_double_buf) {
            stage_mat(0, wcache_.blocks[0].wq);
        }
        for (int bi = 0; bi < cfg_.block_count && ok; ++bi) {
            const BlockMats& bm = wcache_.blocks[(size_t)bi];
            const int s0 = use_double_buf ? (bi & 1) : 0;
            const int s1 = use_double_buf ? (1 - s0) : 0;

            nc_mmproj_rmsnorm(d_x, /*x_is_fp16=*/false, d_ln1[(size_t)bi], d_hnorm, use_fp16, N, H, cfg_.norm_eps, cstream);

            if (use_double_buf) stage_mat(s1, bm.wk);
            else stage_mat(0, bm.wq);
            wait_w(s0);
            ok = gemm_tn(wptr(s0), H, N, H, H, d_hnorm, H, d_q, dt, bm.wq.scale);
            done_w(s0);
            if (!ok) break;

            if (use_double_buf) stage_mat(s0, bm.wv);
            else stage_mat(0, bm.wk);
            wait_w(s1);
            ok = gemm_tn(wptr(s1), H, N, H, H, d_hnorm, H, d_k, dt, bm.wk.scale);
            done_w(s1);
            if (!ok) break;

            if (use_double_buf) stage_mat(s1, bm.wo);
            else stage_mat(0, bm.wv);
            wait_w(s0);
            ok = gemm_tn(wptr(s0), H, N, H, H, d_hnorm, H, d_v, dt, bm.wv.scale);
            done_w(s0);
            if (!ok) break;

            nc_mmproj_rope_2d_inplace(d_q, use_fp16, N, nw, n_heads, hd, d_inv_h, d_inv_w, cstream);
            nc_mmproj_rope_2d_inplace(d_k, use_fp16, N, nw, n_heads, hd, d_inv_h, d_inv_w, cstream);

            // Tiled bidirectional multi-head attention directly on [N, H] layout (zero transposes, <=24 MiB scores)
            const float one = 1.0f, zero = 0.0f;
            for (int h0 = 0; h0 < n_heads && ok; h0 += hc) {
                const int hcnt = std::min(hc, n_heads - h0);
                for (int q0 = 0; q0 < N && ok; q0 += bq) {
                    const int qcnt = std::min(bq, N - q0);
                    const long long stride_sp = (long long)qcnt * (long long)N;
                    cublasStatus_t st1 = cublasGemmStridedBatchedEx(
                        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                        N, qcnt, hd, &one,
                        d_k + (size_t)h0 * (size_t)hd, dt, H, (long long)hd,
                        d_q + (size_t)q0 * (size_t)H + (size_t)h0 * (size_t)hd, dt, H, (long long)hd, &zero,
                        d_S, CUDA_R_32F, N, stride_sp,
                        hcnt, CUBLAS_COMPUTE_32F, algo);
                    if (st1 != CUBLAS_STATUS_SUCCESS) {
                        err = "mmproj attention QK GEMM failed";
                        ok = false;
                        break;
                    }
                    nc_mmproj_softmax_f32_to_t16(d_S, d_P, use_fp16, hcnt * qcnt, N, inv_sqrt_d, cstream);
                    cublasStatus_t st2 = cublasGemmStridedBatchedEx(
                        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
                        hd, qcnt, N, &one,
                        d_v + (size_t)h0 * (size_t)hd, dt, H, (long long)hd,
                        d_P, dt, N, stride_sp, &zero,
                        d_hnorm + (size_t)q0 * (size_t)H + (size_t)h0 * (size_t)hd, dt, H, (long long)hd,
                        hcnt, CUBLAS_COMPUTE_32F, algo);
                    if (st2 != CUBLAS_STATUS_SUCCESS) {
                        err = "mmproj attention PV GEMM failed";
                        ok = false;
                        break;
                    }
                }
            }
            if (!ok) break;

            // Attention output projection directly to FP32 in dead d_q+d_k (overflow-proof) + prefetch first FFN gate slice
            const int f_len0 = std::min(f_chunk, F);
            if (use_double_buf) stage_slice(s0, bm.wgate, 0, f_len0);
            else stage_mat(0, bm.wo);
            wait_w(s1);
            ok = gemm_tn(wptr(s1), H, N, H, H, d_hnorm, H, d_q, CUDA_R_32F, bm.wo.scale);
            done_w(s1);
            if (!ok) break;

            nc_mmproj_add_f32_scaled_to_bf16(d_x, reinterpret_cast<const float*>(d_q), nullptr, (size_t)N * (size_t)H, cstream);
            nc_mmproj_rmsnorm(d_x, /*x_is_fp16=*/false, d_ln2[(size_t)bi], d_hnorm, use_fp16, N, H, cfg_.norm_eps, cstream);

            // F-split SwiGLU FFN with dynamic GPU autoscaling + FP32 W_down residual output (zero FP16 overflow in deep layers!)
            if (use_double_buf) stage_slice(s1, bm.wup, 0, f_len0);
            else stage_slice(0, bm.wgate, 0, f_len0);
            wait_w(s0);
            ok = gemm_tn(wptr(s0), f_len0, N, H, H, d_hnorm, H, d_g, dt, bm.wgate.scale);
            done_w(s0);
            if (!ok) break;

            if (use_double_buf) stage_mat(s0, bm.wdown);
            else stage_slice(0, bm.wup, 0, f_len0);
            wait_w(s1);
            ok = gemm_tn(wptr(s1), f_len0, N, H, H, d_hnorm, H, d_u, dt, bm.wup.scale);
            done_w(s1);
            if (!ok) break;

            nc_mmproj_swiglu_autoscaled(d_g, d_u, use_fp16, d_amax_u32, d_sw_scale, (size_t)N * (size_t)f_len0, cstream);
            if (use_double_buf) {
                wait_w(s0);
            } else {
                stage_mat(0, bm.wdown);
            }

            for (int sp = 0; sp < k_splits && ok; ++sp) {
                const int f_off = sp * f_chunk;
                const int f_len = std::min(f_chunk, F - f_off);
                if (sp > 0) {
                    if (!use_double_buf) stage_slice(0, bm.wgate, f_off, f_len);
                    wait_w(s1);
                    ok = gemm_tn(wptr(s1), f_len, N, H, H, d_hnorm, H, d_g, dt, bm.wgate.scale);
                    done_w(s1);
                    if (!ok) break;

                    stage_slice(s1, bm.wup, f_off, f_len);
                    wait_w(s1);
                    ok = gemm_tn(wptr(s1), f_len, N, H, H, d_hnorm, H, d_u, dt, bm.wup.scale);
                    done_w(s1);
                    if (!ok) break;

                    nc_mmproj_swiglu_autoscaled(d_g, d_u, use_fp16, d_amax_u32, d_sw_scale, (size_t)N * (size_t)f_len, cstream);
                    if (!use_double_buf) stage_mat(0, bm.wdown);
                }

                // Overlap next gate slice (or next block's wq) H2D into s1 while W_down runs from s0
                if (use_double_buf) {
                    if (sp + 1 < k_splits) {
                        const int nf_off = (sp + 1) * f_chunk;
                        stage_slice(s1, bm.wgate, nf_off, std::min(f_chunk, F - nf_off));
                    } else if (bi + 1 < cfg_.block_count) {
                        stage_mat(s1, wcache_.blocks[(size_t)(bi + 1)].wq);
                    }
                }

                // Slice columns [f_off, f_off + f_len) of row-major W_down [H, F] using lda = F; output FP32 tiled into d_u
                const uint16_t* wdown_slice = reinterpret_cast<const uint16_t*>(wptr(s0)) + f_off;
                for (int r0 = 0; r0 < N && ok; r0 += ff_out_row_cap) {
                    const int rcnt = std::min(ff_out_row_cap, N - r0);
                    ok = gemm_tn(wdown_slice, H, rcnt, f_len, F,
                                 d_g + (size_t)r0 * (size_t)f_len, f_len, d_u_f32, CUDA_R_32F, bm.wdown.scale);
                    if (!ok) break;
                    nc_mmproj_add_f32_scaled_to_bf16(d_x + (size_t)r0 * (size_t)H, d_u_f32, d_sw_scale,
                                                     (size_t)rcnt * (size_t)H, cstream);
                }
            }
            if (use_double_buf) done_w(s0);
        }

        // 6. Post-norm -> 2x2 unfold -> patch_merger -> mm.1 -> exact GELU -> mm.2 (FP32 -> BF16) -> D2H
        if (ok) {
            if (use_double_buf) {
                cudaStreamWaitEvent(cstream, ev_copy_done[0], 0);
                cudaStreamWaitEvent(cstream, ev_copy_done[1], 0);
            }
            nc_mmproj_rmsnorm(d_x, /*x_is_fp16=*/false, d_mm_in_norm, d_hnorm, use_fp16, N, H, cfg_.norm_eps, cstream);
            // d_qkv receives unfolded [M, sm*sm*H] (exact same element count N*H)
            nc_mmproj_unfold_2d(d_hnorm, use_fp16, d_qkv, nh, nw, sm, H, cstream);

            // Load mm.patch_merger.weight [H, sm*sm*H] into full d_w_slab (guaranteed >= merger_bytes)
            const int merge_in_dim = sm * sm * H;
            cudaMemcpyAsync(d_w_slab, wcache_.host_ptr + wcache_.patch_merger.off_elems,
                            (size_t)H * (size_t)merge_in_dim * 2u, cudaMemcpyHostToDevice, cstream);
            ok = gemm_tn(d_w_slab, H, M, merge_in_dim, merge_in_dim, d_qkv, merge_in_dim, d_hnorm, dt, wcache_.patch_merger.scale);

            uint16_t* d_p1 = d_qkv;
            float* d_p2_f32 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_qkv) + p1_bytes);
            if (ok) {
                cudaMemcpyAsync(d_w_slab, wcache_.host_ptr + wcache_.mm1.off_elems,
                                (size_t)Pdim * (size_t)H * 2u, cudaMemcpyHostToDevice, cstream);
                ok = gemm_tn(d_w_slab, Pdim, M, H, H, d_hnorm, H, d_p1, dt, wcache_.mm1.scale);
            }
            if (ok) {
                nc_mmproj_gelu_exact_inplace(d_p1, use_fp16, (size_t)M * (size_t)Pdim, cstream);
                cudaMemcpyAsync(d_w_slab, wcache_.host_ptr + wcache_.mm2.off_elems,
                                (size_t)Pdim * (size_t)Pdim * 2u, cudaMemcpyHostToDevice, cstream);
                ok = gemm_tn(d_w_slab, Pdim, M, Pdim, Pdim, d_p1, Pdim, d_p2_f32, CUDA_R_32F, wcache_.mm2.scale);
            }
            if (ok) {
                __nv_bfloat16* d_p2_bf16 = reinterpret_cast<__nv_bfloat16*>(d_hnorm);
                nc_mmproj_f32_to_bf16(d_p2_f32, d_p2_bf16, (size_t)M * (size_t)Pdim, cstream);
                std::vector<uint16_t> h_p2_bf16((size_t)M * (size_t)Pdim);
                cudaMemcpyAsync(h_p2_bf16.data(), d_p2_bf16, h_p2_bf16.size() * 2u, cudaMemcpyDeviceToHost, cstream);
                if (cudaStreamSynchronize(cstream) != cudaSuccess) {
                    err = "mmproj CUDA execution failed";
                    ok = false;
                } else {
                    const bool has_brk = !img_break_.empty() && (int)img_break_.size() == Pdim;
                    out_tokens = has_brk ? (mh * mw + std::max(0, mh - 1)) : M;
                    out_bf16.resize((size_t)out_tokens * (size_t)Pdim);
                    std::vector<uint16_t> brk_bf16;
                    if (has_brk) {
                        brk_bf16.resize((size_t)Pdim);
                        for (int d = 0; d < Pdim; ++d) brk_bf16[(size_t)d] = nc_dq::f32_to_bf16_rn(img_break_[(size_t)d]);
                    }
                    size_t wpos = 0;
                    for (int my = 0; my < mh; ++my) {
                        const size_t row_elems = (size_t)mw * (size_t)Pdim;
                        std::memcpy(out_bf16.data() + wpos,
                                    h_p2_bf16.data() + (size_t)my * row_elems,
                                    row_elems * sizeof(uint16_t));
                        wpos += row_elems;
                        if (has_brk && my + 1 < mh) {
                            std::memcpy(out_bf16.data() + wpos, brk_bf16.data(), (size_t)Pdim * sizeof(uint16_t));
                            wpos += (size_t)Pdim;
                        }
                    }
                    double sum2 = 0.0;
                    int nans = 0;
                    for (uint16_t b : h_p2_bf16) {
                        const float v_i = nc_dq::bf16_to_f32(b);
                        if (!std::isfinite(v_i)) nans++;
                        else sum2 += (double)v_i * v_i;
                    }
                    const double enc_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_start).count();
                    std::fprintf(stderr, "[mmproj] %dx%d -> %dx%d patches -> %d vision tokens (rms=%.4f, nans=%d, %.1f ms, %s, %zu MiB)\n",
                                 dst_w, dst_h, nw, nh, out_tokens,
                                 std::sqrt(sum2 / std::max<size_t>(1, h_p2_bf16.size())), nans,
                                 enc_ms, use_fp16 ? "fp16-tc" : "bf16-tc", arena_bytes >> 20);
                }
            }
        }

        if (use_double_buf) {
            cudaStreamSynchronize(xstream);
            cudaStreamSynchronize(cstream);
            for (int i = 0; i < 2; ++i) {
                cudaEventDestroy(ev_copy_done[i]);
                cudaEventDestroy(ev_comp_done[i]);
            }
        } else {
            cudaStreamSynchronize(cstream);
        }
        cudaFree(d_arena);
        if (owns_cublas) cublasDestroy(cublas);
        if (owns_xstream) cudaStreamDestroy(xstream);
        if (owns_cstream) cudaStreamDestroy(cstream);
        return ok;
    }

    static void rmsnorm_inplace(float* x, const float* w, int rows, int dim, float eps) {
        for (int r = 0; r < rows; ++r) {
            float* row = x + (size_t)r * dim;
            double ss = 0.0;
            for (int c = 0; c < dim; ++c) ss += (double)row[c] * row[c];
            float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
            for (int c = 0; c < dim; ++c) row[c] = row[c] * inv * w[c];
        }
    }

    static void build_2d_rope(int nh, int nw, int hd, float base, float* out_cos, float* out_sin) {
        const int half = hd / 2;
        const int qtr = half / 2;
        std::vector<float> inv_h((size_t)qtr), inv_w((size_t)qtr);
        for (int i = 0; i < qtr; ++i) {
            inv_h[(size_t)i] = 1.0f / std::pow(base, (4.0f * i) / (float)hd);
            inv_w[(size_t)i] = 1.0f / std::pow(base, (4.0f * i + 2.0f) / (float)hd);
        }
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                float* c = out_cos + (size_t)(py * nw + px) * hd;
                float* s = out_sin + (size_t)(py * nw + px) * hd;
                for (int i = 0; i < qtr; ++i) {
                    const float th = py * inv_h[(size_t)i];
                    const float tw = px * inv_w[(size_t)i];
                    const float ch = std::cos(th), sh = std::sin(th);
                    const float cw = std::cos(tw), sw = std::sin(tw);
                    c[2 * i]            = ch; c[2 * i + 1]        = ch;
                    s[2 * i]            = sh; s[2 * i + 1]        = sh;
                    c[half + 2 * i]     = cw; c[half + 2 * i + 1] = cw;
                    s[half + 2 * i]     = sw; s[half + 2 * i + 1] = sw;
                }
            }
        }
    }

    static void apply_2d_rope(float* t, int N, int n_heads, int hd, const float* rcos, const float* rsin) {
        const int half = hd / 2;
        for (int tok = 0; tok < N; ++tok) {
            const float* c = rcos + (size_t)tok * hd;
            const float* s = rsin + (size_t)tok * hd;
            for (int h = 0; h < n_heads; ++h) {
                float* v = t + ((size_t)tok * n_heads + h) * hd;
                for (int i = 0; i < half; ++i) {
                    const float x0 = v[2 * i];
                    const float x1 = v[2 * i + 1];
                    v[2 * i]     = x0 * c[2 * i] - x1 * s[2 * i];
                    v[2 * i + 1] = x0 * s[2 * i] + x1 * c[2 * i];
                }
            }
        }
    }

    static std::vector<uint8_t> decode_base64(const char* s, size_t len) {
        static const std::array<int8_t, 256> T = [] {
            std::array<int8_t, 256> t{};
            t.fill(-1);
            const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for (int i = 0; i < 64; ++i) t[(uint8_t)alphabet[i]] = (int8_t)i;
            return t;
        }();
        std::vector<uint8_t> out;
        out.reserve((len * 3) / 4);
        uint32_t val = 0;
        int valb = -8;
        for (size_t i = 0; i < len; ++i) {
            int8_t d = T[(uint8_t)s[i]];
            if (d == -1) continue;
            val = (val << 6) + (uint32_t)d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((uint8_t)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    bool loaded_ = false;
    int cuda_dev_ = 0;
    cublasHandle_t ext_cublas_ = nullptr;
    cudaStream_t ext_stream_ = nullptr;
    cudaStream_t ext_copy_stream_ = nullptr;
    std::function<bool(size_t)> reclaim_vram_;
    NcMmprojConfig cfg_;
    NcGgufDir gguf_;
    std::vector<float> pre_ln_, mm_input_norm_, img_break_;
    std::vector<std::vector<float>> ln1_, ln2_;
    mutable std::mutex cache_mu_;
    mutable WeightCache wcache_;
    mutable std::list<CachedImg> img_lru_;
    mutable size_t img_lru_bytes_ = 0;
};

} // namespace strata::nemochonk
