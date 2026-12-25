// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once
#include <cmath>

#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "nc_sampling.hpp"
#include "strata/core/serve_stop_bound.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

// Synthetic positive token ID range [0x40000000, 0x7FFFFFFF] used solely to track encoded image positions
// in active_tokens_ / NcPrefixKvTracker so multi-turn vision chats reuse KV+GDP prefixes straight through images.
// Strictly outside any real Tekken vocab ID (< 131072) and never passed to token embedding or suffix drafter.
static constexpr int kNcImgCacheIdBase = 0x40000000;

inline int nc_image_cache_token_id(const std::array<uint8_t, 32>& sha256, int tok_idx) noexcept {
    uint64_t h0 = 0, h1 = 0, h2 = 0, h3 = 0;
    std::memcpy(&h0, sha256.data() + 0, 8);
    std::memcpy(&h1, sha256.data() + 8, 8);
    std::memcpy(&h2, sha256.data() + 16, 8);
    std::memcpy(&h3, sha256.data() + 24, 8);
    uint64_t x = h0 ^ (h1 * 0x9E3779B97F4A7C15ULL) ^
                 ((uint64_t)(uint32_t)tok_idx * 0xBF58476D1CE4E5B9ULL) ^ h2 ^ (h3 >> 1);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return kNcImgCacheIdBase | (int)(x & 0x3FFFFFFFULL);
}

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 0;                  // max prefill chunk size (0 = auto: 256..4096 based on VRAM headroom)
    double vram_reserve_gib = 0.375;    // safety VRAM headroom per GPU (384 MiB)
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    std::string expert_profile = "auto"; // --expert-profile PATH|auto|off: hot-expert preloading profile
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true
    int cuda_graph = -1;                // --cuda-graph 0|1, -1 = read STRATA_NC_CUDA_GRAPH (default off): replay each GDP block's
                                        // decode / verify segment (T <= 6) as one CUDA graph instead of ~20 launches
    bool mtp_adaptive = true;           // --mtp-adaptive 0|1: dynamically adapt draft depth to acceptance EMA
    bool mtp_sample = true;             // also draft for temperature > 0 (exact speculative sampling, step_mtp_sample)
    int lookup_min_match = 0;           // --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..5)
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    NcKvType kv_type = NcKvType::BF16;  // --kv: DSA K/V cache format (bf16 | q8_0 | q4_0)
    int max_checkpoints = 32;           // --max-checkpoints N: GDP prefix checkpoints kept in host RAM
    int conv_cache_mib = 0;             // --conversation-cache-mib N: opt-in host-RAM parked conversation cache (0 = off)
    int conv_cache_slots = 8;           // --conversation-cache-slots N: max parked conversations
    int conv_cache_min_tokens = 1024;   // --conversation-cache-min-tokens N: min live tokens to park
    std::string spill_dir;              // --spill-dir PATH (or STRATA_NC_SPILL_ON_SHUTDOWN=1 -> /dev/shm/strata-nc-spill)
    int spill_max_mib = 4096;           // --spill-max-mib N: max MiB saved to spill state on shutdown
    std::string mmproj_path;            // --mmproj PATH: optional GGUF Pixtral vision projector
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    bool quiet = false;
};

enum class NcCheckpointKind : uint8_t {
    Periodic     = 0,
    GenEnd       = 1,
    TurnEnd      = 2,
    SystemPrefix = 3,
};

struct NcCheckpointPoint {
    int pos = 0;
    NcCheckpointKind kind = NcCheckpointKind::Periodic;
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t lru_promotions = 0;
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    uint64_t elastic_borrows = 0;
    uint64_t elastic_returns = 0;

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = lru_promotions = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        lookup_drafted = lookup_accepted = lookup_steps = 0;
        elastic_borrows = elastic_returns = 0;
    }
};

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
    bool eprof_loaded = false;
};


// Tracks exact token IDs physically resident in trunk DSA KV caches and MTP KV cache so
// prefix checkpoints are provably invalidated whenever physical KV slots are overwritten.
struct NcPrefixKvTracker {
    std::vector<int> kv_tokens;
    std::vector<int> mtp_kv_tokens;

    void clear() {
        kv_tokens.clear();
        mtp_kv_tokens.clear();
    }

    template <typename CheckpointVec>
    void on_trunk_write(int write_pos, const int* token_ids, int T, CheckpointVec& checkpoints) {
        if (T <= 0 || write_pos < 0) return;
        const size_t w0 = (size_t)write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = kv_tokens.size();

        bool diverged = false;
        if (w0 > old_sz) {
            kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int new_tok = token_ids ? token_ids[i - w0] : -1;
            if (new_tok < 0 || kv_tokens[i] != new_tok) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.pos <= write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int new_tok = token_ids ? token_ids[i - w0] : -1;
                    if (new_tok < 0 || i >= c.tokens.size() || c.tokens[i] != new_tok) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || kv_tokens.size() < w1) {
            kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            kv_tokens[w0 + (size_t)j] = token_ids ? token_ids[j] : -1;
        }
    }

    template <typename CheckpointVec>
    void on_mtp_write(int mtp_write_pos, const int* tok_ids, int T, bool is_speculative_draft,
                      CheckpointVec& checkpoints) {
        if (T <= 0 || mtp_write_pos < 0) return;
        const size_t w0 = (size_t)mtp_write_pos;
        const size_t w1 = w0 + (size_t)T;
        const size_t old_sz = mtp_kv_tokens.size();

        auto encode_tag = [&](int raw_tok) -> int {
            if (raw_tok < 0) return -1;
            return is_speculative_draft ? -(raw_tok + 2) : raw_tok;
        };

        bool diverged = false;
        if (w0 > old_sz) {
            mtp_kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, mtp_kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
            if (tag == -1 || mtp_kv_tokens[i] != tag) {
                diverged = true;
                break;
            }
        }

        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.mtp_pos <= mtp_write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, (size_t)c.mtp_pos);
                for (size_t i = w0; i < chk_end; ++i) {
                    const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
                    if (tag == -1 || i >= c.mtp_tokens.size() || c.mtp_tokens[i] != tag) return true;
                }
                return false;
            }),
            checkpoints.end());

        if (diverged || mtp_kv_tokens.size() < w1) {
            mtp_kv_tokens.resize(w1, -1);
        }
        for (int j = 0; j < T; ++j) {
            mtp_kv_tokens[w0 + (size_t)j] = encode_tag(tok_ids ? tok_ids[j] : -1);
        }
    }

    template <typename Checkpoint>
    bool checkpoint_valid(const Checkpoint& cp, bool mtp_loaded) const {
        if (cp.pos <= 0 || (int)cp.tokens.size() != cp.pos) return false;
        if ((int)kv_tokens.size() < cp.pos) return false;
        for (int i = 0; i < cp.pos; ++i) {
            if (cp.tokens[(size_t)i] < 0 || kv_tokens[(size_t)i] != cp.tokens[(size_t)i]) return false;
        }
        if (mtp_loaded) {
            if (cp.mtp_pos < 0 || (int)cp.mtp_tokens.size() != cp.mtp_pos) return false;
            if ((int)mtp_kv_tokens.size() < cp.mtp_pos) return false;
            if (!std::equal(cp.mtp_tokens.begin(), cp.mtp_tokens.end(), mtp_kv_tokens.begin())) return false;
        }
        return true;
    }

    template <typename CheckpointVec>
    int find_best_checkpoint_idx(const int* token_ids, int max_match, bool mtp_loaded,
                                 const CheckpointVec& checkpoints) const {
        int best_idx = -1;
        int best_pos = 0;
        for (size_t idx = 0; idx < checkpoints.size(); ++idx) {
            const auto& cp = checkpoints[idx];
            if (cp.pos <= best_pos || cp.pos > max_match) continue;
            if (!checkpoint_valid(cp, mtp_loaded)) continue;
            bool match = true;
            for (int i = 0; i < cp.pos; ++i) {
                if (cp.tokens[(size_t)i] != token_ids[i]) { match = false; break; }
            }
            if (match) {
                best_idx = (int)idx;
                best_pos = cp.pos;
            }
        }
        return best_idx;
    }
};

// Host <-> GPU link of one CUDA device: a pinned 64 MiB H2D copy (median of 3) and a 4 KiB D2H round trip (median
// of 21, host clock, what a per-layer routing read pays). Used by --peer-auto (nc_main.cpp). Leaves `dev` current.
struct NcHostLink {
    bool ok = false;
    double h2d_gbs = 0.0;
    double d2h_small_us = 0.0;
    size_t total_mem = 0;
    int sm_version = 0;
};
NcHostLink nc_probe_host_link(int dev);

// --peer-auto: the peer's link is clearly better when its H2D bandwidth is >= 1.4x the primary's and its small-copy
// latency is at most 10% higher. Two links of a pair rarely differ by less than a PCIe generation or width.
inline bool nc_peer_link_better(const NcHostLink& primary, const NcHostLink& peer) {
    if (!primary.ok || !peer.ok) return false;
    if (!(primary.h2d_gbs > 0.0) || !(peer.h2d_gbs > 0.0) ||
        !(primary.d2h_small_us > 0.0) || !(peer.d2h_small_us > 0.0)) return false;   // also rejects NaN
    return peer.h2d_gbs >= 1.4 * primary.h2d_gbs && peer.d2h_small_us <= 1.1 * primary.d2h_small_us;
}

// --peer-auto swaps the two cards only when either could hold the primary's share: same SM and total VRAM within 5%.
inline bool nc_peer_swap_safe(const NcHostLink& primary, const NcHostLink& peer) {
    if (primary.sm_version != peer.sm_version || primary.total_mem == 0 || peer.total_mem == 0) return false;
    const double a = (double)primary.total_mem, b = (double)peer.total_mem;
    return std::fabs(a - b) <= 0.05 * std::max(a, b);
}

// Longest draft (MTP depth or --lookup proposal) one verify pass can check: the verify runs [last, drafts...] as ONE
// forward of `drafts + 1` tokens, and must stay one chunk, since each chunk would restart the GDP history at slot 0
// and the lm_head reads the verify rows from a max_chunk-row buffer. 0 means plain decode.
inline int nc_max_verify_drafts(int requested, int max_chunk) {
    return std::max(0, std::min(requested, max_chunk - 1));
}

// Clamp accepted MTP draft count when stop_token_id (EOS) or remaining output budget (max_emit)
// lands inside the accepted draft window so GPU GDP/KV state rolls back cleanly without overshoot.
// Before clamping, out_tokens has size (accepted + 1): out_tokens[0..accepted-1] were already fed
// into forward_tokens; out_tokens[accepted] is the bonus/corrected token not yet fed.
static inline int nc_clamp_mtp_accepted(std::vector<int>& out_tokens, int accepted,
                                        int stop_token_id, int max_emit) {
    if (accepted <= 0) return accepted;
    const int lim = std::min(accepted, (int)out_tokens.size());
    for (int j = 0; j < lim; ++j) {
        if ((stop_token_id >= 0 && out_tokens[(size_t)j] == stop_token_id) ||
            (max_emit > 0 && j + 1 >= max_emit)) {
            out_tokens.resize((size_t)j + 1);
            return j;
        }
    }
    return accepted;
}

// Parse `--serve` GEN `hold=N:ID` (N > 0, ID >= 0). Invalid values leave outputs untouched and return false.
inline bool nc_parse_serve_hold(const std::string& v, int& hold_n, int& hold_id) {
    const size_t colon = v.find(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= v.size()) return false;
    auto parse_nonneg = [](const std::string& s, int& out) -> bool {
        if (s.empty()) return false;
        long long val = 0;
        for (char c : s) {
            if (c < '0' || c > '9') return false;
            val = val * 10 + (c - '0');
            if (val > 2147483647LL) return false;
        }
        out = (int)val;
        return true;
    };
    int hn = -1, hid = -1;
    if (!parse_nonneg(v.substr(0, colon), hn) || !parse_nonneg(v.substr(colon + 1), hid)) return false;
    if (hn <= 0 || hid < 0) return false;
    hold_n = hn;
    hold_id = hid;
    return true;
}

// Maximum speculative drafts (for both MTP and suffix lookup) one verify step may propose without overshooting `cap`
// (`slot_cap(max_new, hold)`). `gen_cnt` tokens have already been emitted, with the last one not yet forwarded; if `k`
// drafts are accepted, the step commits `1 + k` tokens and emits `k` drafts plus 1 bonus token (`gen_cnt + k + 1` total).
// Bounding `k <= cap - gen_cnt - 1` guarantees the engine stops at `gen_cnt == cap` with `cur_pos == prompt + cap - 1`.
inline int nc_serve_max_drafts(int gen_cnt, int64_t cap, int max_drafts_cap = 5) {
    const int64_t rem = cap - (int64_t)gen_cnt;
    if (rem <= 1) return 0;
    return (int)std::min<int64_t>((int64_t)std::max(0, max_drafts_cap), rem - 1);
}

class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();

    // Snapshot current KV+GDP state at cur_pos() into the prefix checkpoint pool.
    bool save_prefix_checkpoint(NcCheckpointKind kind = NcCheckpointKind::TurnEnd);

    // Save/load live KV+GDP+checkpoints (+ parked conversations) to/from a spill file (e.g. /dev/shm).
    bool save_spill_state(const std::string& path, std::string& err);
    bool load_spill_state(const std::string& path, std::string& err);

    size_t checkpoint_count() const;
    size_t parked_conversation_count() const;

    // Reuse the longest matching KV+GDP prefix for `token_ids[0..prompt_len)` (always leaving >= 1
    // token to evaluate for logits). Restores GDP state from a checkpoint if needed, or resets to 0.
    // Returns the number of reused prefix tokens P in [0, max(0, prompt_len - 1)].
    int reuse_prefix(const int* token_ids, int prompt_len, std::string& err);

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // GPU-side sampling path (eliminates 1 MiB/token D2H logits copy when temp > 0).
    bool forward_and_sample(const int* token_ids, int T,
                            float temp, float top_p, float min_p, int top_k,
                            uint64_t rng_seed, int* out_id, std::string& err);

    // Process a batch of pre-projected BF16 embeddings (T * config().dim uint16_t elements, e.g. from
    // an external vision projector) without touching the token embedding table.
    // Optional `cache_ids` (T positive synthetic IDs >= kNcImgCacheIdBase) allow KV+GDP prefix reuse across images.
    bool forward_embeddings_bf16(const uint16_t* emb_bf16, int T,
                                 bool need_full_logits,
                                 std::vector<float>* out_last_logits,
                                 int* out_greedy_id,
                                 std::string& err,
                                 const int* cache_ids = nullptr);

    bool has_mmproj() const;
    bool probe_image_file(const std::string& path, int& out_tokens,
                          std::array<uint8_t, 32>& out_sha256, std::string& err) const;
    bool probe_image_url(const std::string& url, int& out_tokens,
                         std::array<uint8_t, 32>& out_sha256, std::string& err) const;
    bool encode_image_file(const std::string& path, std::vector<uint16_t>& out_bf16,
                           int& out_tokens, std::string& err,
                           std::array<uint8_t, 32>* out_sha256 = nullptr) const;
    bool encode_image_url(const std::string& url, std::vector<uint16_t>& out_bf16,
                          int& out_tokens, std::string& err,
                          std::array<uint8_t, 32>* out_sha256 = nullptr) const;
    // Opt-in STRATA_NC_MMPROJ_PRELOAD=1: preload mmproj weights on a background thread after READY.
    void start_mmproj_preload();
    // Wait for any background parked-chat spill restore thread to finish (idempotent).
    void wait_spill_restore();

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err,
                         int stop_token_id = -1, int max_emit = -1, int max_drafts = -1);

    // Same draft + verify step for temperature > 0: each draft is accepted with its probability under the target
    // distribution `sp` and the first rejected one is resampled (nc_sampling.hpp), so out_tokens is distributed exactly
    // as plain sampling with the same parameters. Draws from `rng`.
    bool step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                         std::vector<int>& out_tokens, std::string& err,
                         int stop_token_id = -1, int max_emit = -1, int max_drafts = -1);

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }
    int max_chunk() const { return opts_.max_chunk; }

private:
    bool step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                       std::vector<int>& out_tokens, std::string& err,
                       int stop_token_id, int max_emit, int max_drafts);
    bool forward_input_impl(const int* token_ids, const uint16_t* emb_bf16, int T,
                            bool need_full_logits,
                            std::vector<float>* out_last_logits,
                            int* out_greedy_id,
                            std::string& err,
                            const int* cache_ids = nullptr);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    std::vector<int> active_tokens_;
};


// Find the deepest turn boundary (EOS or [/INST]) strictly between `reused` and `prompt_len - 1`
// so multi-turn chats reuse the KV+GDP prefix when trailing tokens follow [/INST] (e.g. [THINK][/THINK]
// for reasoning_effort=none) or when history omits previous [THINK]...[/THINK] blocks.
inline int nc_prefix_split_pos(const int* ids, int prompt_len, int reused, int id_eos, int id_inst_end) {
    if (!ids || prompt_len < 3) return 0;
    for (int i = prompt_len - 2; i > reused; --i) {
        const int tok = ids[i];
        if (tok == id_inst_end || tok == id_eos) return i + 1;
    }
    return 0;
}

// Select which checkpoint to evict when the host-RAM checkpoint pool reaches capacity.
// Preserves the pinned SystemPrefix checkpoint and the deepest checkpoint; evicts older GenEnd
// (post-[THINK] intermediate decode states) first, then Periodic checkpoints with the smallest
// neighbor span, then interior TurnEnd checkpoints with the smallest neighbor span.
template <typename CheckpointVec>
inline size_t nc_select_checkpoint_victim(const CheckpointVec& cps) {
    const size_t n = cps.size();
    if (n <= 1) return 0;

    size_t deepest_idx = 0;
    size_t sys_idx = n;
    for (size_t i = 0; i < n; ++i) {
        if (cps[i].pos > cps[deepest_idx].pos) deepest_idx = i;
        if (cps[i].kind == NcCheckpointKind::SystemPrefix) {
            if (sys_idx == n || cps[i].pos > cps[sys_idx].pos ||
                (cps[i].pos == cps[sys_idx].pos && cps[i].last_used > cps[sys_idx].last_used)) {
                sys_idx = i;
            }
        }
    }

    auto is_protected = [&](size_t i) -> bool {
        return i == deepest_idx || i == sys_idx;
    };

    // 1) Evict older GenEnd checkpoints first (keep at most 1 unprotected newest GenEnd for active continuation).
    size_t newest_gen = n;
    int gen_unprot = 0;
    size_t oldest_gen = n;
    for (size_t i = 0; i < n; ++i) {
        if (is_protected(i) || cps[i].kind != NcCheckpointKind::GenEnd) continue;
        gen_unprot++;
        if (newest_gen == n || cps[i].last_used > cps[newest_gen].last_used) newest_gen = i;
        if (oldest_gen == n || cps[i].last_used < cps[oldest_gen].last_used) oldest_gen = i;
    }
    if (gen_unprot > 1 && oldest_gen < n && oldest_gen != newest_gen) {
        return oldest_gen;
    }
    if (gen_unprot == 1 && oldest_gen < n) {
        // Check if any TurnEnd/Periodic exists; prefer dropping the lone unprotected GenEnd over TurnEnd.
        bool has_non_gen = false;
        for (size_t i = 0; i < n; ++i) {
            if (!is_protected(i) && cps[i].kind != NcCheckpointKind::GenEnd) { has_non_gen = true; break; }
        }
        if (has_non_gen) return oldest_gen;
    }

    // Build sorted-by-pos index order to measure neighbor spans (keeps an evenly spaced ladder).
    std::vector<size_t> order(n);
    for (size_t i = 0; i < n; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return cps[a].pos < cps[b].pos;
    });

    auto pick_tightest = [&](NcCheckpointKind target_kind, size_t extra_protect) -> size_t {
        size_t victim = n;
        int best_span = 0x7fffffff;
        uint64_t best_lu = UINT64_MAX;
        for (size_t oi = 0; oi < n; ++oi) {
            const size_t idx = order[oi];
            if (is_protected(idx) || idx == extra_protect || cps[idx].kind != target_kind) continue;
            const int prev_p = (oi > 0) ? cps[order[oi - 1]].pos : 0;
            const int next_p = (oi + 1 < n) ? cps[order[oi + 1]].pos : cps[idx].pos * 2;
            const int span = next_p - prev_p;
            if (victim == n || span < best_span || (span == best_span && cps[idx].last_used < best_lu)) {
                victim = idx;
                best_span = span;
                best_lu = cps[idx].last_used;
            }
        }
        return victim;
    };

    // 2) Evict Periodic checkpoint with smallest neighbor span.
    size_t v = pick_tightest(NcCheckpointKind::Periodic, n);
    if (v < n) return v;

    // 3) Evict interior TurnEnd checkpoint with smallest neighbor span (protect earliest TurnEnd if > 2 exist).
    size_t earliest_turn = n;
    int turn_count = 0;
    for (size_t oi = 0; oi < n; ++oi) {
        const size_t idx = order[oi];
        if (cps[idx].kind == NcCheckpointKind::TurnEnd) {
            if (earliest_turn == n) earliest_turn = idx;
            turn_count++;
        }
    }
    v = pick_tightest(NcCheckpointKind::TurnEnd, (turn_count > 2) ? earliest_turn : n);
    if (v < n) return v;

    // 4) Fallback: oldest unprotected checkpoint (or oldest overall).
    size_t oldest = n;
    for (size_t i = 0; i < n; ++i) {
        if (is_protected(i)) continue;
        if (oldest == n || cps[i].last_used < cps[oldest].last_used) oldest = i;
    }
    if (oldest < n) return oldest;
    size_t any_old = 0;
    for (size_t i = 1; i < n; ++i) {
        if (cps[i].last_used < cps[any_old].last_used) any_old = i;
    }
    return any_old;
}

// Collect sorted, deduplicated checkpoint positions strictly in (reused, prompt_len) for a prefill:
//   - SystemPrefix right after [/MODEL_SETTINGS] / [/AVAILABLE_TOOLS] / [/SYSTEM_PROMPT] before the first [INST]
//   - TurnEnd at [/INST] and </s> boundaries (thinned to >= 2048 tokens in interior of massive fresh prefills,
//     always keeping the first turn boundary and the last 4 turn boundaries)
//   - Periodic checkpoints every `stride` (default 8192) tokens when no other checkpoint lies within stride/2
inline std::vector<NcCheckpointPoint> nc_collect_checkpoint_points(
    const int* ids, int prompt_len, int reused,
    int id_eos, int id_inst, int id_inst_end,
    int id_settings_end, int id_avail_tools_end, int id_sys_end,
    int stride = 8192) {
    std::vector<NcCheckpointPoint> out;
    if (!ids || prompt_len < 17) return out;
    const int lo = std::max(16, reused + 1);
    const int hi = prompt_len - 1;
    if (lo > hi) return out;

    // 1) System+tools+settings preamble boundary before the first [INST]
    int first_inst = prompt_len;
    for (int i = 0; i < prompt_len; ++i) {
        if (ids[i] == id_inst) { first_inst = i; break; }
    }
    int sys_pos = 0;
    for (int i = first_inst - 1; i >= 0; --i) {
        const int t = ids[i];
        if (t == id_settings_end || t == id_avail_tools_end || t == id_sys_end) {
            sys_pos = i + 1;
            break;
        }
    }
    if (sys_pos >= lo && sys_pos <= hi) {
        out.push_back({sys_pos, NcCheckpointKind::SystemPrefix});
    }

    // 2) Turn boundaries ([/INST] and </s>)
    std::vector<int> turns;
    for (int i = lo - 1; i < hi; ++i) {
        const int t = ids[i];
        if (t == id_inst_end || t == id_eos) {
            const int p = i + 1;
            if (p >= lo && p <= hi && p != sys_pos) turns.push_back(p);
        }
    }
    if (turns.size() <= 6) {
        for (int p : turns) out.push_back({p, NcCheckpointKind::TurnEnd});
    } else {
        // Keep first turn boundary, last 4 turn boundaries, and interior boundaries >= 2048 tokens apart.
        const size_t keep_tail = turns.size() - 4;
        int last_kept = turns[0];
        out.push_back({last_kept, NcCheckpointKind::TurnEnd});
        for (size_t i = 1; i < keep_tail; ++i) {
            if (turns[i] - last_kept >= 2048 && turns[keep_tail] - turns[i] >= 1024) {
                out.push_back({turns[i], NcCheckpointKind::TurnEnd});
                last_kept = turns[i];
            }
        }
        for (size_t i = keep_tail; i < turns.size(); ++i) {
            out.push_back({turns[i], NcCheckpointKind::TurnEnd});
        }
    }

    // 3) Periodic stride checkpoints aligned to `stride` when no checkpoint lies within stride/2
    if (stride >= 1024) {
        const int half = stride / 2;
        int p = ((lo + stride - 1) / stride) * stride;
        for (; p <= hi; p += stride) {
            bool near_existing = false;
            for (const auto& cp : out) {
                if (std::abs(cp.pos - p) < half) { near_existing = true; break; }
            }
            if (!near_existing) out.push_back({p, NcCheckpointKind::Periodic});
        }
    }

    std::sort(out.begin(), out.end(), [](const NcCheckpointPoint& a, const NcCheckpointPoint& b) {
        if (a.pos != b.pos) return a.pos < b.pos;
        return (uint8_t)a.kind > (uint8_t)b.kind;
    });
    // Deduplicate identical positions, keeping the highest-priority kind
    size_t w = 0;
    for (size_t i = 0; i < out.size(); ++i) {
        if (w == 0 || out[i].pos != out[w - 1].pos) {
            out[w++] = out[i];
        }
    }
    out.resize(w);
    return out;
}

// Assign top VRAM + Peer VRAM expert slots from a priority-ordered expert list `ordered`.
// When `interleave_peer` is true (expert-profile hot-sorted order on 2-GPU Peer-Direct),
// alternate 1:1 between GPU 0 and Peer GPU 1 while both have free slots, then fill remaining
// slots on whichever GPU has more capacity. This balances parallel MoE prefill compute ~50/50
// across both GPUs while keeping hottest experts at low slot indices (coldest at tail for
// --elastic VMM shrinking). The last `gpu_tail` GPU 0 slots take the coldest assigned experts instead of
// alternating (STRATA_NC_EXPERT_PLAN: the part of the pool that a long chat's KV can borrow).
inline void nc_assign_vram_peer_slots(const std::vector<int>& ordered,
                                      int vram_slots,
                                      int peer_vram_slots,
                                      bool interleave_peer,
                                      std::vector<int>& expert_to_slot,
                                      std::vector<int>& slot_to_expert,
                                      std::vector<uint64_t>& slot_last_use,
                                      std::vector<int>& peer_expert_to_slot,
                                      std::vector<int>& peer_slot_to_expert,
                                      std::vector<bool>& in_vram,
                                      std::vector<bool>& in_peer,
                                      int gpu_tail = 0) {
    if (interleave_peer && vram_slots > 0 && peer_vram_slots > 0) {
        int gs = 0, ps = 0;
        const int tot = vram_slots + peer_vram_slots;
        for (int idx = 0; idx < tot; ++idx) {
            const int e = ordered[(size_t)idx];
            const bool to_gpu0 = (ps >= peer_vram_slots) || (gs < vram_slots - gpu_tail && (idx & 1) == 0);
            if (to_gpu0) {
                in_vram[(size_t)e] = true;
                expert_to_slot[(size_t)e] = gs;
                slot_to_expert[(size_t)gs] = e;
                slot_last_use[(size_t)gs] = 1;
                gs++;
            } else {
                in_peer[(size_t)e] = true;
                peer_expert_to_slot[(size_t)e] = ps;
                peer_slot_to_expert[(size_t)ps] = e;
                ps++;
            }
        }
    } else {
        for (int s = 0; s < vram_slots; ++s) {
            const int e = ordered[(size_t)s];
            in_vram[(size_t)e] = true;
            expert_to_slot[(size_t)e] = s;
            slot_to_expert[(size_t)s] = e;
            slot_last_use[(size_t)s] = 1;
        }
        for (int s = 0; s < peer_vram_slots; ++s) {
            const int e = ordered[(size_t)(vram_slots + s)];
            in_peer[(size_t)e] = true;
            peer_expert_to_slot[(size_t)e] = s;
            peer_slot_to_expert[(size_t)s] = e;
        }
    }
}

// STRATA_NC_EXPERT_PLAN: how many experts of each MoE layer each GPU holds. The same bytes as the uniform split, but a
// layer whose use is spread over many experts gets more slots than one that lives on a few.
struct NcExpertPlan {
    std::vector<int> gpu_slots;
    std::vector<int> peer_slots;
};

// `use[i]`: the learned use counts of layer i's experts (null: none, that layer keeps the uniform share).
// `eb[i]`: bytes of one of its experts. No layer goes below half the uniform share, so an old profile cannot starve one.
inline NcExpertPlan nc_plan_expert_slots(const std::vector<const uint64_t*>& use, const std::vector<size_t>& eb,
                                         int num_experts, size_t gpu_bytes, size_t peer_bytes) {
    const size_t n = eb.size();
    NcExpertPlan plan;
    size_t sum_eb = 0;
    for (size_t b : eb) sum_eb += b;
    if (n == 0 || sum_eb == 0) return plan;
    const int g_uni = (int)std::min<size_t>((size_t)num_experts, gpu_bytes / sum_eb);
    const int p_uni = std::min(num_experts - g_uni, (int)std::min<size_t>((size_t)num_experts, peer_bytes / sum_eb));
    const int uni = g_uni + p_uni;
    plan.gpu_slots.assign(n, g_uni);
    plan.peer_slots.assign(n, p_uni);

    std::vector<std::vector<double>> share(n);   // per layer, hottest first: part of the layer's lookups per byte
    bool any = false;
    for (size_t i = 0; i < n; ++i) {
        if (use.size() != n || !use[i]) continue;
        double tot = 0.0;
        for (int e = 0; e < num_experts; ++e) tot += (double)use[i][e];
        if (tot <= 0.0) continue;
        share[i].resize((size_t)num_experts);
        for (int e = 0; e < num_experts; ++e) share[i][(size_t)e] = (double)use[i][e] / tot / (double)eb[i];
        std::sort(share[i].begin(), share[i].end(), [](double a, double b) { return a > b; });
        any = true;
    }
    if (!any || uni <= 0) return plan;

    std::vector<int> tot_slots(n, uni);
    size_t budget = gpu_bytes + peer_bytes;
    std::vector<std::pair<double, int>> cand;    // (share, layer) of every expert above the floor
    for (size_t i = 0; i < n; ++i) {
        if (!share[i].empty()) {
            tot_slots[i] = uni / 2;
            for (int r = uni / 2; r < num_experts; ++r) cand.push_back({share[i][(size_t)r], (int)i});
        }
        const size_t held = (size_t)tot_slots[i] * eb[i];
        budget = budget > held ? budget - held : 0;
    }
    std::stable_sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& c : cand) {
        const size_t i = (size_t)c.second;
        if (c.first <= 0.0 || eb[i] > budget) break;
        budget -= eb[i];
        tot_slots[i]++;
    }

    // Split each layer over the two GPUs in the ratio of their pools, inside both budgets.
    const double gf = (double)gpu_bytes / (double)(gpu_bytes + peer_bytes);
    size_t g_left = gpu_bytes, p_left = peer_bytes;
    for (size_t i = 0; i < n; ++i) {
        int g = std::min(tot_slots[i], (int)((double)tot_slots[i] * gf));
        g = (int)std::min<size_t>((size_t)g, g_left / eb[i]);
        const int p = (int)std::min<size_t>((size_t)(tot_slots[i] - g), p_left / eb[i]);
        plan.gpu_slots[i] = g;
        plan.peer_slots[i] = p;
        g_left -= (size_t)g * eb[i];
        p_left -= (size_t)p * eb[i];
    }
    for (bool grew = true; grew;) {              // rounding leftovers: one more expert per short layer while one fits
        grew = false;
        for (size_t i = 0; i < n; ++i) {
            const int have = plan.gpu_slots[i] + plan.peer_slots[i];
            if (have >= tot_slots[i]) continue;
            if (g_left >= eb[i]) { plan.gpu_slots[i]++; g_left -= eb[i]; grew = true; }
            else if (p_left >= eb[i]) { plan.peer_slots[i]++; p_left -= eb[i]; grew = true; }
        }
    }
    return plan;
}

// How much each GPU 0 slot of a layer is used (its expert's part of the layer's lookups), in slot order, as
// nc_assign_vram_peer_slots fills them. Without counts: a falling order, so layers still share the pool's end evenly.
inline std::vector<double> nc_gpu_slot_use(const uint64_t* use, int num_experts, int gpu_slots, int peer_slots, int gpu_tail) {
    std::vector<double> ranked((size_t)num_experts);
    double tot = 0.0;
    if (use) for (int e = 0; e < num_experts; ++e) tot += (double)use[e];
    for (int e = 0; e < num_experts; ++e) {
        ranked[(size_t)e] = tot > 0.0 ? (double)use[e] / tot
                                      : 2.0 * (num_experts - e) / ((double)num_experts * (num_experts + 1));
    }
    std::sort(ranked.begin(), ranked.end(), [](double a, double b) { return a > b; });
    std::vector<int> rank_order((size_t)num_experts), e2s((size_t)num_experts, -1), s2e((size_t)gpu_slots, -1),
                     pe2s((size_t)num_experts, -1), ps2e((size_t)peer_slots, -1);
    for (int e = 0; e < num_experts; ++e) rank_order[(size_t)e] = e;
    std::vector<uint64_t> last((size_t)gpu_slots, 0);
    std::vector<bool> in_g((size_t)num_experts, false), in_p((size_t)num_experts, false);
    nc_assign_vram_peer_slots(rank_order, gpu_slots, peer_slots, use != nullptr, e2s, s2e, last, pe2s, ps2e, in_g, in_p, gpu_tail);
    std::vector<double> out((size_t)gpu_slots);
    for (int s = 0; s < gpu_slots; ++s) out[(size_t)s] = ranked[(size_t)s2e[(size_t)s]];
    return out;
}

// Byte offsets of every layer's GPU 0 slots in one elastic pool, laid out by use across ALL layers, so the end of the
// pool (what a growing KV borrows) is the least used expert of any layer instead of one whole layer after another.
// Slots of a layer stay in ascending order: a shorter pool always leaves each layer a prefix of its slots.
inline std::vector<std::vector<size_t>> nc_layout_elastic_slots(const std::vector<std::vector<double>>& slot_use,
                                                                const std::vector<size_t>& eb) {
    struct Item { double use; int slot, layer; };
    std::vector<Item> items;
    std::vector<std::vector<size_t>> off(slot_use.size());
    for (size_t i = 0; i < slot_use.size(); ++i) {
        off[i].resize(slot_use[i].size());
        double cap = slot_use[i].empty() ? 0.0 : slot_use[i][0];
        for (size_t s = 0; s < slot_use[i].size(); ++s) {
            cap = std::min(cap, slot_use[i][s]); // never above the slot before it
            items.push_back({cap, (int)s, (int)i});
        }
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
        if (a.use != b.use) return a.use > b.use;
        if (a.slot != b.slot) return a.slot < b.slot;
        return a.layer < b.layer;
    });
    size_t at = 0;
    for (const auto& it : items) {
        off[(size_t)it.layer][(size_t)it.slot] = at;
        at += eb[(size_t)it.layer];
    }
    return off;
}

// Self-test NCSPIL04 live/parked split-checksum codec & corruption isolation (used by nc_unit_test).
bool nc_test_spill_v4_codec(std::string& err);
// Removes the "<path>.tmp.<pid>" files of saves that were cut off (their process has ended); returns how many.
int nc_remove_stale_spill_tmp(const std::string& path);

// Decode a `--serve` `image=` path value (`%20` -> space, `%25` -> `%`, single-pass inverse of encode_path).
inline std::string nc_decode_serve_path(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            if (in[i + 1] == '2' && in[i + 2] == '0') {
                out.push_back(' ');
                i += 2;
                continue;
            }
            if (in[i + 1] == '2' && in[i + 2] == '5') {
                out.push_back('%');
                i += 2;
                continue;
            }
        }
        out.push_back(in[i]);
    }
    return out;
}

}  // namespace strata::nemochonk
