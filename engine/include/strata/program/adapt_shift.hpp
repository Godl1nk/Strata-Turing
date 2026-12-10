#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::program {

// Shift-aware, token-normalized adaptive expert cache updater (opt-in: STRATA_ADAPT_SHIFT=1).
//
// Solves two lock-in flaws when STRATA_ADAPT_CONT_KEEP=1, STRATA_ADAPT_LONG_DECAY=0.98, and
// STRATA_ADAPT_MULT_GAIN=1.5 are combined across long variable-T sessions (e.g. suffix-drafted
// tool edits with T=6..12 alternating with thinking turns at T=2..3):
//   1. Token-invariant EMA: normalizes per-round decay and increment by tokens processed since
//      the previous adapt round, so high-T suffix windows cannot inflate scores 3-4x above
//      normal decode windows.
//   2. Miss-storm recovery: compares a 2-round smoothed GPU hit rate (primary + peer) against a
//      symmetric slow rolling baseline. In steady state (within 5 pp of baseline), decay and
//      multiplicative hysteresis stay at 100% strength. When hit rate drops sharply on a phase
//      switch (edit <-> thinking), only untouched experts (delta == 0) decay sharply (down to
//      0.72/round) while active experts retain full history, and multiplicative hysteresis
//      relaxes smoothly toward 1.0 until hit rate recovers. A 6-round recovery streak cap snaps
//      the baseline toward a genuinely lower-locality steady regime (e.g. wide-T suffix edits)
//      so the cache never thrashes continuously.
class AdaptShift {
public:
    static constexpr float kDropStart = 0.05f;
    static constexpr float kDropFull = 0.16f;
    static constexpr float kStaleFloor = 0.72f;
    static constexpr float kBaseAlpha = 0.04f;
    static constexpr float kShortAlpha = 0.55f;
    static constexpr int kMaxShiftStreak = 6;

    AdaptShift(bool enabled, float cfg_mult_gain, int64_t entries_per_tok, int adapt_every)
        : enabled_(enabled),
          cfg_mult_gain_(std::isfinite(cfg_mult_gain) && cfg_mult_gain > 1.0f ? cfg_mult_gain : 0.0f),
          entries_per_tok_(std::max<int64_t>(1, entries_per_tok)),
          ref_tok_(3.0f * (float) std::max(1, adapt_every)) {}

    bool enabled() const { return enabled_; }

    /// Synchronize shadow state when external code rescales `usage` (e.g., AdaptHistory::restart or prefill damping).
    void rescale(float factor) {
        if (!enabled_ || prev_usage_.empty() || !std::isfinite(factor)) return;
        for (float& v : prev_usage_) v *= factor;
    }

    /// Reset per-request diagnostic counters (keeps cross-turn baseline and usage shadow intact).
    void begin_request() {
        req_rounds_ = 0;
        req_shift_rounds_ = 0;
        req_min_hcomb_ = 1.0f;
    }

    /// Update `usage` in place and return the snapshot for `adapt()`.
    /// Cumulative monotonic counters:
    ///   - `gpu_hits`: primary GPU0 cache hits + peer GPU1 hits
    ///   - `routed`:   all routed entries (primary lookups + offload entries + tail skipped)
    std::vector<float> step(std::vector<float>& usage, std::vector<double>& heat, float base_decay,
                            int64_t gpu_hits, int64_t routed) {
        if (!enabled_) {
            std::vector<float> snap = usage;
            for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) snap[i];
            for (float& v : usage) v *= base_decay;
            last_mult_gain_ = -1.0f;
            return snap;
        }

        const size_t n = usage.size();
        if (prev_usage_.size() != n) prev_usage_.assign(n, 0.0f);

        const int64_t d_hits = gpu_hits >= prev_gpu_hits_ ? gpu_hits - prev_gpu_hits_ : 0;
        const int64_t d_routed = routed >= prev_routed_ ? routed - prev_routed_ : 0;
        prev_gpu_hits_ = gpu_hits;
        prev_routed_ = routed;

        float k = 1.0f;
        float sev = 0.0f;
        float h_comb = base_comb_;

        if (d_routed > 0) {
            const float tokens = (float) d_routed / (float) entries_per_tok_;
            k = std::clamp(tokens / ref_tok_, 0.25f, 6.0f);
            h_comb = std::clamp((float) d_hits / (float) d_routed, 0.0f, 1.0f);

            if (rounds_seen_ == 0) {
                base_comb_ = h_comb;
                short_comb_ = h_comb;
            } else if (rounds_seen_ == 1) {
                short_comb_ = kShortAlpha * h_comb + (1.0f - kShortAlpha) * short_comb_;
                base_comb_ = 0.5f * (base_comb_ + h_comb);
            } else {
                short_comb_ = kShortAlpha * h_comb + (1.0f - kShortAlpha) * short_comb_;
                const float drop = std::max(0.0f, base_comb_ - short_comb_);
                if (drop > kDropStart) {
                    sev = std::clamp((drop - kDropStart) / (kDropFull - kDropStart), 0.0f, 1.0f);
                    ++shift_streak_;
                    if (shift_streak_ > kMaxShiftStreak) {
                        // Regime has settled at a naturally lower locality (e.g. wide-T suffix edits):
                        // snap baseline toward it and return to steady-state hysteresis instead of thrashing.
                        base_comb_ = 0.35f * base_comb_ + 0.65f * short_comb_;
                        shift_streak_ = 0;
                        sev = 0.0f;
                    }
                } else {
                    shift_streak_ = 0;
                }
                // Symmetric slow baseline update (no upward ratchet bias on noisy high rounds).
                base_comb_ += kBaseAlpha * (h_comb - base_comb_);
            }
            ++rounds_seen_;
            ++req_rounds_;
            if (sev > 0.0f) ++req_shift_rounds_;
            if (h_comb < req_min_hcomb_) req_min_hcomb_ = h_comb;
        }

        const float d = std::clamp(base_decay, 0.0f, 0.9999f);
        const float active_d = d > 0.0f ? std::pow(d, k) : 0.0f;
        const float w = (d < 0.9999f && k > 1e-3f)
            ? std::min(1.0f, (1.0f - active_d) / (k * (1.0f - d)))
            : 1.0f;

        float stale_d = active_d;
        if (sev > 0.0f) {
            const float stale_target = d * (1.0f - sev) + std::min(d, kStaleFloor) * sev;
            stale_d = std::min(active_d, stale_target);
        }

        last_sev_ = sev;
        last_mult_gain_ = cfg_mult_gain_ > 1.0f
            ? (1.0f + (cfg_mult_gain_ - 1.0f) * (1.0f - sev))
            : 0.0f;
        if (last_mult_gain_ <= 1.0001f) last_mult_gain_ = 0.0f;

        std::vector<float> snap(n);
        for (size_t i = 0; i < n; ++i) {
            const float prev = prev_usage_[i];
            const float cur = usage[i];
            const float raw_delta = cur > prev ? (cur - prev) : 0.0f;
            const float base_u = cur < prev ? cur : prev;
            const float dec_i = raw_delta > 0.0f ? active_d : stale_d;
            const float u_new = dec_i * base_u + w * raw_delta;
            snap[i] = u_new;
            usage[i] = u_new;
            prev_usage_[i] = u_new;
        }
        for (size_t i = 0; i < heat.size(); ++i) heat[i] += (double) snap[i];
        return snap;
    }

    /// Effective multiplicative gain override for the latest `step()` (-1 = disabled/unchanged, 0 = bypass hysteresis).
    float mult_gain() const { return enabled_ ? last_mult_gain_ : -1.0f; }
    float last_severity() const { return last_sev_; }
    float baseline_hit() const { return base_comb_; }
    int64_t req_rounds() const { return req_rounds_; }
    int64_t req_shift_rounds() const { return req_shift_rounds_; }
    float req_min_hit() const { return req_min_hcomb_; }

private:
    bool enabled_ = false;
    float cfg_mult_gain_ = 0.0f;
    int64_t entries_per_tok_ = 1;
    float ref_tok_ = 6.0f;

    std::vector<float> prev_usage_;
    int64_t prev_gpu_hits_ = 0;
    int64_t prev_routed_ = 0;
    int64_t rounds_seen_ = 0;
    int shift_streak_ = 0;
    float base_comb_ = 0.0f;
    float short_comb_ = 0.0f;

    float last_sev_ = 0.0f;
    float last_mult_gain_ = -1.0f;
    int64_t req_rounds_ = 0;
    int64_t req_shift_rounds_ = 0;
    float req_min_hcomb_ = 1.0f;
};

}  // namespace strata::program
