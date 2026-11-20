#pragma once
#include <cmath>
#include <cstdint>

namespace strata::program {

// Keep the short-request decay, but retain more routing history after a long
// continuation. Rescale accumulated counts when returning to the short horizon
// so the previous reply cannot dominate a new request merely by count magnitude.
class AdaptHistory {
public:
    AdaptHistory(float base, float long_decay) : base_(base), current_(base) {
        long_ = std::isfinite(long_decay) && long_decay > base && long_decay <= 0.99f ? long_decay : base;
    }
    float restart() {
        const float scale = current_ > base_ ? (1.0f - current_) / (1.0f - base_) : 1.0f;
        current_ = base_;
        return scale;
    }
    void advance(int64_t produced) { if (produced >= 512) current_ = long_; }
    float decay() const { return current_; }
    bool enabled() const { return long_ > base_; }

private:
    float base_, current_, long_;
};

}  // namespace strata::program
