#include "strata/program/adapt_history.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>

static void check(bool ok) { if (!ok) std::abort(); }

int main() {
    using strata::program::AdaptHistory;
    for (float base : {0.0f, 0.4f, 0.7f, 0.99f, 1.0f}) {
        for (float longer : {-1.0f, 0.2f, 0.7f, 0.98f, 1.0f, std::numeric_limits<float>::quiet_NaN()}) {
            AdaptHistory h(base, longer);
            check(h.restart() == 1.0f && h.decay() == base);
            h.advance(511);
            check(h.decay() == base);
            h.advance(512);
            const bool enabled = std::isfinite(longer) && longer > base && longer <= 0.99f;
            check(h.enabled() == enabled && h.decay() == (enabled ? longer : base));
            const float scale = h.restart();
            check(std::isfinite(scale) && scale > 0 && scale <= 1 && h.decay() == base);
            if (enabled)
                check(std::fabs(scale / (1.0f - longer) - 1.0f / (1.0f - base)) < 1e-4f);
            else check(scale == 1.0f);
            check(h.restart() == 1.0f);
        }
    }
    std::puts("adapt_history_test: threshold, count rescaling and invalid settings passed");
}
