#include "strata/program/adapt_shift.hpp"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "adapt_shift_test FAILED: %s\n", msg);
        std::abort();
    }
}

int main() {
    using strata::program::AdaptShift;

    // 1. Disabled mode is bit-identical to original snapshot_usage().
    {
        AdaptShift s(false, 1.5f, 480, 2);
        std::vector<float> u = {10.0f, 3.0f, 0.0f};
        std::vector<double> heat = {0.0, 0.0, 0.0};
        auto snap = s.step(u, heat, 0.98f, 1000, 2000);
        check(snap[0] == 10.0f && snap[1] == 3.0f && snap[2] == 0.0f, "disabled snap exact");
        check(std::fabs(u[0] - 9.8f) < 1e-6f && std::fabs(u[1] - 2.94f) < 1e-6f, "disabled decay exact");
        check(heat[0] == 10.0 && heat[1] == 3.0, "disabled heat exact");
        check(s.mult_gain() == -1.0f, "disabled mult_gain sentinel");
    }

    // 2. Token-invariant steady-state score: T=3 (6 tok/round) vs T=12 (24 tok/round) converge identically.
    auto run_steady = [](int tok_per_round, float rate) {
        AdaptShift s(true, 1.5f, 480, 2);
        std::vector<float> u(4, 0.0f);
        std::vector<double> heat(4, 0.0);
        int64_t hits = 0, routed = 0;
        const int rounds = 1500 / std::max(1, tok_per_round / 6);
        for (int r = 0; r < rounds; ++r) {
            u[0] += rate * (float) tok_per_round;
            hits += (int64_t) (0.85 * tok_per_round * 480);
            routed += (int64_t) tok_per_round * 480;
            (void) s.step(u, heat, 0.98f, hits, routed);
            check(s.last_severity() == 0.0f, "steady state never triggers recovery");
            check(std::fabs(s.mult_gain() - 1.5f) < 1e-5f, "steady state preserves full mult_gain=1.5");
        }
        return u[0];
    };
    const float u_t3 = run_steady(6, 0.5f);    // 2 win x T=3
    const float u_t12 = run_steady(24, 0.5f);  // 2 win x T=12 (suffix draft)
    check(std::fabs(u_t3 - 150.0f) < 1.5f, "T=3 steady state matches 6*0.5/(1-0.98)=150");
    check(std::fabs(u_t12 - u_t3) < 1.5f, "T=12 suffix draft converges to same score as T=3 (no 4x bloat)");

    // 3. Single-hit fluke stays below admission threshold (2.0) even on small T=1 rounds.
    {
        AdaptShift s(true, 1.5f, 480, 2);
        std::vector<float> u = {0.0f, 1.0f};
        std::vector<double> heat(2, 0.0);
        auto snap = s.step(u, heat, 0.98f, 800, 960);  // 2 tokens (k = 1/3)
        check(snap[1] <= 1.0001f && snap[1] < 2.0f, "single hit on T=1 stays below 2.0 admission gate");
    }

    // 4. Phase shift (edit -> thinking): selective stale-victim decay + mult_gain bypass,
    //    while shared active experts stay intact and steady state restores on recovery.
    {
        AdaptShift s(true, 1.5f, 480, 2);
        std::vector<float> u = {0.0f, 0.0f, 0.0f};
        std::vector<double> heat(3, 0.0);
        int64_t hits = 0, routed = 0;

        for (int r = 0; r < 60; ++r) {
            u[0] += 4.0f;   // edit-only (25% of tokens)
            u[1] += 8.0f;   // shared (50% of tokens)
            hits += (int64_t) (0.85 * 16 * 480);
            routed += (int64_t) (16 * 480);
            (void) s.step(u, heat, 0.98f, hits, routed);
        }
        const float edit_peak = u[0];
        const float shared_peak = u[1];
        check(edit_peak > 40.0f && edit_peak < 80.0f, "edit-only score bounded (not 300+)");
        check(s.last_severity() == 0.0f && std::fabs(s.mult_gain() - 1.5f) < 1e-5f, "edit steady state intact");

        s.begin_request();
        int crossover_round = -1;
        for (int r = 1; r <= 6; ++r) {
            u[1] += 2.5f;
            u[2] += 3.5f;
            hits += (int64_t) (0.52 * 5 * 480);
            routed += (int64_t) (5 * 480);
            auto snap = s.step(u, heat, 0.98f, hits, routed);
            check(s.last_severity() > 0.99f, "sharp hit drop triggers full recovery");
            check(s.mult_gain() == 0.0f, "mult_gain bypassed during miss storm");
            check(snap[1] >= shared_peak * 0.92f, "shared active expert preserved during storm");
            if (crossover_round < 0 && snap[2] >= snap[0] + 1.5f) crossover_round = r;
        }
        check(crossover_round > 0 && crossover_round <= 5, "thinking expert overtakes stale edit victim within 5 rounds");
        check(s.req_shift_rounds() == 6 && s.req_rounds() == 6, "diagnostics track shift rounds");

        // Once hit rate returns to 82% over 2 rounds, recovery shuts off cleanly.
        for (int r = 0; r < 2; ++r) {
            u[1] += 2.5f;
            u[2] += 3.5f;
            hits += (int64_t) (0.82 * 5 * 480);
            routed += (int64_t) (5 * 480);
            (void) s.step(u, heat, 0.98f, hits, routed);
        }
        check(s.last_severity() == 0.0f, "recovery turns off once hit rate rebounds");
        check(std::fabs(s.mult_gain() - 1.5f) < 1e-5f, "mult_gain=1.5 restored after recovery");
    }

    // 5. No upward ratchet on noisy steady-state hit rates, and streak cap prevents thrashing on a
    //    sustained lower-locality regime (like wide-T suffix edits at ~70% vs 84% thinking).
    {
        AdaptShift s(true, 1.5f, 480, 2);
        std::vector<float> u(4, 0.0f);
        std::vector<double> heat(4, 0.0);
        int64_t hits = 0, routed = 0;
        for (int r = 0; r < 80; ++r) {
            const float h = (r % 2 == 0) ? 0.88f : 0.72f;  // mean 0.80, oscillating +/- 8 pp
            u[0] += 3.0f;
            hits += (int64_t) (h * 6 * 480);
            routed += (int64_t) (6 * 480);
            (void) s.step(u, heat, 0.98f, hits, routed);
        }
        check(std::fabs(s.baseline_hit() - 0.80f) < 0.03f, "symmetric baseline tracks mean 80% without ratcheting to 90%+");
        check(s.req_shift_rounds() == 0, "normal +/-8pp round noise does not falsely trigger recovery");

        // Enter sustained 66% regime (e.g. wide-T suffix edit): should burst-recover <= 6 rounds, then stop thrashing.
        s.begin_request();
        for (int r = 0; r < 30; ++r) {
            u[1] += 6.0f;
            hits += (int64_t) (0.66f * 16 * 480);
            routed += (int64_t) (16 * 480);
            (void) s.step(u, heat, 0.98f, hits, routed);
        }
        check(s.req_shift_rounds() <= AdaptShift::kMaxShiftStreak, "streak cap stops sustained lower-locality regime from thrashing");
        check(s.last_severity() == 0.0f && std::fabs(s.mult_gain() - 1.5f) < 1e-5f, "steady-state hysteresis restored after regime settles");
    }

    // 6. External rescale keeps delta detection exact.
    {
        AdaptShift s(true, 1.5f, 480, 2);
        std::vector<float> u = {10.0f, 10.0f};
        std::vector<double> heat(2, 0.0);
        (void) s.step(u, heat, 0.98f, 2400, 2880);
        for (float& v : u) v *= 0.25f;
        s.rescale(0.25f);
        u[1] += 3.0f;
        auto snap = s.step(u, heat, 0.98f, 4800, 5760);
        check(snap[1] > snap[0] + 2.5f, "rescale preserves exact delta for new hits");
    }

    std::puts("adapt_shift_test: token invariance, miss-storm recovery, symmetric baseline, streak cap and rescale passed");
    return 0;
}
