#include "floor_seg/postprocess.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

#define REQUIRE(cond)                                                            \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::cerr << "TEST_FAIL " << __FILE__ << ':' << __LINE__ << ": "     \
                      << #cond << '\n';                                          \
            std::exit(1);                                                        \
        }                                                                        \
    } while (false)

int main() {
    using namespace floor_seg;
    PostprocessConfig cfg;
    cfg.width_px = 32;
    cfg.height_px = 24;
    cfg.num_classes = 5;
    cfg.suppress_isolated_floor_specks = true;
    cfg.max_isolated_speck_px = 12U;
    FloorSegPostprocessor pp(cfg);

    const int w = cfg.width_px;
    const int h = cfg.height_px;
    const std::size_t n = static_cast<std::size_t>(w * h);
    const float scale = 0.1F;
    const std::int32_t zp = 10;

    // Initialize all pixels to strong Floor (class 0 = +40, others = -20)
    std::vector<std::int8_t> logits(5U * n, -20);
    for (std::size_t i = 0; i < n; ++i) {
        logits[i] = 40;
    }

    // 1. Test ProbabilitySum: pixel (5, 5) has Floor=10, Rigid=8, Thin=8, Wall=8, Dyn=-30
    // Individual class argmax is Floor (10 > 8), BUT ProbabilitySum(1+2+3) > p(0)!
    const std::size_t ps_idx = static_cast<std::size_t>(5 * w + 5);
    logits[0 * n + ps_idx] = 10;
    logits[1 * n + ps_idx] = 8;
    logits[2 * n + ps_idx] = 8;
    logits[3 * n + ps_idx] = 8;
    logits[4 * n + ps_idx] = -30;

    // Make a 4x4 (16 px > 12 px) obstacle block around (5,5) so speck suppressor preserves it
    for (int y = 5; y < 9; ++y) {
        for (int x = 5; x < 9; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y * w + x);
            if (idx == ps_idx) continue;
            logits[0 * n + idx] = -20;
            logits[1 * n + idx] = 40;
        }
    }

    // 2. Test isolated 12 px interior speck (3x4 at x=16..18, y=8..11) -> MUST be suppressed to Floor!
    for (int y = 8; y < 12; ++y) {
        for (int x = 16; x < 19; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y * w + x);
            logits[0 * n + idx] = -10;
            logits[2 * n + idx] = 30;
        }
    }

    // 3. Test isolated 13 px interior obstacle (3x4 + 1 px at x=22..24, y=8..11 + (25,11)) -> MUST be kept!
    for (int y = 8; y < 12; ++y) {
        for (int x = 22; x < 25; ++x) {
            const std::size_t idx = static_cast<std::size_t>(y * w + x);
            logits[0 * n + idx] = -10;
            logits[2 * n + idx] = 30;
        }
    }
    logits[0 * n + static_cast<std::size_t>(11 * w + 25)] = -10;
    logits[2 * n + static_cast<std::size_t>(11 * w + 25)] = 30;

    // 4. Test 3 px bottom-border obstacle at y=23, x=14..16 -> MUST NOT be suppressed!
    for (int x = 14; x < 17; ++x) {
        const std::size_t idx = static_cast<std::size_t>(23 * w + x);
        logits[0 * n + idx] = -10;
        logits[1 * n + idx] = 30;
    }

    std::vector<std::uint16_t> raw_cls;
    const SemanticMask mask = pp.fromAffineInt8Nchw(logits.data(), logits.size(), scale, zp, &raw_cls);

    // Verify ProbabilitySum numerical accuracy on (5, 5)
    REQUIRE(raw_cls[ps_idx] == 0U);  // Raw 5-class argmax was class 0
    REQUIRE(mask.at(5, 5) == NavLabel::StaticObstacle);  // ProbabilitySum merged 1+2+3 wins!
    const double e0 = std::exp(0.0);
    const double e123 = 3.0 * std::exp(-2.0 * scale);
    const double e4 = std::exp(-40.0 * scale);
    const double expected_conf = e123 / (e0 + e123 + e4);
    REQUIRE(std::abs(static_cast<double>(mask.confidenceAt(5, 5)) - expected_conf) < 1e-4);

    // Verify 12 px interior speck suppressed
    for (int y = 8; y < 12; ++y) {
        for (int x = 16; x < 19; ++x) {
            REQUIRE(mask.at(x, y) == NavLabel::TraversableFloor);
        }
    }
    // Verify 13 px obstacle preserved
    REQUIRE(mask.at(22, 8) == NavLabel::StaticObstacle);
    REQUIRE(mask.at(25, 11) == NavLabel::StaticObstacle);
    // Verify 3 px border-touching obstacle preserved
    REQUIRE(mask.at(15, 23) == NavLabel::StaticObstacle);
    // Verify confidence gating
    REQUIRE(mask.gatedAt(5, 5, 0.90F) == NavLabel::Unknown);
    REQUIRE(mask.gatedAt(5, 5, 0.65F) == NavLabel::StaticObstacle);

    std::cout << "ALL_POSTPROCESS_TESTS_PASSED\n";
    return 0;
}
