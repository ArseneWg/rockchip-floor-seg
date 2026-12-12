#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace floor_seg {

enum class NavLabel : std::uint8_t {
    Unknown = 0,
    TraversableFloor = 1,
    StaticObstacle = 2,
    DynamicObject = 3,
    DropOrStair = 4,
};

struct PostprocessConfig {
    int width_px = 256;
    int height_px = 192;
    int num_classes = 5;
    std::vector<NavLabel> class_to_label = {
        NavLabel::TraversableFloor,  // 0: traversable_floor
        NavLabel::StaticObstacle,    // 1: rigid_obstacle
        NavLabel::StaticObstacle,    // 2: thin_hazard
        NavLabel::StaticObstacle,    // 3: wall_background
        NavLabel::DynamicObject,     // 4: dynamic_person_pet
    };
    bool suppress_isolated_floor_specks = true;
    std::size_t max_isolated_speck_px = 12U;
    unsigned int num_threads = 4U;
};

struct SemanticMask {
    int width_px = 0;
    int height_px = 0;
    std::vector<std::uint8_t> labels;  // NavLabel values
    std::vector<float> confidence;     // ProbabilitySum confidence in [0, 1]

    NavLabel at(int x, int y) const {
        return static_cast<NavLabel>(labels[static_cast<std::size_t>(y * width_px + x)]);
    }

    float confidenceAt(int x, int y) const {
        return confidence[static_cast<std::size_t>(y * width_px + x)];
    }

    NavLabel gatedAt(int x, int y, float min_confidence) const {
        const std::size_t idx = static_cast<std::size_t>(y * width_px + x);
        return confidence[idx] >= min_confidence
            ? static_cast<NavLabel>(labels[idx])
            : NavLabel::Unknown;
    }
};

/**
 * High-performance RV1126B ARM64 segmentation postprocessor:
 *   1. 256-entry exp(-delta * scale) float LUT directly over native INT8 NCHW logits
 *      (eliminates per-pixel std::exp() and float dequantization overhead).
 *   2. Exact ProbabilitySum reduction (Class 1+2+3 summed into StaticObstacle probability).
 *   3. Multi-threaded parallel pixel-range execution (4-core ARM Cortex-A53 tuned).
 *   4. Zero-allocation lexicographic-seed bounded stack BFS suppressing isolated <=12 px
 *      interior non-floor specks while preserving all border-touching & >12 px obstacles.
 */
class FloorSegPostprocessor {
public:
    explicit FloorSegPostprocessor(PostprocessConfig config = PostprocessConfig{});

    SemanticMask fromAffineInt8Nchw(
        const std::int8_t* logits_nchw,
        std::size_t num_elems,
        float scale,
        std::int32_t zero_point,
        std::vector<std::uint16_t>* out_raw_classes = nullptr) const;

    static void suppressIsolatedFloorSpecks(
        SemanticMask* mask,
        std::size_t max_area_px = 12U);

private:
    PostprocessConfig config_;
};

}  // namespace floor_seg
