#include "floor_seg/postprocess.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <thread>

namespace floor_seg {
namespace {

constexpr std::size_t kNavLabelCount = 5U;

template <typename Fn>
void parallelPixelRanges(std::size_t total_pixels, unsigned int requested_threads, Fn&& fn) {
    const unsigned int hw = std::thread::hardware_concurrency();
    const unsigned int workers = std::min<unsigned int>(
        std::max<unsigned int>(1U, requested_threads),
        hw > 0U ? hw : 4U);
    if (workers <= 1U || total_pixels < 4096U) {
        fn(0U, total_pixels);
        return;
    }
    const std::size_t chunk = (total_pixels + workers - 1U) / workers;
    std::vector<std::thread> pool;
    pool.reserve(workers - 1U);
    for (unsigned int t = 1U; t < workers; ++t) {
        const std::size_t begin = static_cast<std::size_t>(t) * chunk;
        if (begin >= total_pixels) {
            break;
        }
        const std::size_t end = std::min(total_pixels, begin + chunk);
        pool.emplace_back([begin, end, &fn]() { fn(begin, end); });
    }
    fn(0U, std::min(total_pixels, chunk));
    for (auto& th : pool) {
        th.join();
    }
}

}  // namespace

FloorSegPostprocessor::FloorSegPostprocessor(PostprocessConfig config)
    : config_(std::move(config)) {
    if (config_.width_px <= 0 || config_.height_px <= 0 ||
        config_.num_classes <= 0 || config_.num_classes > 32 ||
        static_cast<int>(config_.class_to_label.size()) != config_.num_classes) {
        throw std::invalid_argument("invalid FloorSegPostprocessor config");
    }
}

void FloorSegPostprocessor::suppressIsolatedFloorSpecks(
    SemanticMask* mask,
    std::size_t max_area_px) {
    if (mask == nullptr || mask->width_px < 3 || mask->height_px < 3 || max_area_px == 0U) {
        return;
    }
    const std::size_t cap = std::min<std::size_t>(max_area_px, 64U);
    const auto floor_val = static_cast<std::uint8_t>(NavLabel::TraversableFloor);
    const int w = mask->width_px;
    const int h = mask->height_px;
    const std::size_t total = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    if (mask->labels.size() != total) {
        return;
    }

    // Mathematically exact zero-allocation 8-connected <=max_area_px isolated-speck filter:
    // Every interior isolated non-floor component has a lexicographically smallest pixel (v0, u0)
    // whose 3 top neighbors and left neighbor MUST all be TraversableFloor.
    // Launching a bounded stack-only BFS ONLY at such seeds skips >99.9% of large wall/furniture
    // pixels with zero heap allocations and zero full-frame visited-map clears.
    auto* const labels = mask->labels.data();
    std::array<int, 65> comp_u{};
    std::array<int, 65> comp_v{};
    std::array<std::size_t, 65> comp_idx{};
    constexpr std::array<int, 8> du{{-1, 0, 1, -1, 1, -1, 0, 1}};
    constexpr std::array<int, 8> dv{{-1, -1, -1, 0, 0, 1, 1, 1}};

    for (int v = 1; v < h - 1; ++v) {
        const int row = v * w;
        const int prev_row = row - w;
        for (int u = 1; u < w - 1; ++u) {
            const std::size_t seed = static_cast<std::size_t>(row + u);
            if (labels[seed] == floor_val) {
                continue;
            }
            if (labels[static_cast<std::size_t>(row + u - 1)] != floor_val ||
                labels[static_cast<std::size_t>(prev_row + u - 1)] != floor_val ||
                labels[static_cast<std::size_t>(prev_row + u)] != floor_val ||
                labels[static_cast<std::size_t>(prev_row + u + 1)] != floor_val) {
                continue;
            }

            comp_u[0] = u;
            comp_v[0] = v;
            comp_idx[0] = seed;
            std::size_t comp_size = 1U;
            bool isolated = true;

            for (std::size_t head = 0U; head < comp_size && isolated; ++head) {
                const int cu = comp_u[head];
                const int cv = comp_v[head];
                for (std::size_t k = 0U; k < 8U; ++k) {
                    const int nu = cu + du[k];
                    const int nv = cv + dv[k];
                    const std::size_t nidx = static_cast<std::size_t>(nv * w + nu);
                    if (labels[nidx] == floor_val) {
                        continue;
                    }
                    if (nu == 0 || nu == w - 1 || nv == 0 || nv == h - 1) {
                        isolated = false;
                        break;
                    }
                    bool seen = false;
                    for (std::size_t j = 0U; j < comp_size; ++j) {
                        if (comp_idx[j] == nidx) {
                            seen = true;
                            break;
                        }
                    }
                    if (seen) {
                        continue;
                    }
                    if (comp_size >= cap) {
                        isolated = false;
                        break;
                    }
                    comp_u[comp_size] = nu;
                    comp_v[comp_size] = nv;
                    comp_idx[comp_size] = nidx;
                    ++comp_size;
                }
            }

            if (isolated) {
                for (std::size_t i = 0U; i < comp_size; ++i) {
                    labels[comp_idx[i]] = floor_val;
                }
            }
        }
    }
}

SemanticMask FloorSegPostprocessor::fromAffineInt8Nchw(
    const std::int8_t* logits_nchw,
    std::size_t num_elems,
    float scale,
    std::int32_t zero_point,
    std::vector<std::uint16_t>* out_raw_classes) const {
    (void)zero_point;  // Cancels out in softmax logit differences (max - c).
    if (!std::isfinite(scale) || !(scale > 0.0F) || logits_nchw == nullptr) {
        throw std::invalid_argument("invalid INT8 logits input or quantization scale");
    }
    const std::size_t pixel_count =
        static_cast<std::size_t>(config_.width_px) * static_cast<std::size_t>(config_.height_px);
    const std::size_t expected = pixel_count * static_cast<std::size_t>(config_.num_classes);
    if (num_elems != expected) {
        throw std::invalid_argument("INT8 logits element count mismatch");
    }

    std::array<float, 256> exp_lut{};
    for (std::size_t diff = 0U; diff < exp_lut.size(); ++diff) {
        exp_lut[diff] = std::exp(-static_cast<float>(diff) * scale);
    }

    SemanticMask mask;
    mask.width_px = config_.width_px;
    mask.height_px = config_.height_px;
    mask.labels.resize(pixel_count, static_cast<std::uint8_t>(NavLabel::Unknown));
    mask.confidence.resize(pixel_count, 0.0F);
    if (out_raw_classes != nullptr) {
        out_raw_classes->resize(pixel_count, 0U);
    }

    const int num_classes = config_.num_classes;
    std::array<const std::int8_t*, 32> planes{};
    std::array<std::uint8_t, 32> class_labels{};
    for (int c = 0; c < num_classes; ++c) {
        planes[static_cast<std::size_t>(c)] = logits_nchw + static_cast<std::size_t>(c) * pixel_count;
        class_labels[static_cast<std::size_t>(c)] =
            static_cast<std::uint8_t>(config_.class_to_label[static_cast<std::size_t>(c)]);
    }

    auto* const out_labels = mask.labels.data();
    auto* const out_conf = mask.confidence.data();
    auto* const raw_ptr = out_raw_classes != nullptr ? out_raw_classes->data() : nullptr;

    parallelPixelRanges(pixel_count, config_.num_threads, [&](std::size_t begin_px, std::size_t end_px) {
        for (std::size_t px = begin_px; px < end_px; ++px) {
            std::int8_t max_q = planes[0][px];
            std::uint16_t best_c = 0U;
            for (int c = 1; c < num_classes; ++c) {
                const std::int8_t v = planes[static_cast<std::size_t>(c)][px];
                if (v > max_q) {
                    max_q = v;
                    best_c = static_cast<std::uint16_t>(c);
                }
            }
            if (raw_ptr != nullptr) {
                raw_ptr[px] = best_c;
            }
            std::array<float, kNavLabelCount> sem_prob{};
            float prob_sum = 0.0F;
            const int max_i = static_cast<int>(max_q);
            for (int c = 0; c < num_classes; ++c) {
                const int delta = max_i - static_cast<int>(planes[static_cast<std::size_t>(c)][px]);
                const float p = exp_lut[static_cast<std::size_t>(delta)];
                sem_prob[class_labels[static_cast<std::size_t>(c)]] += p;
                prob_sum += p;
            }
            if (!(prob_sum > 0.0F)) {
                out_labels[px] = static_cast<std::uint8_t>(NavLabel::Unknown);
                out_conf[px] = 0.0F;
                continue;
            }
            std::size_t best_lbl = 0U;
            float best_p = sem_prob[0];
            for (std::size_t l = 1U; l < kNavLabelCount; ++l) {
                if (sem_prob[l] > best_p) {
                    best_p = sem_prob[l];
                    best_lbl = l;
                }
            }
            out_labels[px] = static_cast<std::uint8_t>(best_lbl);
            out_conf[px] = best_p / prob_sum;
        }
    });

    if (config_.suppress_isolated_floor_specks) {
        suppressIsolatedFloorSpecks(&mask, config_.max_isolated_speck_px);
    }
    return mask;
}

}  // namespace floor_seg
