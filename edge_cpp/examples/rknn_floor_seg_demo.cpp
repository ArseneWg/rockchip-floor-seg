// Standalone reference RV1126B librknnrt inference loop using FloorSegPostprocessor.
// Build with: cmake -DBUILD_RKNN_DEMO=ON .. (requires Rockchip RV1126B SDK sysroot).
#include "floor_seg/postprocess.hpp"

#include <rknn_api.h>

#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

std::vector<std::uint8_t> readBinaryFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
        throw std::runtime_error("failed to open file: " + path);
    }
    const std::streamsize sz = in.tellg();
    in.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) {
        throw std::runtime_error("failed to read file: " + path);
    }
    return buf;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.rknn> [min_confidence=0.70] [iters=50]\n";
        return 1;
    }
    const std::string model_path = argv[1];
    const float min_conf = argc >= 3 ? std::stof(argv[2]) : 0.70F;
    const int iters = argc >= 4 ? std::stoi(argv[3]) : 50;

    auto model_bytes = readBinaryFile(model_path);
    rknn_context ctx = 0;
    if (rknn_init(&ctx, model_bytes.data(), static_cast<std::uint32_t>(model_bytes.size()), 0, nullptr) != RKNN_SUCC) {
        throw std::runtime_error("rknn_init failed");
    }

    rknn_tensor_attr out_attr{};
    out_attr.index = 0;
    if (rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &out_attr, sizeof(out_attr)) != RKNN_SUCC) {
        rknn_destroy(ctx);
        throw std::runtime_error("rknn_query output attr failed");
    }

    std::vector<std::uint8_t> rgb(512U * 384U * 3U, 128U);
    std::vector<std::int8_t> int8_out(out_attr.n_elems);
    floor_seg::FloorSegPostprocessor postproc;

    double run_sum_ms = 0.0;
    double pp_sum_ms = 0.0;
    for (int i = 0; i < iters; ++i) {
        rknn_input in{};
        in.index = 0;
        in.buf = rgb.data();
        in.size = static_cast<std::uint32_t>(rgb.size());
        in.type = RKNN_TENSOR_UINT8;
        in.fmt = RKNN_TENSOR_NHWC;
        in.pass_through = 0;
        rknn_inputs_set(ctx, 1, &in);

        const auto t0 = std::chrono::steady_clock::now();
        rknn_run(ctx, nullptr);
        const auto t1 = std::chrono::steady_clock::now();

        rknn_output out{};
        out.index = 0;
        out.want_float = 0;  // Native INT8 zero-dequant output!
        out.is_prealloc = 1;
        out.buf = int8_out.data();
        out.size = static_cast<std::uint32_t>(int8_out.size());
        rknn_outputs_get(ctx, 1, &out, nullptr);
        rknn_outputs_release(ctx, 1, &out);

        const auto t2 = std::chrono::steady_clock::now();
        const auto mask = postproc.fromAffineInt8Nchw(
            int8_out.data(), int8_out.size(), out_attr.scale, out_attr.zp);
        const auto t3 = std::chrono::steady_clock::now();

        run_sum_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        pp_sum_ms += std::chrono::duration<double, std::milli>(t3 - t2).count();
        (void)mask.gatedAt(128, 160, min_conf);
    }

    std::cout << "RV1126B_DEMO iters=" << iters
              << " npu_run_mean_ms=" << (run_sum_ms / iters)
              << " postprocess_mean_ms=" << (pp_sum_ms / iters)
              << " min_conf=" << min_conf << '\n';
    rknn_destroy(ctx);
    return 0;
}
