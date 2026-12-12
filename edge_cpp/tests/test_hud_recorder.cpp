#include "floor_seg/live_preview_hud_recorder.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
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
    namespace fs = std::filesystem;
    const fs::path tmp_dir = fs::temp_directory_path() / "floor_seg_hud_recorder_test";
    fs::remove_all(tmp_dir);

    // 1. Verify HudCanvasDrawer renders START/STOP buttons and REC border without out-of-bounds access
    std::vector<std::uint8_t> canvas(640U * 384U * 3U, 20U);
    live_hud::HudState st;
    st.recording = true;
    st.clip_index = 1;
    st.rec_frames = 42;
    st.rec_elapsed_s = 3.2;
    st.show_touch_dot = true;
    st.touch_cx = 576;
    st.touch_cy = 96;
    live_hud::HudCanvasDrawer::drawHud(canvas.data(), 640, 640, 384, 512, st);
    // Red recording border pixel at (0, 0) must be bright red
    REQUIRE(canvas[0] > 150 && canvas[1] < 60 && canvas[2] < 60);

    // 2. Verify AsyncForensicRecorder end-to-end async binary write + fsync + session.json
    {
        live_hud::AsyncForensicRecorder rec(tmp_dir.string());
        live_hud::SessionMetadata meta;
        meta.model_path = "test_model.rknn";
        meta.model_sha256 = "0000000000000000000000000000000000000000000000000000000000000000";
        meta.profile = "pp-liteseg-floor5-512x384";
        meta.sensor_name = "sc850sl";
        meta.min_confidence = 0.70;
        REQUIRE(rec.startSession(meta));
        REQUIRE(rec.isRecording());

        for (int i = 0; i < 5; ++i) {
            live_hud::RecordedFrame rf;
            rf.frame_id = static_cast<std::uint64_t>(i + 1);
            rf.timestamp_ns = 1000000LL * (i + 1);
            rf.logits_scale = 0.098F;
            rf.logits_zp = 23;
            rf.rgb.assign(512U * 384U * 3U, static_cast<std::uint8_t>(i * 10));
            rf.logits_i8.assign(5U * 192U * 256U, static_cast<std::int8_t>(i));
            rf.mask_labels.assign(192U * 256U, 1U);
            rf.mask_conf_u8.assign(192U * 256U, 230U);
            rec.enqueue(std::move(rf));
        }
        REQUIRE(rec.stopSession());
        REQUIRE(!rec.isRecording());
    }

    // Verify exact saved file sizes for 5 frames
    int found_clips = 0;
    for (const auto& entry : fs::directory_iterator(tmp_dir)) {
        if (!entry.is_directory()) continue;
        ++found_clips;
        const auto d = entry.path();
        REQUIRE(fs::file_size(d / "frames_rgb_512x384.bin") == 5ULL * 512ULL * 384ULL * 3ULL);
        REQUIRE(fs::file_size(d / "logits_i8_5x192x256.bin") == 5ULL * 5ULL * 192ULL * 256ULL);
        REQUIRE(fs::file_size(d / "masks_u8_2x192x256.bin") == 5ULL * 2ULL * 192ULL * 256ULL);
        std::ifstream jf(d / "session.json");
        std::string content((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
        REQUIRE(content.find("\"status\": \"complete\"") != std::string::npos);
        REQUIRE(content.find("\"frames_saved\": 5") != std::string::npos);
    }
    REQUIRE(found_clips == 1);
    fs::remove_all(tmp_dir);

    std::cout << "ALL_HUD_RECORDER_TESTS_PASSED\n";
    return 0;
}
