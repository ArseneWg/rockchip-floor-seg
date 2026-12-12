#pragma once

#include <linux/input.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <deque>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace live_hud {

using Clock = std::chrono::steady_clock;

enum class TouchAction {
    None = 0,
    Start = 1,
    Stop = 2,
};

struct TouchEvent {
    bool valid = false;
    int raw_x = 0;
    int raw_y = 0;
    int screen_x = 0;
    int screen_y = 0;
    int canvas_x = 0;
    int canvas_y = 0;
    TouchAction action = TouchAction::None;
};

struct DisplayGeometry {
    int panel_w = 1080;
    int panel_h = 1920;
    int disp_x = 0;
    int disp_y = 0;
    int disp_w = 1072;
    int disp_h = 1792;
    int canvas_w = 640;
    int canvas_h = 384;
    int cam_w = 512;
    int cam_h = 384;
    int rotation = 90;
};

class TouchInputMonitor {
public:
    ~TouchInputMonitor() {
        closeDevice();
    }

    bool openAutoOrPath(
        const std::string& requested_path,
        bool invert_x = false,
        bool invert_y = false) {
        closeDevice();
        invert_x_ = invert_x;
        invert_y_ = invert_y;

        std::vector<std::string> candidates;
        if (!requested_path.empty()) {
            candidates.push_back(requested_path);
        } else {
            for (int i = 0; i < 16; ++i) {
                candidates.push_back("/dev/input/event" + std::to_string(i));
            }
        }

        for (const auto& path : candidates) {
            const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
            if (fd < 0) {
                continue;
            }
            char name[128] = {0};
            (void)::ioctl(fd, EVIOCGNAME(sizeof(name) - 1), name);

            input_absinfo abs_x{};
            input_absinfo abs_y{};
            bool ok_x = (::ioctl(fd, EVIOCGABS(ABS_MT_POSITION_X), &abs_x) == 0) &&
                        (abs_x.maximum > abs_x.minimum);
            bool ok_y = (::ioctl(fd, EVIOCGABS(ABS_MT_POSITION_Y), &abs_y) == 0) &&
                        (abs_y.maximum > abs_y.minimum);
            if (!ok_x || !ok_y) {
                ok_x = (::ioctl(fd, EVIOCGABS(ABS_X), &abs_x) == 0) &&
                       (abs_x.maximum > abs_x.minimum);
                ok_y = (::ioctl(fd, EVIOCGABS(ABS_Y), &abs_y) == 0) &&
                       (abs_y.maximum > abs_y.minimum);
            }
            if (!ok_x || !ok_y) {
                ::close(fd);
                continue;
            }
            fd_ = fd;
            device_path_ = path;
            device_name_ = name;
            min_x_ = abs_x.minimum;
            max_x_ = abs_x.maximum;
            min_y_ = abs_y.minimum;
            max_y_ = abs_y.maximum;
            std::cout << "TOUCH_DEVICE path=" << device_path_
                      << " name=\"" << device_name_ << "\""
                      << " x=[" << min_x_ << ".." << max_x_ << "]"
                      << " y=[" << min_y_ << ".." << max_y_ << "]"
                      << " invert=(" << (invert_x_ ? 1 : 0) << "," << (invert_y_ ? 1 : 0) << ")\n";
            return true;
        }
        std::cerr << "TOUCH_DEVICE_WARNING no absolute touchscreen device found\n";
        return false;
    }

    void closeDevice() {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool isOpen() const {
        return fd_ >= 0;
    }

    TouchEvent poll(const DisplayGeometry& geom) {
        TouchEvent result;
        if (fd_ < 0) {
            return result;
        }
        input_event ev{};
        while (true) {
            const ssize_t n = ::read(fd_, &ev, sizeof(ev));
            if (n != static_cast<ssize_t>(sizeof(ev))) {
                break;
            }
            if (ev.type == EV_ABS) {
                if (ev.code == ABS_MT_POSITION_X || ev.code == ABS_X) {
                    cur_x_ = ev.value;
                    has_x_ = true;
                } else if (ev.code == ABS_MT_POSITION_Y || ev.code == ABS_Y) {
                    cur_y_ = ev.value;
                    has_y_ = true;
                } else if (ev.code == ABS_MT_TRACKING_ID) {
                    finger_down_ = (ev.value >= 0);
                }
            } else if (ev.type == EV_KEY && ev.code == BTN_TOUCH) {
                finger_down_ = (ev.value != 0);
            } else if (ev.type == EV_SYN && ev.code == SYN_REPORT) {
                if (finger_down_ && !was_down_ && has_x_ && has_y_) {
                    const auto now = Clock::now();
                    const auto since_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                        now - last_tap_time_).count();
                    if (!has_last_tap_ || since_ms >= 350) {
                        has_last_tap_ = true;
                        last_tap_time_ = now;
                        result = mapTouch(cur_x_, cur_y_, geom);
                    }
                }
                was_down_ = finger_down_;
            }
        }
        return result;
    }

private:
    TouchEvent mapTouch(int raw_x, int raw_y, const DisplayGeometry& g) const {
        TouchEvent t;
        t.valid = true;
        t.raw_x = raw_x;
        t.raw_y = raw_y;

        double nx = static_cast<double>(raw_x - min_x_) /
                    static_cast<double>(std::max(1, max_x_ - min_x_));
        double ny = static_cast<double>(raw_y - min_y_) /
                    static_cast<double>(std::max(1, max_y_ - min_y_));
        nx = std::clamp(nx, 0.0, 1.0);
        ny = std::clamp(ny, 0.0, 1.0);
        if (invert_x_) {
            nx = 1.0 - nx;
        }
        if (invert_y_) {
            ny = 1.0 - ny;
        }

        t.screen_x = static_cast<int>(std::round(nx * static_cast<double>(g.panel_w - 1)));
        t.screen_y = static_cast<int>(std::round(ny * static_cast<double>(g.panel_h - 1)));

        // Map panel pixel into display rect normalized [0..1] (clamp slightly outside bezel).
        const double u = std::clamp(
            static_cast<double>(t.screen_x - g.disp_x) / static_cast<double>(std::max(1, g.disp_w)),
            0.0, 1.0);
        const double v = std::clamp(
            static_cast<double>(t.screen_y - g.disp_y) / static_cast<double>(std::max(1, g.disp_h)),
            0.0, 1.0);

        double cx_f = 0.0;
        double cy_f = 0.0;
        if (g.rotation == 90) {
            cx_f = v * static_cast<double>(g.canvas_w);
            cy_f = (1.0 - u) * static_cast<double>(g.canvas_h);
        } else if (g.rotation == 180) {
            cx_f = (1.0 - u) * static_cast<double>(g.canvas_w);
            cy_f = (1.0 - v) * static_cast<double>(g.canvas_h);
        } else if (g.rotation == 270) {
            cx_f = (1.0 - v) * static_cast<double>(g.canvas_w);
            cy_f = u * static_cast<double>(g.canvas_h);
        } else {
            cx_f = u * static_cast<double>(g.canvas_w);
            cy_f = v * static_cast<double>(g.canvas_h);
        }

        t.canvas_x = std::clamp(static_cast<int>(std::round(cx_f)), 0, g.canvas_w - 1);
        t.canvas_y = std::clamp(static_cast<int>(std::round(cy_f)), 0, g.canvas_h - 1);

        // Hit-test generous right-side HUD column (cx >= cam_w - 6): top half = START, bottom half = STOP.
        if (g.canvas_w > g.cam_w && t.canvas_x >= (g.cam_w - 6)) {
            if (t.canvas_y < g.canvas_h / 2) {
                t.action = TouchAction::Start;
            } else {
                t.action = TouchAction::Stop;
            }
        }
        return t;
    }

    int fd_ = -1;
    std::string device_path_;
    std::string device_name_;
    int min_x_ = 0;
    int max_x_ = 720;
    int min_y_ = 0;
    int max_y_ = 1280;
    bool invert_x_ = false;
    bool invert_y_ = false;
    int cur_x_ = 0;
    int cur_y_ = 0;
    bool has_x_ = false;
    bool has_y_ = false;
    bool finger_down_ = false;
    bool was_down_ = false;
    bool has_last_tap_ = false;
    Clock::time_point last_tap_time_{};
};

// Minimal crisp 5x7 uppercase bitmap font (row-major 7 rows, 5 LSB bits MSB-left).
inline std::array<std::uint8_t, 7> glyph5x7(char ch) {
    if (ch >= 'a' && ch <= 'z') {
        ch = static_cast<char>(ch - 'a' + 'A');
    }
    switch (ch) {
        case '0': return {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E};
        case '1': return {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E};
        case '2': return {0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F};
        case '3': return {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E};
        case '4': return {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02};
        case '5': return {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E};
        case '6': return {0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E};
        case '7': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08};
        case '8': return {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E};
        case '9': return {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C};
        case 'A': return {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
        case 'B': return {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E};
        case 'C': return {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E};
        case 'D': return {0x1C, 0x12, 0x11, 0x11, 0x11, 0x12, 0x1C};
        case 'E': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F};
        case 'F': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10};
        case 'G': return {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F};
        case 'H': return {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
        case 'I': return {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E};
        case 'K': return {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11};
        case 'L': return {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F};
        case 'M': return {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11};
        case 'N': return {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11};
        case 'O': return {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
        case 'P': return {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10};
        case 'R': return {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11};
        case 'S': return {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E};
        case 'T': return {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
        case 'U': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
        case 'V': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04};
        case 'W': return {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11};
        case 'X': return {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11};
        case 'Y': return {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04};
        case ':': return {0x00, 0x04, 0x04, 0x00, 0x04, 0x04, 0x00};
        case '#': return {0x0A, 0x0A, 0x1F, 0x0A, 0x1F, 0x0A, 0x0A};
        case '.': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C};
        case '-': return {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00};
        case '/': return {0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10};
        case '!': return {0x04, 0x04, 0x04, 0x04, 0x04, 0x00, 0x04};
        default:  return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    }
}

struct HudState {
    bool recording = false;
    int clip_index = 0;
    int saved_clips = 0;
    std::uint64_t rec_frames = 0;
    std::uint64_t dropped_frames = 0;
    double rec_elapsed_s = 0.0;
    std::string banner_text;
    bool show_touch_dot = false;
    int touch_cx = 0;
    int touch_cy = 0;
};

class HudCanvasDrawer {
public:
    static void fillRect(
        std::uint8_t* rgb,
        int stride_w,
        int canvas_h,
        int x0,
        int y0,
        int w,
        int h,
        std::array<std::uint8_t, 3> c,
        int alpha = 255) {
        const int x1 = std::min(stride_w, x0 + w);
        const int y1 = std::min(canvas_h, y0 + h);
        x0 = std::max(0, x0);
        y0 = std::max(0, y0);
        for (int y = y0; y < y1; ++y) {
            std::uint8_t* row = rgb + static_cast<std::size_t>(y) * static_cast<std::size_t>(stride_w) * 3U;
            for (int x = x0; x < x1; ++x) {
                std::uint8_t* p = row + static_cast<std::size_t>(x) * 3U;
                if (alpha >= 255) {
                    p[0] = c[0];
                    p[1] = c[1];
                    p[2] = c[2];
                } else {
                    const int inv = 255 - alpha;
                    p[0] = static_cast<std::uint8_t>((p[0] * inv + c[0] * alpha + 127) / 255);
                    p[1] = static_cast<std::uint8_t>((p[1] * inv + c[1] * alpha + 127) / 255);
                    p[2] = static_cast<std::uint8_t>((p[2] * inv + c[2] * alpha + 127) / 255);
                }
            }
        }
    }

    static void strokeRect(
        std::uint8_t* rgb,
        int stride_w,
        int canvas_h,
        int x0,
        int y0,
        int w,
        int h,
        int thickness,
        std::array<std::uint8_t, 3> c) {
        fillRect(rgb, stride_w, canvas_h, x0, y0, w, thickness, c);
        fillRect(rgb, stride_w, canvas_h, x0, y0 + h - thickness, w, thickness, c);
        fillRect(rgb, stride_w, canvas_h, x0, y0, thickness, h, c);
        fillRect(rgb, stride_w, canvas_h, x0 + w - thickness, y0, thickness, h, c);
    }

    static void drawText(
        std::uint8_t* rgb,
        int stride_w,
        int canvas_h,
        int x,
        int y,
        const std::string& text,
        int scale,
        std::array<std::uint8_t, 3> c) {
        int cur_x = x;
        for (char ch : text) {
            const auto g = glyph5x7(ch);
            for (int row = 0; row < 7; ++row) {
                for (int col = 0; col < 5; ++col) {
                    if ((g[static_cast<std::size_t>(row)] & (1U << (4 - col))) != 0U) {
                        fillRect(rgb, stride_w, canvas_h, cur_x + col * scale, y + row * scale, scale, scale, c);
                    }
                }
            }
            cur_x += 6 * scale;
        }
    }

    static void drawTextCentered(
        std::uint8_t* rgb,
        int stride_w,
        int canvas_h,
        int box_x,
        int box_y,
        int box_w,
        int box_h,
        const std::string& text,
        int scale,
        std::array<std::uint8_t, 3> c) {
        const int tw = static_cast<int>(text.size()) * 6 * scale - scale;
        const int th = 7 * scale;
        const int tx = box_x + (box_w - tw) / 2;
        const int ty = box_y + (box_h - th) / 2;
        drawText(rgb, stride_w, canvas_h, tx, ty, text, scale, c);
    }

    static void drawHud(
        std::uint8_t* rgb,
        int stride_w,
        int canvas_w,
        int canvas_h,
        int cam_w,
        const HudState& st) {
        if (canvas_w <= cam_w) {
            return;
        }
        const int bar_x = cam_w;
        const int bar_w = canvas_w - cam_w;

        // Dark slate panel background for right-side control bar.
        fillRect(rgb, stride_w, canvas_h, bar_x, 0, bar_w, canvas_h, {18, 22, 28});
        fillRect(rgb, stride_w, canvas_h, bar_x, 0, 2, canvas_h, {90, 100, 115});

        const int pad = 8;
        const int btn_x = bar_x + pad;
        const int btn_w = bar_w - pad * 2;
        const int btn_h = (canvas_h - pad * 3) / 2;
        const int start_y = pad;
        const int stop_y = pad * 2 + btn_h;

        // START button (top half)
        const std::array<std::uint8_t, 3> start_bg =
            st.recording ? std::array<std::uint8_t, 3>{28, 88, 48} : std::array<std::uint8_t, 3>{26, 175, 76};
        const std::array<std::uint8_t, 3> start_border =
            st.recording ? std::array<std::uint8_t, 3>{70, 140, 90} : std::array<std::uint8_t, 3>{150, 255, 180};
        fillRect(rgb, stride_w, canvas_h, btn_x, start_y, btn_w, btn_h, start_bg);
        strokeRect(rgb, stride_w, canvas_h, btn_x, start_y, btn_w, btn_h, 3, start_border);
        if (st.recording) {
            drawTextCentered(rgb, stride_w, canvas_h, btn_x, start_y + 34, btn_w, 30, "REC", 3, {255, 255, 255});
            drawTextCentered(rgb, stride_w, canvas_h, btn_x, start_y + 84, btn_w, 28, "ON", 3, {180, 255, 195});
        } else {
            drawTextCentered(rgb, stride_w, canvas_h, btn_x, start_y + 36, btn_w, 30, "START", 3, {255, 255, 255});
            drawTextCentered(rgb, stride_w, canvas_h, btn_x, start_y + 90, btn_w, 24, "REC", 2, {220, 255, 225});
        }

        // STOP button (bottom half)
        const std::array<std::uint8_t, 3> stop_bg =
            st.recording ? std::array<std::uint8_t, 3>{215, 42, 42} : std::array<std::uint8_t, 3>{82, 36, 40};
        const std::array<std::uint8_t, 3> stop_border =
            st.recording ? std::array<std::uint8_t, 3>{255, 180, 180} : std::array<std::uint8_t, 3>{125, 70, 74};
        fillRect(rgb, stride_w, canvas_h, btn_x, stop_y, btn_w, btn_h, stop_bg);
        strokeRect(rgb, stride_w, canvas_h, btn_x, stop_y, btn_w, btn_h, 3, stop_border);
        drawTextCentered(rgb, stride_w, canvas_h, btn_x, stop_y + 36, btn_w, 30, "STOP", 3,
                         st.recording ? std::array<std::uint8_t, 3>{255, 255, 255}
                                      : std::array<std::uint8_t, 3>{185, 165, 165});
        drawTextCentered(rgb, stride_w, canvas_h, btn_x, stop_y + 90, btn_w, 24, "SAVE", 2,
                         st.recording ? std::array<std::uint8_t, 3>{255, 225, 225}
                                      : std::array<std::uint8_t, 3>{150, 130, 130});

        // Recording border around camera frame
        if (st.recording) {
            const bool blink = (static_cast<int>(st.rec_elapsed_s * 2.0) % 2) == 0;
            const std::array<std::uint8_t, 3> border_c =
                blink ? std::array<std::uint8_t, 3>{255, 35, 35} : std::array<std::uint8_t, 3>{170, 20, 20};
            strokeRect(rgb, stride_w, canvas_h, 0, 0, cam_w, canvas_h, 4, border_c);
        }

        // Top-left status pill over camera area
        std::ostringstream oss;
        if (st.recording) {
            const int total_s = static_cast<int>(st.rec_elapsed_s);
            const int mm = total_s / 60;
            const int ss = total_s % 60;
            oss << "REC #" << std::setw(2) << std::setfill('0') << st.clip_index
                << " " << std::setw(2) << mm << ":" << std::setw(2) << ss
                << " " << st.rec_frames << "F";
            if (st.dropped_frames > 0) {
                oss << " D:" << st.dropped_frames;
            }
        } else if (!st.banner_text.empty()) {
            oss << st.banner_text;
        } else {
            oss << "READY  CLIPS:" << std::setw(2) << std::setfill('0') << st.saved_clips;
        }
        const std::string status_str = oss.str();
        const int pill_w = std::min(cam_w - 16, static_cast<int>(status_str.size()) * 12 + 34);
        fillRect(rgb, stride_w, canvas_h, 8, 8, pill_w, 26, {12, 16, 22}, 205);
        strokeRect(rgb, stride_w, canvas_h, 8, 8, pill_w, 26, 1,
                   st.recording ? std::array<std::uint8_t, 3>{255, 70, 70}
                                : std::array<std::uint8_t, 3>{90, 210, 140});
        // Status indicator dot
        const bool dot_on = !st.recording || ((static_cast<int>(st.rec_elapsed_s * 2.0) % 2) == 0);
        if (dot_on) {
            fillRect(rgb, stride_w, canvas_h, 15, 16, 10, 10,
                     st.recording ? std::array<std::uint8_t, 3>{255, 45, 45}
                                  : std::array<std::uint8_t, 3>{60, 235, 110});
        }
        drawText(rgb, stride_w, canvas_h, 31, 14, status_str, 2, {255, 255, 255});

        // Visual touch feedback crosshair
        if (st.show_touch_dot) {
            fillRect(rgb, stride_w, canvas_h, st.touch_cx - 10, st.touch_cy - 1, 21, 3, {255, 255, 255});
            fillRect(rgb, stride_w, canvas_h, st.touch_cx - 1, st.touch_cy - 10, 3, 21, {255, 255, 255});
            strokeRect(rgb, stride_w, canvas_h, st.touch_cx - 8, st.touch_cy - 8, 17, 17, 2, {255, 235, 40});
        }
    }
};

struct RecordedFrame {
    std::uint64_t frame_id = 0;
    std::int64_t timestamp_ns = 0;
    float logits_scale = 0.0F;
    std::int32_t logits_zp = 0;
    double run_ms = 0.0;
    double pp_ms = 0.0;
    double floor_pct = 0.0;
    double static_pct = 0.0;
    double dyn_pct = 0.0;
    double unk_pct = 0.0;
    std::vector<std::uint8_t> rgb;         // 512x384x3
    std::vector<std::int8_t> logits_i8;    // 5x192x256
    std::vector<std::uint8_t> mask_labels; // 192x256
    std::vector<std::uint8_t> mask_conf_u8;// 192x256 (0..255)
};

struct SessionMetadata {
    std::string model_path;
    std::string model_sha256;
    std::string profile;
    std::string sensor_name;
    int input_w = 512;
    int input_h = 384;
    int mask_w = 256;
    int mask_h = 192;
    int num_classes = 5;
    double min_confidence = 0.70;
    bool nav_view = true;
};

class AsyncForensicRecorder {
public:
    explicit AsyncForensicRecorder(std::string root_dir)
        : root_dir_(std::move(root_dir)) {
        if (!root_dir_.empty()) {
            mkdirRecursive(root_dir_);
        }
    }

    ~AsyncForensicRecorder() {
        stopSession();
    }

    bool startSession(const SessionMetadata& meta) {
        if (root_dir_.empty()) {
            return false;
        }
        std::unique_lock<std::mutex> lock(mu_);
        if (active_) {
            return false;
        }
        if (freeBytes(root_dir_) < kMinFreeBytes) {
            std::cerr << "RECORDER_ERROR low disk space (<2GB) in " << root_dir_ << '\n';
            return false;
        }
        ++clip_seq_;
        meta_ = meta;

        const std::time_t now_t = std::time(nullptr);
        std::tm tm_buf{};
        gmtime_r(&now_t, &tm_buf);
        struct stat st_exist{};
        while (true) {
            std::ostringstream name;
            name << "rec_"
                 << std::put_time(&tm_buf, "%Y%m%d_%H%M%S")
                 << "_" << std::setw(2) << std::setfill('0') << clip_seq_;
            session_dir_ = root_dir_ + "/" + name.str();
            if (::stat(session_dir_.c_str(), &st_exist) != 0) {
                break;
            }
            ++clip_seq_;
        }
        mkdirRecursive(session_dir_);

        fp_rgb_ = std::fopen((session_dir_ + "/frames_rgb_512x384.bin").c_str(), "wb");
        fp_logits_ = std::fopen((session_dir_ + "/logits_i8_5x192x256.bin").c_str(), "wb");
        fp_masks_ = std::fopen((session_dir_ + "/masks_u8_2x192x256.bin").c_str(), "wb");
        fp_jsonl_ = std::fopen((session_dir_ + "/frames.jsonl").c_str(), "wb");
        if (!fp_rgb_ || !fp_logits_ || !fp_masks_ || !fp_jsonl_) {
            closeFilesLocked();
            std::cerr << "RECORDER_ERROR failed to open session files in " << session_dir_ << '\n';
            return false;
        }
        std::setvbuf(fp_rgb_, nullptr, _IOFBF, 65536);
        std::setvbuf(fp_logits_, nullptr, _IOFBF, 65536);
        std::setvbuf(fp_masks_, nullptr, _IOFBF, 65536);

        frames_saved_ = 0;
        frames_dropped_ = 0;
        queue_.clear();
        stop_requested_ = false;
        active_ = true;
        start_time_ = Clock::now();
        writeSessionJsonLocked("recording", 0.0);

        worker_ = std::thread(&AsyncForensicRecorder::workerLoop, this);
        std::cout << "RECORD_START clip=#" << clip_seq_ << " dir=" << session_dir_ << '\n';
        return true;
    }

    void enqueue(RecordedFrame&& frame) {
        std::lock_guard<std::mutex> lock(mu_);
        if (!active_) {
            return;
        }
        if (frames_saved_ + queue_.size() >= kMaxFramesPerClip) {
            stop_requested_ = true;
            cv_.notify_one();
            return;
        }
        if (queue_.size() >= kMaxQueueFrames) {
            ++frames_dropped_;
            return;
        }
        queue_.push_back(std::move(frame));
        cv_.notify_one();
    }

    bool stopSession() {
        std::thread to_join;
        std::string finished_dir;
        std::uint64_t saved = 0;
        std::uint64_t dropped = 0;
        int seq = 0;
        {
            std::unique_lock<std::mutex> lock(mu_);
            if (!active_ && !worker_.joinable()) {
                return false;
            }
            active_ = false;
            stop_requested_ = true;
            to_join = std::move(worker_);
        }
        cv_.notify_all();
        if (to_join.joinable()) {
            to_join.join();
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            const double dur = std::chrono::duration<double>(Clock::now() - start_time_).count();
            saved = frames_saved_;
            dropped = frames_dropped_;
            seq = clip_seq_;
            finished_dir = session_dir_;
            if (fp_rgb_ || fp_logits_ || fp_masks_ || fp_jsonl_) {
                closeFilesLocked();
                writeSessionJsonLocked("complete", dur);
                ++saved_clips_;
            }
            std::ostringstream bn;
            bn << "SAVED #" << std::setw(2) << std::setfill('0') << seq << " " << saved << "F";
            last_banner_ = bn.str();
            last_banner_until_ = Clock::now() + std::chrono::seconds(5);
        }
        std::cout << "RECORD_STOP clip=#" << seq << " frames=" << saved
                  << " dropped=" << dropped << " dir=" << finished_dir << '\n';
        return true;
    }

    void pollAutoStop() {
        bool need_stop = false;
        {
            std::lock_guard<std::mutex> lock(mu_);
            if (active_ && stop_requested_) {
                need_stop = true;
            }
        }
        if (need_stop) {
            stopSession();
        }
    }

    bool isRecording() const {
        std::lock_guard<std::mutex> lock(mu_);
        return active_;
    }

    HudState hudState() const {
        std::lock_guard<std::mutex> lock(mu_);
        HudState s;
        s.recording = active_;
        s.clip_index = clip_seq_;
        s.saved_clips = saved_clips_;
        s.rec_frames = frames_saved_;
        s.dropped_frames = frames_dropped_;
        if (active_) {
            s.rec_elapsed_s = std::chrono::duration<double>(Clock::now() - start_time_).count();
        } else if (Clock::now() < last_banner_until_) {
            s.banner_text = last_banner_;
        }
        return s;
    }

private:
    static constexpr std::size_t kMaxQueueFrames = 16U;
    static constexpr std::uint64_t kMaxFramesPerClip = 6000U;
    static constexpr std::uint64_t kMinFreeBytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;

    static void mkdirRecursive(const std::string& dir) {
        std::string cur;
        for (std::size_t i = 0; i < dir.size(); ++i) {
            cur.push_back(dir[i]);
            if (dir[i] == '/' && cur.size() > 1U) {
                (void)::mkdir(cur.c_str(), 0755);
            }
        }
        if (!cur.empty()) {
            (void)::mkdir(cur.c_str(), 0755);
        }
    }

    static std::uint64_t freeBytes(const std::string& path) {
        struct statvfs st{};
        if (::statvfs(path.c_str(), &st) != 0) {
            return 0ULL;
        }
        return static_cast<std::uint64_t>(st.f_bavail) * static_cast<std::uint64_t>(st.f_frsize);
    }

    void closeFilesLocked() {
        auto flush_close = [](std::FILE*& fp) {
            if (fp != nullptr) {
                std::fflush(fp);
                (void)::fsync(::fileno(fp));
                std::fclose(fp);
                fp = nullptr;
            }
        };
        flush_close(fp_rgb_);
        flush_close(fp_logits_);
        flush_close(fp_masks_);
        flush_close(fp_jsonl_);
    }

    void writeSessionJsonLocked(const char* status, double duration_s) const {
        if (session_dir_.empty()) {
            return;
        }
        std::FILE* f = std::fopen((session_dir_ + "/session.json").c_str(), "wb");
        if (!f) {
            return;
        }
        std::fprintf(
            f,
            "{\n"
            "  \"status\": \"%s\",\n"
            "  \"clip_index\": %d,\n"
            "  \"model_path\": \"%s\",\n"
            "  \"model_sha256\": \"%s\",\n"
            "  \"profile\": \"%s\",\n"
            "  \"sensor_name\": \"%s\",\n"
            "  \"input_w\": %d,\n"
            "  \"input_h\": %d,\n"
            "  \"mask_w\": %d,\n"
            "  \"mask_h\": %d,\n"
            "  \"num_classes\": %d,\n"
            "  \"min_confidence\": %.4f,\n"
            "  \"nav_view\": %s,\n"
            "  \"frames_saved\": %llu,\n"
            "  \"frames_dropped\": %llu,\n"
            "  \"duration_s\": %.3f,\n"
            "  \"files\": {\n"
            "    \"rgb\": \"frames_rgb_512x384.bin\",\n"
            "    \"logits_i8\": \"logits_i8_5x192x256.bin\",\n"
            "    \"masks_u8\": \"masks_u8_2x192x256.bin\",\n"
            "    \"frames_jsonl\": \"frames.jsonl\"\n"
            "  }\n"
            "}\n",
            status,
            clip_seq_,
            meta_.model_path.c_str(),
            meta_.model_sha256.c_str(),
            meta_.profile.c_str(),
            meta_.sensor_name.c_str(),
            meta_.input_w,
            meta_.input_h,
            meta_.mask_w,
            meta_.mask_h,
            meta_.num_classes,
            meta_.min_confidence,
            meta_.nav_view ? "true" : "false",
            static_cast<unsigned long long>(frames_saved_),
            static_cast<unsigned long long>(frames_dropped_),
            duration_s);
        std::fflush(f);
        (void)::fsync(::fileno(f));
        std::fclose(f);
    }

    void workerLoop() {
        while (true) {
            RecordedFrame item;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [&]() { return !queue_.empty() || stop_requested_; });
                if (queue_.empty() && stop_requested_) {
                    break;
                }
                item = std::move(queue_.front());
                queue_.pop_front();
            }

            const std::uint64_t idx = frames_saved_;
            bool ok = true;
            if (!item.rgb.empty()) {
                ok = ok && (std::fwrite(item.rgb.data(), 1, item.rgb.size(), fp_rgb_) == item.rgb.size());
            }
            if (!item.logits_i8.empty()) {
                ok = ok && (std::fwrite(item.logits_i8.data(), 1, item.logits_i8.size(), fp_logits_) == item.logits_i8.size());
            }
            if (!item.mask_labels.empty() && !item.mask_conf_u8.empty()) {
                ok = ok && (std::fwrite(item.mask_labels.data(), 1, item.mask_labels.size(), fp_masks_) == item.mask_labels.size());
                ok = ok && (std::fwrite(item.mask_conf_u8.data(), 1, item.mask_conf_u8.size(), fp_masks_) == item.mask_conf_u8.size());
            }
            if (ok) {
                std::fprintf(
                    fp_jsonl_,
                    "{\"idx\":%llu,\"frame_id\":%llu,\"ts_ns\":%lld,\"scale\":%.8f,\"zp\":%d,"
                    "\"run_ms\":%.2f,\"pp_ms\":%.2f,\"floor_pct\":%.2f,\"static_pct\":%.2f,"
                    "\"dyn_pct\":%.2f,\"unk_pct\":%.2f}\n",
                    static_cast<unsigned long long>(idx),
                    static_cast<unsigned long long>(item.frame_id),
                    static_cast<long long>(item.timestamp_ns),
                    item.logits_scale,
                    item.logits_zp,
                    item.run_ms,
                    item.pp_ms,
                    item.floor_pct,
                    item.static_pct,
                    item.dyn_pct,
                    item.unk_pct);
                std::lock_guard<std::mutex> lock(mu_);
                ++frames_saved_;
                if ((frames_saved_ % 30U) == 0U && freeBytes(root_dir_) < kMinFreeBytes) {
                    std::cerr << "RECORDER_WARN disk free < 2GB, auto-stopping clip\n";
                    stop_requested_ = true;
                }
            } else {
                std::cerr << "RECORDER_ERROR write failed, stopping clip\n";
                std::lock_guard<std::mutex> lock(mu_);
                stop_requested_ = true;
            }
        }
    }

    std::string root_dir_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<RecordedFrame> queue_;
    std::thread worker_;
    bool active_ = false;
    bool stop_requested_ = false;
    int clip_seq_ = 0;
    int saved_clips_ = 0;
    std::uint64_t frames_saved_ = 0;
    std::uint64_t frames_dropped_ = 0;
    Clock::time_point start_time_{};
    std::string session_dir_;
    SessionMetadata meta_;
    std::FILE* fp_rgb_ = nullptr;
    std::FILE* fp_logits_ = nullptr;
    std::FILE* fp_masks_ = nullptr;
    std::FILE* fp_jsonl_ = nullptr;
    std::string last_banner_;
    Clock::time_point last_banner_until_{};
};

}  // namespace live_hud
