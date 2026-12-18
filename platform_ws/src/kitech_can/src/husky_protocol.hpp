#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace husky_protocol{
constexpr uint32_t RF_ID = 0x2E4;
constexpr uint32_t PC_ID = 0x301;

inline int16_t from_le_i16(uint8_t lo, uint8_t hi){
    const uint16_t bits = static_cast<uint16_t>(lo) |
                          (static_cast<uint16_t>(hi) << 8);
    return bits <= 0x7FFFu ? static_cast<int16_t>(bits)
                           : static_cast<int16_t>(static_cast<int32_t>(bits) - 65536);
}

inline int popcount_byte(uint8_t x){
    int n = 0;
    while(x != 0){ n += (x & 1u); x >>= 1; }
    return n;
}

inline int16_t clamp_raw(int value, int max_abs){
    return static_cast<int16_t>(std::max(-max_abs, std::min(max_abs, value)));
}

struct RadioCommand{
    bool valid = false;
    bool automatic = false;
    int16_t left_raw = 0;
    int16_t right_raw = 0;
};

inline RadioCommand decode_radio(const std::array<uint8_t, 8>& d, bool standard_frame, uint8_t dlc, int max_raw = 30){
    RadioCommand out;
    if(!standard_frame || dlc != 8 || d[7] != 0x08) return out;
    out.valid = true;
    out.automatic = (d[3] & 0x02u) != 0;
    if(out.automatic) return out;

    const int lon = popcount_byte(d[3] & 0x2Cu) + 1;
    const int lat = popcount_byte(d[1] & 0x38u) + 1;
    int left = 0, right = 0;
    if(d[0] & 0x80u){ left = right = lon * 25; }
    else if(d[0] & 0x40u){ left = right = -lon * 25; }
    if(d[0] & 0x08u){ left += lat * 17; right -= lat * 17; }
    else if(d[0] & 0x04u){ left -= lat * 17; right += lat * 17; }
    out.left_raw = clamp_raw(left, max_raw);
    out.right_raw = clamp_raw(right, max_raw);
    return out;
}

struct PcCommand{
    bool valid = false;
    bool auto_enable = false;
    bool e_stop = false;
    int16_t left_raw = 0;
    int16_t right_raw = 0;
};

inline PcCommand decode_pc(const std::array<uint8_t, 8>& d, bool standard_frame, uint8_t dlc, int max_raw = 30){
    PcCommand out;
    if(!standard_frame || dlc != 8) return out;
    out.valid = true;
    out.auto_enable = (d[7] & 0x02u) != 0;
    out.e_stop = (d[7] & 0x01u) != 0;
    if(out.auto_enable && !out.e_stop){
        out.left_raw = clamp_raw(from_le_i16(d[0], d[1]), max_raw);
        out.right_raw = clamp_raw(from_le_i16(d[2], d[3]), max_raw);
    }
    return out;
}

struct Geometry{
    double wheelbase_m = 0.512;
    double track_m = 0.555;
    double steer_offset_deg = 0.0;
    double steer_sign = 1.0;
    double raw_per_mps = 100.0;
    int max_raw = 30;
    bool allow_reverse = false;
};

struct WheelTarget{
    double left_mps = 0.0;
    double right_mps = 0.0;
    double yaw_rad_s = 0.0;
    int16_t left_raw = 0;
    int16_t right_raw = 0;
};

inline WheelTarget twist_to_wheels(double linear_mps, double yaw_rad_s, const Geometry& g, bool prioritize_yaw = false){
    WheelTarget out;
    if(!std::isfinite(linear_mps) || !std::isfinite(yaw_rad_s) || g.track_m <= 0.0 || g.raw_per_mps <= 0.0 || g.max_raw <= 0) return out;

    if(!g.allow_reverse) linear_mps = std::max(0.0, linear_mps);
    const double max_mps = static_cast<double>(g.max_raw) / g.raw_per_mps;
    if(prioritize_yaw){
        constexpr double max_body_speed = 0.30;
        constexpr double max_wheel_speed = 0.50;
        const double wheel_limit = std::min(max_mps, max_wheel_speed);
        const double half_track = 0.5 * g.track_m;
        const double max_yaw = wheel_limit / half_track;
        yaw_rad_s = std::clamp(yaw_rad_s, -max_yaw, max_yaw);
        const double linear_limit = std::min(max_body_speed, std::max(0.0, wheel_limit - half_track * std::abs(yaw_rad_s)));
        linear_mps = std::clamp(linear_mps, -linear_limit, linear_limit);
    }
    out.yaw_rad_s = yaw_rad_s;
    double left = linear_mps - 0.5 * g.track_m * yaw_rad_s;
    double right = linear_mps + 0.5 * g.track_m * yaw_rad_s;
    if(!std::isfinite(left) || !std::isfinite(right)) return WheelTarget{};
    const double peak = std::max(std::abs(left), std::abs(right));
    const double s = peak > max_mps ? max_mps / peak : 1.0;
    left *= s;
    right *= s;
    out.left_mps = left;
    out.right_mps = right;
    out.yaw_rad_s *= s;
    out.left_raw = clamp_raw(static_cast<int>(std::lround(left * g.raw_per_mps)), g.max_raw);
    out.right_raw = clamp_raw(static_cast<int>(std::lround(right * g.raw_per_mps)), g.max_raw);
    return out;
}

inline WheelTarget steering_to_wheels(double ai_mps, double di_rad, const Geometry& g){
    if(!std::isfinite(ai_mps) || !std::isfinite(di_rad) || g.wheelbase_m <= 0.0)
        return {};
    if(!g.allow_reverse) ai_mps = std::max(0.0, ai_mps);
    constexpr double deg_to_rad = 3.14159265358979323846 / 180.0;
    const double angle_rad = g.steer_sign * di_rad + g.steer_offset_deg * deg_to_rad;
    return twist_to_wheels(ai_mps, ai_mps * std::tan(angle_rad) / g.wheelbase_m, g);
}

inline std::array<uint8_t, 8> encode_pc(int16_t left_raw, int16_t right_raw, bool enabled){
    if(!enabled){ left_raw = 0; right_raw = 0; }
    const uint16_t l = static_cast<uint16_t>(left_raw);
    const uint16_t r = static_cast<uint16_t>(right_raw);
    return {{static_cast<uint8_t>(l & 0xFFu), static_cast<uint8_t>(l >> 8), static_cast<uint8_t>(r & 0xFFu), static_cast<uint8_t>(r >> 8), 0, 0, 0, static_cast<uint8_t>(enabled ? 0x02u : 0x01u)}};
}
}
