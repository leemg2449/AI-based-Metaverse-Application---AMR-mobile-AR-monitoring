#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "rclcpp/rclcpp.hpp"
#include "kitech_msgs/msg/kitech_nav.hpp"
#include "kitech_msgs/msg/control_cmd.hpp"
#include "kitech_msgs/msg/control_debug.hpp"
#include "kitech_msgs/msg/debug_param_can_node.hpp"
#include "can_msgs/msg/frame.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float32.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"
#include "std_msgs/msg/int16_multi_array.hpp"
#include "std_msgs/msg/string.hpp"
#include "std_msgs/msg/u_int8.hpp"
#include "std_msgs/msg/u_int32.hpp"

#include "husky_protocol.hpp"

namespace hp = husky_protocol;
using SteadyClock = std::chrono::steady_clock;

template <typename T>
auto get_ai_enable(const T& m, int) -> decltype(static_cast<bool>(m.ai_enable)){
    return static_cast<bool>(m.ai_enable);
}
template <typename T>
bool get_ai_enable(const T&, long){ return false; }

class CAN : public rclcpp::Node{
public:
    CAN() : Node("kitech_can"){
        loop_rate_ = declare_parameter<int>("loop_rate", 20);
        steer_offset_deg_ = declare_parameter<double>("steer_offset_deg", 0.0);
        target_path_idx_ = static_cast<uint32_t>(declare_parameter<int>("target_path_idx", 0));
        geom_.wheelbase_m = declare_parameter<double>("wheelbase_m", 0.512);
        geom_.track_m = declare_parameter<double>("effective_track_m", 0.555);
        geom_.steer_offset_deg = steer_offset_deg_;
        geom_.steer_sign = declare_parameter<double>("steer_sign", 1.0);
        geom_.raw_per_mps = declare_parameter<double>("raw_per_mps", 100.0);
        geom_.max_raw = declare_parameter<int>("max_raw_velocity", 50);
        geom_.allow_reverse = declare_parameter<bool>("allow_reverse", false);
        cmd_timeout_sec_ = declare_parameter<double>("command_timeout_sec", 0.20);
        rf_timeout_sec_ = declare_parameter<double>("rf_timeout_sec", 0.50);
        nav_timeout_sec_ = declare_parameter<double>("nav_timeout_sec", 0.20);
        debug_timeout_sec_ = declare_parameter<double>("debug_timeout_sec", 0.20);
        require_rf_auto_ = declare_parameter<bool>("require_rf_auto", true);
        require_nav_ = declare_parameter<bool>("require_nav", false);
        require_debug_ = declare_parameter<bool>("require_debug", false);
        require_path_drive_mode_ = declare_parameter<bool>("require_path_drive_mode", false);
        transmit_enabled_ = declare_parameter<bool>("transmit_enabled", true);

        if(loop_rate_ <= 0 || loop_rate_ > 100 || target_path_idx_ > 1000000000u || !std::isfinite(geom_.wheelbase_m) || geom_.wheelbase_m <= 0.0 || !std::isfinite(geom_.track_m) || geom_.track_m <= 0.0 || !std::isfinite(geom_.steer_sign) || (geom_.steer_sign != 1.0 && geom_.steer_sign != -1.0) || !std::isfinite(steer_offset_deg_) || !std::isfinite(geom_.raw_per_mps) || geom_.raw_per_mps <= 0.0 || geom_.max_raw <= 0 || geom_.max_raw > 32767 || !(cmd_timeout_sec_ > 0.0) || !(rf_timeout_sec_ > 0.0) || !(nav_timeout_sec_ > 0.0) || !(debug_timeout_sec_ > 0.0)){
            throw std::runtime_error("Invalid kitech_can Husky parameters");
        }
        if(static_cast<double>(geom_.max_raw) / geom_.raw_per_mps > 2.0){
            RCLCPP_WARN(get_logger(), "Husky raw scaling allows >2m/s; verify MCU speed units");
        }

        nav_sub_ = create_subscription<kitech_msgs::msg::KitechNav>("/kitech/localization/nav", 10, std::bind(&CAN::nav_callback, this, std::placeholders::_1));
        control_cmd_sub_ = create_subscription<kitech_msgs::msg::ControlCmd>("/kitech/control/cmd", 10, std::bind(&CAN::cmd_callback, this, std::placeholders::_1));
        control_debug_sub_ = create_subscription<kitech_msgs::msg::ControlDebug>("/kitech/control/debug", 10, std::bind(&CAN::debug_callback, this, std::placeholders::_1));
        can_sub_ = create_subscription<can_msgs::msg::Frame>("from_can_bus", 100, std::bind(&CAN::can_callback, this, std::placeholders::_1));
        path_drive_mode_sub_ = create_subscription<std_msgs::msg::Bool>("/kitech/path_planner/drive_mode", 10, std::bind(&CAN::path_drive_mode_callback, this, std::placeholders::_1));
        path_idx_sub_ = create_subscription<std_msgs::msg::UInt32>("/kitech/path_planner/path_idx", 10, std::bind(&CAN::path_idx_callback, this, std::placeholders::_1));
        estop_sub_ = create_subscription<std_msgs::msg::Bool>("/kitech/husky/e_stop", 10, std::bind(&CAN::estop_callback, this, std::placeholders::_1));

        can_pub_ = create_publisher<can_msgs::msg::Frame>("to_can_bus", 10);
        speed_command_pub_ = create_publisher<std_msgs::msg::Float32>("/kitech/vehicle/speed_command", 10);
        speed_actual_pub_ = create_publisher<std_msgs::msg::Float32>("/kitech/vehicle/speed_actual", 10);
        raw_can_pub_ = create_publisher<can_msgs::msg::Frame>("/kitech/husky/can_rx_raw", 100);
        raw_rf_pub_ = create_publisher<can_msgs::msg::Frame>("/kitech/husky/rf_raw", 10);
        raw_pc_pub_ = create_publisher<can_msgs::msg::Frame>("/kitech/husky/pc_raw", 10);
        rf_raw_cmd_pub_ = create_publisher<std_msgs::msg::Int16MultiArray>("/kitech/husky/rf_wheel_target_raw", 10);
        pc_raw_cmd_pub_ = create_publisher<std_msgs::msg::Int16MultiArray>("/kitech/husky/pc_rx_wheel_target_raw", 10);
        planned_raw_cmd_pub_ = create_publisher<std_msgs::msg::Int16MultiArray>("/kitech/husky/tx_wheel_target_raw", 10);
        tx_preview_pub_ = create_publisher<can_msgs::msg::Frame>("/kitech/husky/tx_preview", 10);
        rf_alive_pub_ = create_publisher<std_msgs::msg::Bool>("/kitech/husky/rf_alive", 10);
        rf_auto_pub_ = create_publisher<std_msgs::msg::Bool>("/kitech/husky/rf_auto_mode", 10);
        cmd_active_pub_ = create_publisher<std_msgs::msg::Bool>("/kitech/husky/control_active", 10);
        status_pub_ = create_publisher<std_msgs::msg::String>("/kitech/husky/status", 10);

        rclcpp::QoS qos(rclcpp::KeepLast(1));
        qos.transient_local();
        debug_param_pub_ = create_publisher<kitech_msgs::msg::DebugParamCanNode>("/kitech/param/can_node", qos);
        kitech_msgs::msg::DebugParamCanNode param;
        param.loop_rate = loop_rate_;
        param.steer_offset_deg = steer_offset_deg_;
        debug_param_pub_->publish(param);

        timer_ = create_wall_timer(std::chrono::milliseconds(1000 / loop_rate_), std::bind(&CAN::timer_callback, this));
        RCLCPP_INFO(get_logger(), "Husky CAN node: RX 0x2E4/0x301, TX 0x301 (11-bit), rate=%dHz, TX=%s, RF required=%s", loop_rate_, transmit_enabled_ ? "ENABLED" : "DISABLED (preview only)", require_rf_auto_ ? "yes" : "no");
        if(transmit_enabled_){
            RCLCPP_WARN(get_logger(), "LIVE CAN TRANSMISSION enabled. Check RF AUTO, wheel units, wiring, and physical E-stop.");
        }
    }

private:
    static void send_bool(const rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr& pub, bool v){
        std_msgs::msg::Bool m;
        m.data = v;
        pub->publish(m);
    }
    static void send_pair(const rclcpp::Publisher<std_msgs::msg::Int16MultiArray>::SharedPtr& pub, int16_t l, int16_t r){
        std_msgs::msg::Int16MultiArray m;
        m.data = {l, r};
        pub->publish(m);
    }
    static std::array<uint8_t, 8> unpack(const can_msgs::msg::Frame& msg){
        std::array<uint8_t, 8> out{{0,0,0,0,0,0,0,0}};
        for(std::size_t i = 0; i < 8; ++i) out[i] = msg.data[i];
        return out;
    }
    static bool fresh(bool seen, SteadyClock::time_point at, double timeout_sec, SteadyClock::time_point now){
        if(!seen) return false;
        return std::chrono::duration<double>(now - at).count() <= timeout_sec;
    }

    void nav_callback(const kitech_msgs::msg::KitechNav::SharedPtr msg){
        const auto now = SteadyClock::now();
        if(now - last_nav_ > std::chrono::milliseconds(500)){
            speed_samples_count_ = 0;
            speed_sample_index_ = 0;
        }
        last_nav_ = now;
        const double speed = msg->velocity_x * std::cos(msg->heading_rad) + msg->velocity_y * std::sin(msg->heading_rad);
        if(std::isfinite(speed)){
            speed_samples_[speed_sample_index_] = speed;
            speed_sample_index_ = (speed_sample_index_ + 1) % speed_samples_.size();
            speed_samples_count_ = std::min(speed_samples_count_ + 1, speed_samples_.size());
            auto sorted = speed_samples_;
            std::sort(sorted.begin(), sorted.begin() + speed_samples_count_);
            std_msgs::msg::Float32 actual;
            actual.data = static_cast<float>(0.5 * (sorted[(speed_samples_count_ - 1) / 2] + sorted[speed_samples_count_ / 2]));
            speed_actual_pub_->publish(actual);
        }
        nav_received_ = true;
    }
    void debug_callback(const kitech_msgs::msg::ControlDebug::SharedPtr msg){
        last_debug_ = SteadyClock::now();
        debug_received_ = true;
        debug_lat_err_ = msg->errstate1;
    }
    void cmd_callback(const kitech_msgs::msg::ControlCmd::SharedPtr msg){
        last_cmd_ = SteadyClock::now();
        cmd_received_ = true;
        const double linear_speed = msg->use_yaw_rate ? msg->linear_speed : msg->ai;
        cmd_valid_ = std::isfinite(linear_speed) && std::isfinite(msg->use_yaw_rate ? msg->yaw_rate : msg->di);
        cmd_use_yaw_rate_ = msg->use_yaw_rate;
        cmd_yaw_rad_s_ = cmd_valid_ && cmd_use_yaw_rate_ ? msg->yaw_rate : 0.0;
        cmd_ai_mps_ = cmd_valid_ ? linear_speed : 0.0;
        cmd_di_rad_ = cmd_valid_ ? static_cast<double>(msg->di) : 0.0;
        cmd_enabled_ = cmd_valid_ && get_ai_enable(*msg, 0);
    }
    void path_drive_mode_callback(const std_msgs::msg::Bool::SharedPtr msg){
        path_drive_mode_received_ = true;
        path_drive_mode_ = msg->data;
    }
    void path_idx_callback(const std_msgs::msg::UInt32::SharedPtr msg){
        if(target_path_idx_ != 0) path_idx_stop_ = msg->data >= target_path_idx_;
    }
    void estop_callback(const std_msgs::msg::Bool::SharedPtr msg){
        if(msg->data && !estop_latched_){
            estop_latched_ = true;
            RCLCPP_ERROR(get_logger(), "Software E-stop latched; restart this node after safe inspection");
        }
    }

    void can_callback(const can_msgs::msg::Frame::SharedPtr msg){
        raw_can_pub_->publish(*msg);
        if(msg->is_error || msg->is_rtr) return;
        const auto now = SteadyClock::now();
        if(msg->id == hp::RF_ID){
            raw_rf_pub_->publish(*msg);
            const auto rf = hp::decode_radio(unpack(*msg), !msg->is_extended, msg->dlc, geom_.max_raw);
            rf_valid_ = rf.valid;
            rf_auto_ = rf.valid && rf.automatic;
            if(rf.valid) last_rf_ = now;
            send_pair(rf_raw_cmd_pub_, rf.left_raw, rf.right_raw);
        } else if(msg->id == hp::PC_ID){
            raw_pc_pub_->publish(*msg);
            const auto pc = hp::decode_pc(unpack(*msg), !msg->is_extended, msg->dlc, geom_.max_raw);
            if(pc.valid){
                last_pc_ = now;
                pc_received_ = true;
            } else{
                pc_received_ = false;
            }
            send_pair(pc_raw_cmd_pub_, pc.left_raw, pc.right_raw);
        } else if(msg->id == 0x300 && msg->dlc >= 7){
            std_msgs::msg::UInt8 mode;
            mode.data = msg->data[6];
            cart_mode_pub_->publish(mode);
        } else if(msg->id == 0x100000 && msg->dlc == 8){
            std_msgs::msg::Float32MultiArray d;
            d.data = {
                static_cast<float>(msg->data[0]), static_cast<float>(msg->data[1]), static_cast<float>(msg->data[2]), static_cast<float>(msg->data[3] / 255.0 * 35.0), static_cast<float>(msg->data[4] / 640.0 * 255.0), static_cast<float>(msg->data[5] / 352.0 * 255.0), static_cast<float>(msg->data[6] / 640.0 * 255.0), static_cast<float>(msg->data[7] / 352.0 * 255.0)};
            vpu_obs_pub_->publish(d);
        }
    }

    void timer_callback(){
        const auto now = SteadyClock::now();
        const bool rf_alive = rf_valid_ && fresh(true, last_rf_, rf_timeout_sec_, now);
        const bool rf_automatic = rf_alive && rf_auto_;
        send_bool(rf_alive_pub_, rf_alive);
        send_bool(rf_auto_pub_, rf_automatic);

        std::string reason = "ready";
        if(estop_latched_) reason = "software_e_stop_latched";
        else if(!cmd_valid_) reason = "control_cmd_invalid_or_missing";
        else if(!fresh(cmd_received_, last_cmd_, cmd_timeout_sec_, now)) reason = "control_cmd_timeout";
        else if(!cmd_enabled_) reason = "control_cmd_ai_enable_false_or_missing";
        else if(require_nav_ && !fresh(nav_received_, last_nav_, nav_timeout_sec_, now))
            reason = "localization_timeout";
        else if(require_debug_ && !fresh(debug_received_, last_debug_, debug_timeout_sec_, now))
            reason = "control_debug_timeout";
        else if(require_rf_auto_ && !rf_alive) reason = "rf_timeout_or_invalid";
        else if(require_rf_auto_ && !rf_automatic) reason = "rf_not_auto_mode";

        const bool ready = reason == "ready";
        hp::WheelTarget target;
        if(ready){
            const double linear_mps = std::clamp(cmd_ai_mps_, -0.30, 0.30);
            target = cmd_use_yaw_rate_
                ? hp::twist_to_wheels(linear_mps, geom_.steer_sign * cmd_yaw_rad_s_, geom_, true)
                : hp::steering_to_wheels(linear_mps, cmd_di_rad_, geom_);
        }
        auto bytes = hp::encode_pc(target.left_raw, target.right_raw, ready);
        can_msgs::msg::Frame frame;
        frame.header.frame_id = "can";
        frame.header.stamp = get_clock()->now();
        frame.id = hp::PC_ID;
        frame.is_extended = false;
        frame.is_rtr = false;
        frame.is_error = false;
        frame.dlc = 8;
        for(std::size_t i = 0; i < 8; ++i) frame.data[i] = bytes[i];
        tx_preview_pub_->publish(frame);
        send_pair(planned_raw_cmd_pub_, ready ? target.left_raw : 0, ready ? target.right_raw : 0);
        send_bool(cmd_active_pub_, ready && transmit_enabled_);
        std_msgs::msg::Float32 speed_command;
        speed_command.data = ready && transmit_enabled_ ? static_cast<float>((static_cast<double>(target.left_raw) + target.right_raw) / (2.0 * geom_.raw_per_mps)) : 0.0F;
        speed_command_pub_->publish(speed_command);
        std_msgs::msg::String status;
        status.data = transmit_enabled_ ? reason : std::string("TX_DISABLED/preview_only: ") + reason;
        status_pub_->publish(status);

        if(transmit_enabled_) can_pub_->publish(frame);
    }

    int loop_rate_ = 20;
    double steer_offset_deg_ = 0.0;
    uint32_t target_path_idx_ = 0;
    hp::Geometry geom_;
    double cmd_timeout_sec_ = 0.20;
    double rf_timeout_sec_ = 0.50;
    double nav_timeout_sec_ = 0.20;
    double debug_timeout_sec_ = 0.20;
    bool require_rf_auto_ = true;
    bool require_nav_ = false;
    bool require_debug_ = false;
    bool require_path_drive_mode_ = false;
    bool transmit_enabled_ = true;

    bool nav_received_ = false;
    bool debug_received_ = false;
    bool cmd_received_ = false;
    bool cmd_valid_ = false;
    bool cmd_enabled_ = false;
    bool rf_valid_ = false;
    bool rf_auto_ = false;
    bool pc_received_ = false;
    bool path_drive_mode_received_ = false;
    bool path_drive_mode_ = true;
    bool path_idx_stop_ = false;
    bool estop_latched_ = false;
    double cmd_ai_mps_ = 0.0;
    double cmd_di_rad_ = 0.0;
    double cmd_yaw_rad_s_ = 0.0;
    bool cmd_use_yaw_rate_ = false;
    double debug_lat_err_ = 0.0;
    SteadyClock::time_point last_nav_{};
    std::array<double, 5> speed_samples_{};
    std::size_t speed_samples_count_ = 0;
    std::size_t speed_sample_index_ = 0;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr speed_command_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32>::SharedPtr speed_actual_pub_;
    SteadyClock::time_point last_debug_{};
    SteadyClock::time_point last_cmd_{};
    SteadyClock::time_point last_rf_{};
    SteadyClock::time_point last_pc_{};

    rclcpp::Subscription<kitech_msgs::msg::KitechNav>::SharedPtr nav_sub_;
    rclcpp::Subscription<kitech_msgs::msg::ControlCmd>::SharedPtr control_cmd_sub_;
    rclcpp::Subscription<kitech_msgs::msg::ControlDebug>::SharedPtr control_debug_sub_;
    rclcpp::Subscription<can_msgs::msg::Frame>::SharedPtr can_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr path_drive_mode_sub_;
    rclcpp::Subscription<std_msgs::msg::UInt32>::SharedPtr path_idx_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr estop_sub_;
    rclcpp::Publisher<can_msgs::msg::Frame>::SharedPtr can_pub_;
    rclcpp::Publisher<can_msgs::msg::Frame>::SharedPtr raw_can_pub_;
    rclcpp::Publisher<can_msgs::msg::Frame>::SharedPtr raw_rf_pub_;
    rclcpp::Publisher<can_msgs::msg::Frame>::SharedPtr raw_pc_pub_;
    rclcpp::Publisher<can_msgs::msg::Frame>::SharedPtr tx_preview_pub_;
    rclcpp::Publisher<std_msgs::msg::Int16MultiArray>::SharedPtr rf_raw_cmd_pub_;
    rclcpp::Publisher<std_msgs::msg::Int16MultiArray>::SharedPtr pc_raw_cmd_pub_;
    rclcpp::Publisher<std_msgs::msg::Int16MultiArray>::SharedPtr planned_raw_cmd_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr rf_alive_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr rf_auto_pub_;
    rclcpp::Publisher<std_msgs::msg::Bool>::SharedPtr cmd_active_pub_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr status_pub_;
    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr vpu_obs_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8>::SharedPtr cart_mode_pub_;
    rclcpp::Publisher<kitech_msgs::msg::DebugParamCanNode>::SharedPtr debug_param_pub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char* argv[]){
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<CAN>());
    rclcpp::shutdown();
    return 0;
}
