#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/pose_with_covariance_stamped.hpp>
#include <kitech_msgs/msg/kitech_nav.hpp>
#include <proj.h>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2/LinearMath/Matrix3x3.h>

class KitechNavPublisher : public rclcpp::Node{
public:
  KitechNavPublisher()
  : Node("kitech_nav_publisher"){
    map_frame_ = declare_parameter("map_frame", "map");
    utm_epsg_ = declare_parameter("utm_epsg", 0);
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    origin_x_ = declare_parameter("utm_origin_x", nan);
    origin_y_ = declare_parameter("utm_origin_y", nan);
    const double yaw = declare_parameter("map_to_utm_yaw", 0.0);
    if(utm_epsg_ != 0){
      if(!((utm_epsg_ >= 32601 && utm_epsg_ <= 32660) || (utm_epsg_ >= 32701 && utm_epsg_ <= 32760)) || !std::isfinite(origin_x_) || !std::isfinite(origin_y_) || !std::isfinite(yaw)){
        throw std::invalid_argument("UTM mode requires a WGS84 UTM EPSG, origin and finite yaw");
      }
      const auto crs = "EPSG:" + std::to_string(utm_epsg_);
      std::unique_ptr<PJ, decltype(&proj_destroy)> transform(proj_create_crs_to_crs(nullptr, crs.c_str(), "EPSG:4326", nullptr), proj_destroy);
      if(transform){
        to_wgs84_.reset(proj_normalize_for_visualization(nullptr, transform.get()));
      }
      if(!to_wgs84_){
        throw std::runtime_error("Could not initialize UTM to WGS84 conversion");
      }
      yaw_offset_ = yaw;
    } else{
      origin_x_ = 0.0;
      origin_y_ = 0.0;
      RCLCPP_WARN(get_logger(), "Local map mode: coordinate fields use map x/y and WGS84 fields are NaN");
    }

    publisher_ = create_publisher<kitech_msgs::msg::KitechNav>("/kitech/localization/nav", 10);
    if(declare_parameter("show_position", false)){
      const auto cloud_topic = declare_parameter("display_cloud_topic", "/ouster/points");
      const auto filtered_topic = declare_parameter("display_filtered_topic", "/kitech/localization/filtered_points");
      raw_cloud_sub_ = create_subscription<Cloud>(cloud_topic, rclcpp::SensorDataQoS(), [this](Cloud::ConstSharedPtr cloud){ if(cloud->width > 0){ last_raw_cloud_ = Clock::now(); } });
      filtered_cloud_sub_ = create_subscription<Cloud>(filtered_topic, rclcpp::SensorDataQoS(), [this](Cloud::ConstSharedPtr cloud){ if(cloud->width > 0){ last_filtered_cloud_ = Clock::now(); } });
      diagnostics_sub_ = create_subscription<Diagnostics>("/alignment_status", rclcpp::QoS(1).reliable(), [this](Diagnostics::ConstSharedPtr message){ for(const auto & status : message->status){ if(status.name == "lidar_localization_ros2/alignment"){ alignment_status_ = status; last_alignment_ = Clock::now(); break; } } });
      display_timer_ = create_wall_timer(std::chrono::milliseconds(250), [this](){ show_position(); });
    }
    subscription_ = create_subscription<Pose>("/pcl_pose", rclcpp::QoS(1).reliable(), [this](Pose::ConstSharedPtr pose){ publish(*pose); });
  }

private:
  using Clock = std::chrono::steady_clock;
  using Cloud = sensor_msgs::msg::PointCloud2;
  using Diagnostics = diagnostic_msgs::msg::DiagnosticArray;
  using Status = diagnostic_msgs::msg::DiagnosticStatus;
  using Pose = geometry_msgs::msg::PoseWithCovarianceStamped;

  std::string display_status(Clock::time_point now, bool pose_fresh) const{
    constexpr auto timeout = std::chrono::seconds(2);
    if(now - last_raw_cloud_ > timeout){
      return last_raw_cloud_ == Clock::time_point{} ? "LiDAR: waiting for point cloud" : "LiDAR: point cloud stopped";
    }
    if(now - last_filtered_cloud_ > timeout){
      return "LiDAR: receiving | Filter: no usable output (check sensor TF)";
    }
    if(now - last_alignment_ > timeout){
      return "LiDAR: receiving | Matching: waiting for localization status";
    }
    if(alignment_status_.level != Status::OK){
      return "LiDAR: receiving | Matching warning: " + alignment_status_.message;
    }
    return pose_fresh ? "LiDAR: receiving | Matching: OK" :
           "LiDAR: receiving | Matching: OK | Pose: waiting for update";
  }

  std::string display_fitness(Clock::time_point now) const{
    std::string fitness = "--";
    std::string inlier_ratio = "--";
    std::string gate_score = "--";
    std::string threshold = "--";
    if(now - last_alignment_ <= std::chrono::seconds(2)){
      for(const auto & value : alignment_status_.values){
        if(value.key == "registration_fitness_score"){
          fitness = value.value;
        } else if(value.key == "inlier_ratio"){
          inlier_ratio = value.value;
        } else if(value.key == "fitness_score"){
          gate_score = value.value;
        } else if(value.key == "effective_score_threshold"){
          threshold = value.value;
        }
      }
    }
    return "Fitness: " + fitness + " | Inlier ratio: " + inlier_ratio + " | Gate score: " + gate_score + " / " + threshold;
  }

  void show_position(){
    const auto now = Clock::now();
    const bool fresh = latest_nav_ && now - latest_received_ <= std::chrono::seconds(2);
    const auto status = display_status(now, fresh) + "\n" + display_fitness(now);
    if(!display_dirty_ && fresh == displayed_fresh_ && status == displayed_status_){
      return;
    }
    display_dirty_ = false;
    displayed_fresh_ = fresh;
    displayed_status_ = status;

    if(fresh){
      std::printf("\033[2J\033[H x [m]     y [m]     heading [deg]\n %.3f     %.3f     %.2f\n", latest_nav_->fixed_utm_x, latest_nav_->fixed_utm_y, latest_nav_->heading_degree);
    } else{
      std::printf("\033[2J\033[H x [m]     y [m]     heading [deg]\n --        --        --\n");
    }
    std::printf("%s\n", status.c_str());
    std::fflush(stdout);
  }

  void publish(const Pose & input){
    if(input.header.frame_id != map_frame_){
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "Expected pose frame '%s', got '%s'", map_frame_.c_str(), input.header.frame_id.c_str());
      return;
    }

    const auto & p = input.pose.pose.position;
    const auto & q = input.pose.pose.orientation;
    const tf2::Quaternion rotation(q.x, q.y, q.z, q.w);
    const double norm_squared = rotation.length2();
    if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) || !std::isfinite(norm_squared) || norm_squared <= 0.0){
      return;
    }

    kitech_msgs::msg::KitechNav nav;
    nav.header = input.header;
    const auto stamp = rclcpp::Time(input.header.stamp);
    const double c = std::cos(yaw_offset_);
    const double s = std::sin(yaw_offset_);
    nav.fixed_utm_x = nav.ori_utm_x = origin_x_ + c * p.x - s * p.y;
    nav.fixed_utm_y = nav.ori_utm_y = origin_y_ + s * p.x + c * p.y;
    nav.fixed_latitude = nav.ori_latitude = std::numeric_limits<double>::quiet_NaN();
    nav.fixed_longitude = nav.ori_longitude = std::numeric_limits<double>::quiet_NaN();
    if(to_wgs84_){
      const auto lon_lat = proj_trans(to_wgs84_.get(), PJ_FWD, proj_coord(nav.fixed_utm_x, nav.fixed_utm_y, 0, 0));
      if(!std::isfinite(lon_lat.xy.x) || !std::isfinite(lon_lat.xy.y)){
        RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "UTM conversion failed");
        return;
      }
      nav.header.frame_id = "utm";
      nav.fixed_longitude = nav.ori_longitude = lon_lat.xy.x;
      nav.fixed_latitude = nav.ori_latitude = lon_lat.xy.y;
    }

    double roll, pitch, yaw;
    tf2::Matrix3x3(rotation).getRPY(roll, pitch, yaw);
    const double heading = yaw + yaw_offset_;
    nav.heading_rad = std::atan2(std::sin(heading), std::cos(heading));
    nav.heading_degree = nav.heading_rad * 180.0 / std::acos(-1.0);
    nav.height = p.z;
    if(previous_stamp_){
      const double dt = (stamp - *previous_stamp_).seconds();
      if(dt == 0.0){
        return;
      }
      if(dt > 0.0 && dt <= 1.0){
        nav.velocity_x = (nav.fixed_utm_x - previous_x_) / dt;
        nav.velocity_y = (nav.fixed_utm_y - previous_y_) / dt;
        nav.speed = std::hypot(nav.velocity_x, nav.velocity_y);
      }
    }
    previous_stamp_ = stamp;
    previous_x_ = nav.fixed_utm_x;
    previous_y_ = nav.fixed_utm_y;
    publisher_->publish(nav);
    if(display_timer_){
      latest_nav_ = nav;
      latest_received_ = Clock::now();
      display_dirty_ = true;
    }
  }

  std::string map_frame_;
  int utm_epsg_;
  double origin_x_;
  double origin_y_;
  double yaw_offset_ = 0.0;
  std::unique_ptr<PJ, decltype(&proj_destroy)> to_wgs84_{nullptr, proj_destroy};
  std::optional<rclcpp::Time> previous_stamp_;
  double previous_x_ = 0.0;
  double previous_y_ = 0.0;
  rclcpp::TimerBase::SharedPtr display_timer_;
  std::optional<kitech_msgs::msg::KitechNav> latest_nav_;
  Clock::time_point latest_received_{};
  Clock::time_point last_raw_cloud_{};
  Clock::time_point last_filtered_cloud_{};
  Clock::time_point last_alignment_{};
  Status alignment_status_;
  std::string displayed_status_;
  rclcpp::Subscription<Cloud>::SharedPtr raw_cloud_sub_;
  rclcpp::Subscription<Cloud>::SharedPtr filtered_cloud_sub_;
  rclcpp::Subscription<Diagnostics>::SharedPtr diagnostics_sub_;
  bool display_dirty_ = true;
  bool displayed_fresh_ = false;
  rclcpp::Publisher<kitech_msgs::msg::KitechNav>::SharedPtr publisher_;
  rclcpp::Subscription<Pose>::SharedPtr subscription_;
};

int main(int argc, char ** argv){
  rclcpp::init(argc, argv);
  try{
    rclcpp::spin(std::make_shared<KitechNavPublisher>());
  } catch(const std::exception & error){
    RCLCPP_ERROR(rclcpp::get_logger("kitech_nav_publisher"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
