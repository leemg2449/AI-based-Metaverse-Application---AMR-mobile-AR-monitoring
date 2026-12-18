#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2/LinearMath/Transform.h>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>

class PlatformCloudFilter : public rclcpp::Node{
public:
  PlatformCloudFilter()
  : Node("platform_cloud_filter"), tf_buffer_(get_clock()), tf_listener_(tf_buffer_){
    base_frame_ = declare_parameter("base_frame", "base_link");
    lidar_frame_ = declare_parameter("lidar_frame", "os_lidar");
    padding_m_ = declare_parameter("padding_m", 0.15);
    if(!std::isfinite(padding_m_) || padding_m_ < 0.0){
      throw std::invalid_argument("padding_m must be finite and nonnegative");
    }
    publisher_ = create_publisher<Cloud>("filtered_points", rclcpp::SensorDataQoS());
    subscription_ = create_subscription<Cloud>("input_points", rclcpp::SensorDataQoS(), [this](Cloud::ConstSharedPtr cloud){ filter(*cloud); });
  }

private:
  using Cloud = sensor_msgs::msg::PointCloud2;
  using Field = sensor_msgs::msg::PointField;

  tf2::Transform lookup(const std::string & frame){
    const auto transform = tf_buffer_.lookupTransform(base_frame_, frame, tf2::TimePointZero);
    const auto & p = transform.transform.translation;
    const auto & q = transform.transform.rotation;
    return tf2::Transform(tf2::Quaternion(q.x, q.y, q.z, q.w), tf2::Vector3(p.x, p.y, p.z));
  }

  static float read_coordinate(const uint8_t * data, bool big_endian){
    uint32_t bits = 0;
    if(big_endian){
      for(int i = 0; i < 4; ++i){
        bits = (bits << 8) | data[i];
      }
    } else{
      for(int i = 3; i >= 0; --i){
        bits = (bits << 8) | data[i];
      }
    }
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  }

  void filter(const Cloud & input){
    const std::array<std::string, 3> names{"x", "y", "z"};
    std::array<uint32_t, 3> offsets{};
    for(std::size_t i = 0; i < names.size(); ++i){
      const auto field = std::find_if(input.fields.begin(), input.fields.end(), [&name = names[i]](const Field & candidate){ return candidate.name == name; });
      if(field == input.fields.end() || field->datatype != Field::FLOAT32 || field->count != 1 || input.point_step < 4 || field->offset > input.point_step - 4){
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Expected FLOAT32 cloud x/y/z");
        return;
      }
      offsets[i] = field->offset;
    }
    if(input.row_step < std::size_t(input.width) * input.point_step || input.data.size() < std::size_t(input.height) * input.row_step){
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "Invalid point cloud layout");
      return;
    }

    tf2::Transform lidar_to_platform;
    tf2::Transform cloud_to_platform;
    try{
      lidar_to_platform = lookup(lidar_frame_);
      cloud_to_platform = input.header.frame_id == lidar_frame_ ? lidar_to_platform : lookup(input.header.frame_id);
    } catch(const tf2::TransformException & error){
      RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 5000, "%s", error.what());
      return;
    }
    cloud_to_platform.setOrigin(cloud_to_platform.getOrigin() - lidar_to_platform.getOrigin());

    Cloud output;
    output.header = input.header;
    output.fields = input.fields;
    output.is_bigendian = input.is_bigendian;
    output.is_dense = input.is_dense;
    output.point_step = input.point_step;
    output.height = 1;
    output.data.reserve(std::size_t(input.width) * input.height * input.point_step);
    for(uint32_t row = 0; row < input.height; ++row){
      for(uint32_t column = 0; column < input.width; ++column){
        const auto * point = input.data.data() + std::size_t(row) * input.row_step + std::size_t(column) * input.point_step;
        const auto relative = cloud_to_platform * tf2::Vector3(read_coordinate(point + offsets[0], input.is_bigendian), read_coordinate(point + offsets[1], input.is_bigendian), read_coordinate(point + offsets[2], input.is_bigendian));
        const double tolerance = 1e-6 + padding_m_;
        if(relative.x() >= -0.85 - tolerance && relative.x() <= 0.50 + tolerance && relative.y() >= -0.10 - tolerance && relative.y() <= 0.55 + tolerance){
          continue;
        }
        output.data.insert(output.data.end(), point, point + input.point_step);
      }
    }
    output.width = output.data.size() / output.point_step;
    output.row_step = output.data.size();
    publisher_->publish(output);
  }

  std::string base_frame_;
  std::string lidar_frame_;
  double padding_m_;
  tf2_ros::Buffer tf_buffer_;
  tf2_ros::TransformListener tf_listener_;
  rclcpp::Publisher<Cloud>::SharedPtr publisher_;
  rclcpp::Subscription<Cloud>::SharedPtr subscription_;
};

int main(int argc, char ** argv){
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<PlatformCloudFilter>());
  rclcpp::shutdown();
  return 0;
}
