#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <rosbag2_cpp/writer.hpp>
#include <rosbag2_transport/qos.hpp>

namespace{
using SteadyClock = std::chrono::steady_clock;
constexpr uint64_t MiB = 1024ULL * 1024ULL;

struct Stream{
  const char * topic;
  const char * type;
  double nominal_hz;
  uint64_t count = 0;
  uint64_t previous_count = 0;
  int64_t previous_header = 0;
  SteadyClock::time_point last_arrival{};
};

int64_t header_stamp(const rclcpp::SerializedMessage & message){
  const auto & raw = message.get_rcl_serialized_message();
  if(raw.buffer_length < 12 || raw.buffer[0] != 0 || raw.buffer[1] > 1){
    throw std::runtime_error("Expected a serialized CDR sensor Header");
  }
  const bool little = raw.buffer[1] == 1;
  const auto u32 = [&](size_t offset){
    uint32_t value = 0;
    for(size_t i = 0; i < 4; ++i){
      value = (value << 8) | raw.buffer[offset + (little ? 3 - i : i)];
    }
    return value;
  };
  const auto nano = u32(8);
  if(nano >= 1000000000U){
    throw std::runtime_error("Invalid sensor header timestamp");
  }
  return int64_t(static_cast<int32_t>(u32(4))) * 1000000000LL + nano;
}
}

class MappingRecorder : public rclcpp::Node{
public:
  MappingRecorder() : Node("mapping_recorder"){
    const auto output = declare_parameter<std::string>("output", "");
    const bool rgbd = declare_parameter("rgbd", true);
    const bool reliable_ouster = declare_parameter("reliable_ouster", true);
    duration_s_ = declare_parameter("duration_s", 0.0);
    const auto camera_fps = declare_parameter("camera_fps", 15.0);
    const auto lidar_hz = declare_parameter("lidar_hz", 10.0);
    mcap_preset_ = declare_parameter<std::string>("mcap_preset", "zstd_fast");
    if(output.empty() || duration_s_ < 0 || camera_fps <= 0 || lidar_hz <= 0){
      throw std::invalid_argument("Set output and use valid recording rates and duration");
    }
    output_ = std::filesystem::absolute(output);
    if(std::filesystem::exists(output_) || !std::filesystem::is_directory(output_.parent_path())){
      throw std::invalid_argument("Output must be a new directory inside an existing directory");
    }
    streams_ = {
      {"/ouster/points", "sensor_msgs/msg/PointCloud2", lidar_hz}, {"/ouster/imu", "sensor_msgs/msg/Imu", 100.0}, {"/tf_static", "tf2_msgs/msg/TFMessage", 0.0}};
    if(rgbd){
      streams_.push_back({"/camera/camera/color/image_raw", "sensor_msgs/msg/Image", camera_fps});
      streams_.push_back({"/camera/camera/aligned_depth_to_color/image_raw", "sensor_msgs/msg/Image", camera_fps});
      streams_.push_back({"/camera/camera/color/camera_info", "sensor_msgs/msg/CameraInfo", camera_fps});
    }
    for(size_t i = 0; i < streams_.size(); ++i){
      auto qos = rclcpp::QoS(32).reliable();
      if(streams_[i].nominal_hz == 0.0){
        qos.transient_local();
      } else if(i < 2 && !reliable_ouster){
        qos.best_effort();
      }
      auto profile = YAML::Node(YAML::NodeType::Sequence);
      profile.push_back(rosbag2_transport::Rosbag2QoS(qos));
      metadata_.push_back({streams_[i].topic, streams_[i].type, "cdr", YAML::Dump(profile)});
      subscriptions_.push_back(create_generic_subscription(streams_[i].topic, streams_[i].type, qos, [this, i](std::shared_ptr<rclcpp::SerializedMessage> msg){ receive(i, std::move(msg)); }));
    }
    const auto steady_now = SteadyClock::now();
    last_health_ = last_fault_ = launched_ = steady_now;
    timer_ = create_wall_timer(std::chrono::seconds(1), [this](){ health(); });
    RCLCPP_INFO(get_logger(), "Waiting for all sensors. Keep the robot still until READY, then 5 more seconds.");
  }

  int finish(){
    if(recording_){
      writer_.close();
      RCLCPP_INFO(get_logger(), "Saved %s", output_.c_str());
      std::ofstream ingress(output_ / "recorder_ingress.tsv");
      ingress.exceptions(std::ios::badbit | std::ios::failbit);
      for(const auto & stream : streams_){
        ingress << stream.topic << '\t' << stream.count << '\n';
        RCLCPP_INFO(get_logger(), "%s received=%lu", stream.topic, static_cast<unsigned long>(stream.count));
      }
      ingress.close();
    }
    return failed_ || !recording_ ? 1 : 0;
  }

private:
  void receive(size_t i, std::shared_ptr<rclcpp::SerializedMessage> message){
    try{
      auto & stream = streams_[i];
      const auto arrival = SteadyClock::now();
      stream.last_arrival = arrival;
      if(stream.nominal_hz > 0){
        const int64_t stamp = header_stamp(*message);
        if(stream.previous_header != 0){
          const double gap = (stamp - stream.previous_header) * 1e-9;
          if(gap <= 0 || gap > 1.65 / stream.nominal_hz){
            last_fault_ = arrival;
            if(recording_){
              RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "%s header gap %.3f s. Stop the run if the issue persists.", stream.topic, gap);
            }
          }
        }
        stream.previous_header = stamp;
      } else if(!recording_){
        startup_tf_.push_back(std::move(message));
      }
      ++stream.count;
      if(recording_){
        writer_.write(std::move(message), stream.topic, stream.type, now());
      }
    } catch(const std::exception & error){
      fail(error.what());
    }
  }

  void open_bag(){
    rosbag2_storage::StorageOptions storage;
    storage.uri = output_.string();
    storage.storage_id = "mcap";
    storage.storage_preset_profile = mcap_preset_;
    storage.max_cache_size = 512 * MiB;
    storage.max_bagfile_size = 2048 * MiB;
    writer_.open(storage, {"cdr", "cdr"});
    for(const auto & meta : metadata_){
      writer_.create_topic(meta);
    }
    for(auto & tf : startup_tf_){
      writer_.write(std::move(tf), "/tf_static", "tf2_msgs/msg/TFMessage", now());
    }
    startup_tf_.clear();
    for(auto & stream : streams_){
      stream.count = stream.previous_count = stream.nominal_hz == 0.0 ? stream.count : 0;
    }
    start_ = SteadyClock::now();
    recording_ = true;
    RCLCPP_INFO(get_logger(), "READY. Recording %s. Hold still for 5 seconds before driving.", output_.c_str());
  }

  void health(){
    try{
      const auto time = SteadyClock::now();
      const double elapsed = std::chrono::duration<double>(time - last_health_).count();
      bool good = true;
      std::string summary;
      for(auto & stream : streams_){
        if(stream.nominal_hz == 0.){
          good &= stream.count > 0;
          continue;
        }
        const double hz = (stream.count - stream.previous_count) / elapsed;
        stream.previous_count = stream.count;
        const bool stalled = time - stream.last_arrival > std::chrono::milliseconds(350);
        good &= hz >= stream.nominal_hz * .85 && !stalled;
        summary += std::string(stream.topic) + '=' + std::to_string(hz).substr(0, 4) + "Hz ";
      }
      last_health_ = time;
      if(!good){
        last_fault_ = time;
      }
      const auto room = std::filesystem::space(output_.parent_path()).available;
      if((!recording_ && room < 6144 * MiB) || (recording_ && room < 4096 * MiB)){
        fail("Storage is low. Use a separate SSD or a shorter capture.");
        return;
      }
      if(!recording_){
        if(good && time - last_fault_ >= std::chrono::seconds(3)){
          open_bag();
        } else if(time - launched_ > std::chrono::seconds(25)){
          fail("Sensor rates did not stabilize. Check topics, Ouster QoS and cable before driving.");
        } else{
          RCLCPP_INFO(get_logger(), "Waiting %s", summary.c_str());
        }
        return;
      }
      if(!good){
        RCLCPP_ERROR(get_logger(), "RECORDING GAP: %s", summary.c_str());
      } else{
        RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 5000, "Recording %s", summary.c_str());
      }
      if(duration_s_ > 0 && std::chrono::duration<double>(time - start_).count() >= duration_s_){
        rclcpp::shutdown();
      }
    } catch(const std::exception & error){
      fail(error.what());
    }
  }

  void fail(const char * reason){
    failed_ = true;
    RCLCPP_ERROR(get_logger(), "%s", reason);
    rclcpp::shutdown();
  }

  rosbag2_cpp::Writer writer_;
  std::filesystem::path output_;
  std::vector<Stream> streams_;
  std::vector<rosbag2_storage::TopicMetadata> metadata_;
  std::vector<rclcpp::GenericSubscription::SharedPtr> subscriptions_;
  std::vector<std::shared_ptr<rclcpp::SerializedMessage>> startup_tf_;
  rclcpp::TimerBase::SharedPtr timer_;
  SteadyClock::time_point launched_, start_, last_health_, last_fault_;
  std::string mcap_preset_;
  double duration_s_ = 0.0;
  bool recording_ = false;
  bool failed_ = false;
};

int main(int argc, char ** argv){
  rclcpp::init(argc, argv);
  try{
    auto node = std::make_shared<MappingRecorder>();
    rclcpp::spin(node);
    return node->finish();
  } catch(const std::exception & error){
    RCLCPP_ERROR(rclcpp::get_logger("mapping_recorder"), "%s", error.what());
    rclcpp::shutdown();
    return 1;
  }
}
