#include <algorithm>
#include <atomic>
#include <memory>
#include <vector>

#include <QPainter>
#include <QPointer>
#include <QShortcut>

#include <overlay_utils.hpp>
#include <pluginlib/class_list_macros.hpp>
#include <rviz_common/render_panel.hpp>
#include <rviz_common/ros_topic_display.hpp>
#include <rviz_common/view_manager.hpp>
#include <rviz_rendering/render_system.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <std_msgs/msg/string.hpp>

namespace ar_rviz_overlay{

class CameraOverlay : public rviz_common::RosTopicDisplay<sensor_msgs::msg::CompressedImage>{
public:
  ~CameraOverlay() override{
    for(const auto & shortcut : shortcuts_){
      delete shortcut.data();
    }
  }

protected:
  void onInitialize() override{
    RTDClass::onInitialize();
    rviz_rendering::RenderSystem::get()->prepareOverlays(scene_manager_);
    static std::atomic<unsigned int> count{0};
    overlay_ = std::make_unique<rviz_2d_overlay_plugins::OverlayObject>("amr_camera_video_" + std::to_string(count++));
    panel_ = context_->getViewManager()->getRenderPanel();
    auto node = rviz_ros_node_.lock()->get_raw_node();
    commands_ = node->create_publisher<std_msgs::msg::String>("/ar/camera_view/command", 10);
    addShortcut("Alt+R", "reset");
    addShortcut("Alt+M", "manual");
    addShortcut("Alt+D", "debug");
    addShortcut("Alt+P", "pause");
    addShortcut("Alt+S", "screenshot");
    addShortcut("Alt+H", "h");
    addShortcut("Alt+T", "r");
    addShortcut("Alt+1", "1");
    addShortcut("Alt+2", "2");
    addShortcut("Alt+3", "3");
  }

  void onEnable() override{
    RTDClass::onEnable();
    for(const auto & shortcut : shortcuts_){
      shortcut->setEnabled(true);
    }
  }

  void onDisable() override{
    for(const auto & shortcut : shortcuts_){
      shortcut->setEnabled(false);
    }
    RTDClass::onDisable();
  }

  void reset() override{
    RTDClass::reset();
    if(overlay_){
      overlay_->hide();
    }
    aspect_ = 0.0;
  }

  void processMessage(sensor_msgs::msg::CompressedImage::ConstSharedPtr msg) override{
    if(!isEnabled()){
      return;
    }
    const auto frame = QImage::fromData(msg->data.data(), static_cast<int>(msg->data.size()), "JPEG");
    if(frame.isNull()){
      setStatus(rviz_common::properties::StatusProperty::Error, "Image", "Invalid JPEG image");
      return;
    }

    overlay_->updateTextureSize(frame.width(), frame.height());
    {
      auto buffer = overlay_->getBuffer();
      auto texture = buffer.getQImage(*overlay_);
      QPainter painter(&texture);
      painter.setCompositionMode(QPainter::CompositionMode_Source);
      painter.drawImage(0, 0, frame);
    }
    const auto aspect = static_cast<double>(frame.width()) / frame.height();
    if(aspect_ != aspect){
      aspect_ = aspect;
      display_width_ = 0;
    }
    resizeOverlay();
    overlay_->show();
    setStatus(rviz_common::properties::StatusProperty::Ok, "Image", "Live");
    context_->queueRender();
  }

  void update(float, float) override{
    if(aspect_ > 0.0){
      resizeOverlay();
    }
  }

private:
  void resizeOverlay(){
    const int width = std::max(1, std::min({1217, panel_->width() - 24, static_cast<int>((panel_->height() - 24) * aspect_)}));
    if(width != display_width_){
      overlay_->setDimensions(width, width / aspect_);
      overlay_->setPosition(12, 12, rviz_2d_overlay_plugins::HorizontalAlignment::LEFT, rviz_2d_overlay_plugins::VerticalAlignment::BOTTOM);
      display_width_ = width;
      context_->queueRender();
    }
  }

  void addShortcut(const char * keys, const char * command){
    auto * shortcut = new QShortcut(QKeySequence(keys), panel_->window());
    shortcut->setEnabled(false);
    shortcut->setAutoRepeat(false);
    connect(shortcut, &QShortcut::activated, this, [this, command](){ std_msgs::msg::String msg; msg.data = command; commands_->publish(msg); });
    shortcuts_.push_back(shortcut);
  }

  rviz_common::RenderPanel * panel_{nullptr};
  std::unique_ptr<rviz_2d_overlay_plugins::OverlayObject> overlay_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr commands_;
  std::vector<QPointer<QShortcut>> shortcuts_;
  double aspect_{0.0};
  int display_width_{0};
};

}

PLUGINLIB_EXPORT_CLASS(ar_rviz_overlay::CameraOverlay, rviz_common::Display)
