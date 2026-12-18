#include <algorithm>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>

#include <QImage>
#include <QPainter>
#include <QStringList>

#include <OgreHardwarePixelBuffer.h>
#include <OgreMaterialManager.h>
#include <OgrePass.h>
#include <OgreTechnique.h>
#include <OgreTextureManager.h>
#include <OgreViewport.h>
#include <Overlay/OgreOverlay.h>
#include <Overlay/OgreOverlayContainer.h>
#include <Overlay/OgreOverlayManager.h>

#include <pluginlib/class_list_macros.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rviz_common/display.hpp>
#include <rviz_common/display_context.hpp>
#include <rviz_common/render_panel.hpp>
#include <rviz_common/ros_integration/ros_node_abstraction_iface.hpp>
#include <rviz_common/view_manager.hpp>
#include <rviz_rendering/render_window.hpp>
#include <std_msgs/msg/string.hpp>
#include <rviz_rendering/render_system.hpp>

namespace kitech_patrol{
namespace{
using Clock = std::chrono::steady_clock;

struct Reading{
  std::mutex mutex;
  QString text;
  Clock::time_point received{};
};

class TextOverlay{
public:
  TextOverlay()
  : name_("KitechPatrolText" + std::to_string(next_id_++)){
    auto & manager = Ogre::OverlayManager::getSingleton();
    overlay_ = manager.create(name_);
    panel_ = static_cast<Ogre::OverlayContainer *>(manager.createOverlayElement("Panel", name_ + "/panel"));
    panel_->setMetricsMode(Ogre::GMM_PIXELS);
    panel_->setHorizontalAlignment(Ogre::GHA_RIGHT);
    overlay_->add2D(panel_);
    overlay_->setZOrder(110);

    material_ = Ogre::MaterialManager::getSingleton().create(name_ + "/material", Ogre::ResourceGroupManager::DEFAULT_RESOURCE_GROUP_NAME);
    auto * pass = material_->getTechnique(0)->getPass(0);
    pass->setLightingEnabled(false);
    pass->setDepthCheckEnabled(false);
    pass->setDepthWriteEnabled(false);
    pass->setSceneBlending(Ogre::SBT_TRANSPARENT_ALPHA);
    pass->createTextureUnitState();
    panel_->setMaterialName(material_->getName());
  }

  ~TextOverlay(){
    auto & manager = Ogre::OverlayManager::getSingleton();
    overlay_->remove2D(panel_);
    manager.destroyOverlayElement(panel_);
    manager.destroy(overlay_);
    Ogre::MaterialManager::getSingleton().remove(material_->getHandle());
    if(texture_){
      Ogre::TextureManager::getSingleton().remove(texture_->getHandle());
    }
  }

  void hide(){ overlay_->hide(); }

  void show(const QString & text, int available_width, int available_height){
    if(available_width < 180 || available_height < 60){
      hide();
      return;
    }
    const int width = std::min(500, available_width - 32);
    const auto lines = text.split('\n');
    const int count = std::min<int>(lines.size(), (available_height - 48) / 22);
    const int height = 16 + 22 * count;
    if(!texture_ || width != width_ || height != height_){
      resize(width, height);
      text_.clear();
    }
    if(text != text_){
      paint(lines, count);
      text_ = text;
    }
    overlay_->show();
  }

private:
  void resize(int width, int height){
    auto & manager = Ogre::TextureManager::getSingleton();
    if(texture_){
      manager.remove(texture_->getHandle());
    }
    texture_ = manager.createManual(name_ + "/texture", Ogre::ResourceGroupManager::DEFAULT_RESOURCE_GROUP_NAME, Ogre::TEX_TYPE_2D, width, height, 0, Ogre::PF_BYTE_RGBA, Ogre::TU_DYNAMIC_WRITE_ONLY_DISCARDABLE);
    material_->getTechnique(0)->getPass(0)->getTextureUnitState(0)->setTexture(texture_);
    panel_->setPosition(-width - 16, 16);
    panel_->setDimensions(width, height);
    width_ = width;
    height_ = height;
  }

  void paint(const QStringList & lines, int count){
    QImage canvas(width_, height_, QImage::Format_RGBA8888);
    canvas.fill(Qt::transparent);
    QPainter painter(&canvas);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setPen(Qt::NoPen);
    painter.setBrush(QColor(15, 24, 35, 220));
    painter.drawRoundedRect(QRect(0, 0, width_, height_), 8, 8);
    QFont font(QStringLiteral("Monospace"));
    font.setStyleHint(QFont::TypeWriter);
    font.setPixelSize(14);
    painter.setFont(font);
    for(int row = 0; row < count; ++row){
      painter.setPen(row == 0 ? QColor(96, 232, 255) : QColor(231, 240, 249));
      const auto line = painter.fontMetrics().elidedText(lines[row], Qt::ElideRight, width_ - 24);
      painter.drawText(QRect(12, 8 + 22 * row, width_ - 24, 22), Qt::AlignLeft | Qt::AlignVCenter, line);
    }
    painter.end();
    Ogre::PixelBox pixels(width_, height_, 1, Ogre::PF_BYTE_RGBA, canvas.bits());
    texture_->getBuffer()->blitFromMemory(pixels);
  }

  inline static std::atomic_uint next_id_{0};
  std::string name_;
  Ogre::Overlay * overlay_;
  Ogre::OverlayContainer * panel_;
  Ogre::MaterialPtr material_;
  Ogre::TexturePtr texture_;
  QString text_;
  int width_ = 0;
  int height_ = 0;
};
}

class PatrolStatusDisplay : public rviz_common::Display{
protected:
  void onInitialize() override{
    auto abstraction = context_->getRosNodeAbstraction().lock();
    if(!abstraction){
      return;
    }
    rviz_rendering::RenderSystem::get()->prepareOverlays(context_->getSceneManager());
    subscription_ = abstraction->get_raw_node()->create_subscription<std_msgs::msg::String>("/kitech/patrol/overlay_text", rclcpp::QoS(1), [reading = reading_](std_msgs::msg::String::ConstSharedPtr msg){ std::lock_guard<std::mutex> lock(reading->mutex); reading->text = QString::fromStdString(msg->data); reading->received = Clock::now(); });
  }

  void onDisable() override{
    if(overlay_){
      overlay_->hide();
    }
  }

  void update(float, float) override{
    const auto now = Clock::now();
    if(now - last_update_ < std::chrono::milliseconds(100)){
      return;
    }
    auto * render_panel = context_->getViewManager()->getRenderPanel();
    auto * viewport = render_panel ? rviz_rendering::RenderWindowOgreAdapter::getOgreViewport(render_panel->getRenderWindow()) : nullptr;
    if(!viewport){
      return;
    }
    last_update_ = now;
    QString text = QStringLiteral("Patrol  OFFLINE");
    {
      std::lock_guard<std::mutex> lock(reading_->mutex);
      if(now - reading_->received <= std::chrono::seconds(2)){
        text = reading_->text;
      }
    }
    if(!overlay_){
      overlay_ = std::make_unique<TextOverlay>();
    }
    overlay_->show(text, viewport->getActualWidth(), viewport->getActualHeight());
    context_->queueRender();
  }

private:
  const std::shared_ptr<Reading> reading_ = std::make_shared<Reading>();
  std::unique_ptr<TextOverlay> overlay_;
  rclcpp::Subscription<std_msgs::msg::String>::SharedPtr subscription_;
  Clock::time_point last_update_{};
};
}

PLUGINLIB_EXPORT_CLASS(kitech_patrol::PatrolStatusDisplay, rviz_common::Display)
