cmake_minimum_required(VERSION 3.8)
project(kitech_msgs)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(std_msgs REQUIRED)
find_package(rosidl_default_generators REQUIRED)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/ControlCmd.msg"
  "msg/ControlDebug.msg"
  "msg/GlobalPath.msg"
  "msg/KitechNav.msg"
  "msg/LocalPath.msg"
  "msg/DebugParamCanNode.msg"
  "msg/DebugParamControlNode.msg"
  "msg/DebugParamGppImsNode.msg"
  "msg/DebugParamGppNode.msg"
  "msg/DebugParamLppNode.msg"
  DEPENDENCIES std_msgs
)

ament_package()
