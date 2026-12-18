cmake_minimum_required(VERSION 3.8)
project(kitech_can)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(kitech_msgs REQUIRED)
find_package(can_msgs REQUIRED)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

add_executable(kitech_can src/kitech_can.cpp)
ament_target_dependencies(kitech_can rclcpp kitech_msgs std_msgs can_msgs)

install(TARGETS
  kitech_can
  DESTINATION lib/${PROJECT_NAME})

ament_package()
