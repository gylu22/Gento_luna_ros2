cmake_minimum_required(VERSION 3.8)
project(gento_luna_description)

find_package(ament_cmake REQUIRED)

install(
  DIRECTORY config launch meshes MJCF rviz urdf
  DESTINATION share/${PROJECT_NAME}
  PATTERN "__pycache__" EXCLUDE
  PATTERN ".*" EXCLUDE
)

install(
  FILES README.md
  DESTINATION share/${PROJECT_NAME}
)

ament_package()
