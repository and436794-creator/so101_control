cmake_minimum_required(VERSION 3.16)
project(so101_control LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(MUJOCO_DIR "$ENV{HOME}/mujoco-4.2.0")

include_directories(${MUJOCO_DIR}/include)
link_directories(${MUJOCO_DIR}/lib)

find_package(glfw3 REQUIRED)
find_package(OpenGL REQUIRED)

add_executable(so101_test src/main.cpp)
target_link_libraries(so101_test mujoco glfw OpenGL::GL)

set_target_properties(so101_test PROPERTIES
    INSTALL_RPATH "${MUJOCO_DIR}/lib"
    BUILD_WITH_INSTALL_RPATH TRUE
)
