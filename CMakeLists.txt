cmake_minimum_required(VERSION 3.16)
project(so101_control LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O2 -Wall")

set(MUJOCO_DIR "$ENV{HOME}/mujoco-4.2.0")

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(glfw3 REQUIRED)
find_package(OpenGL REQUIRED)
find_package(OpenCV QUIET)

include_directories(
    ${PROJECT_SOURCE_DIR}/include
    ${MUJOCO_DIR}/include
)
link_directories(${MUJOCO_DIR}/lib)

add_executable(so101_test
    src/arm_model.cpp
    src/controllers.cpp
    src/rrt_planner.cpp
    src/vision_detector.cpp
    src/pick_place_fsm.cpp
    src/main.cpp
)
target_link_libraries(so101_test
    Eigen3::Eigen
    mujoco
    glfw
    OpenGL::GL
)

set_target_properties(so101_test PROPERTIES
    INSTALL_RPATH "${MUJOCO_DIR}/lib"
    BUILD_WITH_INSTALL_RPATH TRUE
)

if(OpenCV_FOUND)
    add_executable(so101_real
        src/arm_model.cpp
        src/rrt_planner.cpp
        src/feetech_bus.cpp
        src/real_main.cpp
    )
    target_include_directories(so101_real PRIVATE ${OpenCV_INCLUDE_DIRS})
    find_package(Threads REQUIRED)
    target_link_libraries(so101_real
        Eigen3::Eigen
        mujoco
        glfw
        OpenGL::GL
        ${OpenCV_LIBS}
        Threads::Threads
    )
    set_target_properties(so101_real PROPERTIES
        INSTALL_RPATH "${MUJOCO_DIR}/lib"
        BUILD_WITH_INSTALL_RPATH TRUE
    )
endif()
