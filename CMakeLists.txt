cmake_minimum_required(VERSION 3.20)
project(PhysicsSimulator)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_subdirectory("third-party/glfw")
find_package(OpenGL REQUIRED)

set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third-party/imgui")

add_executable(
    # Executable name
    physics_simulator

    # Source files
    "${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/application.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/math.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/simulation.cpp"
    "${CMAKE_CURRENT_SOURCE_DIR}/src/render.cpp"
    "${IMGUI_DIR}/imgui.cpp"
    "${IMGUI_DIR}/imgui_demo.cpp"
    "${IMGUI_DIR}/imgui_draw.cpp"
    "${IMGUI_DIR}/imgui_tables.cpp"
    "${IMGUI_DIR}/imgui_widgets.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp"

    "${CMAKE_CURRENT_SOURCE_DIR}/third-party/glad/src/gl.c"
)

target_include_directories(physics_simulator PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${IMGUI_DIR}"
    "${IMGUI_DIR}/backends"
    "${CMAKE_CURRENT_SOURCE_DIR}/third-party/glfw/deps"

    "${CMAKE_CURRENT_SOURCE_DIR}/third-party/glad/include"
)

target_link_libraries(physics_simulator PRIVATE glfw OpenGL::GL)

if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(physics_simulator PRIVATE -Wall -Wextra -Wpedantic)
endif()
