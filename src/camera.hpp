#pragma once
#include "imgui.h"
#include "math.hpp"
#include <GLFW/glfw3.h>
#include <algorithm>
#include <cmath>

namespace physics_simulator {
struct Camera {
    Vec3 target{0.0f, 1.25f, 0.0f};
    Vec3 focusOffset{};
    float yaw = 2.25f;
    float pitch = 0.42f;
    float distance = 7.0f;
    double lastX = 0.0;
    double lastY = 0.0;
    bool hasCursor = false;
    bool freeLook = false;

    Vec3 orbitTarget() const {
        return target + focusOffset;
    }

    Vec3 position() const {
        const float horizontal = distance * std::cos(pitch);
        return orbitTarget() + Vec3{horizontal * std::cos(yaw), distance * std::sin(pitch), horizontal * std::sin(yaw)};
    }

    Mat4 view() const {
        return lookAt(position(), orbitTarget(), {0.0f, 1.0f, 0.0f});
    }

    void update(GLFWwindow* window, const ImGuiIO& io, float deltaTime, bool orbitEnabled = true) {
        const bool rightMouseDown = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
        if (rightMouseDown != freeLook) {
            if (freeLook && !rightMouseDown) {
                const float horizontal = distance * std::cos(pitch);
                const Vec3 relativePosition = focusOffset + Vec3{horizontal * std::cos(yaw), distance * std::sin(pitch),
                                                                 horizontal * std::sin(yaw)};
                distance = std::max(0.1f, std::sqrt(dot(relativePosition, relativePosition)));
                yaw = std::atan2(relativePosition.z, relativePosition.x);
                pitch = std::asin(std::clamp(relativePosition.y / distance, -0.99f, 0.99f));
                focusOffset = {};
            }
            freeLook = rightMouseDown;
            glfwSetInputMode(window, GLFW_CURSOR, freeLook ? GLFW_CURSOR_DISABLED : GLFW_CURSOR_NORMAL);
            hasCursor = false;
        }

        double mouseX = 0.0;
        double mouseY = 0.0;
        glfwGetCursorPos(window, &mouseX, &mouseY);
        if (!hasCursor) {
            lastX = mouseX;
            lastY = mouseY;
            hasCursor = true;
        }

        const float deltaX = static_cast<float>(mouseX - lastX);
        const float deltaY = static_cast<float>(mouseY - lastY);
        lastX = mouseX;
        lastY = mouseY;

        if (freeLook) {
            const Vec3 forward{-std::cos(pitch) * std::cos(yaw), 0.0f, -std::cos(pitch) * std::sin(yaw)};
            const Vec3 right{std::sin(yaw), 0.0f, -std::cos(yaw)};
            const float moveSpeed = 3.0f * std::clamp(deltaTime, 0.0f, 0.05f);
            Vec3 movement{};
            if (glfwGetKey(window, GLFW_KEY_W) == GLFW_PRESS)
                movement = movement + forward;
            if (glfwGetKey(window, GLFW_KEY_S) == GLFW_PRESS)
                movement = movement - forward;
            if (glfwGetKey(window, GLFW_KEY_A) == GLFW_PRESS)
                movement = movement - right;
            if (glfwGetKey(window, GLFW_KEY_D) == GLFW_PRESS)
                movement = movement + right;
            if (glfwGetKey(window, GLFW_KEY_Q) == GLFW_PRESS)
                movement.y += 1.0f;
            if (glfwGetKey(window, GLFW_KEY_E) == GLFW_PRESS)
                movement.y -= 1.0f;
            if (dot(movement, movement) > 0.0f)
                focusOffset = focusOffset + normalize(movement) * moveSpeed;
        } else if (orbitEnabled && !io.WantCaptureMouse &&
                   glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS) {
            yaw += deltaX * 0.008f;
            pitch = std::clamp(pitch + deltaY * 0.008f, -1.35f, 1.35f);
        }
    }

    void scroll(float amount) {
        distance = std::clamp(distance - amount * 0.45f, 2.5f, 14.0f);
    }
};

} // namespace physics_simulator
