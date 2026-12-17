#pragma once
#include "math.hpp"
#include "imgui.h"
#include <GLFW/glfw3.h>
#include <algorithm>
#include <cmath>
namespace physics_simulator {
struct Camera
{
    Vec3 target{0.0f, 1.25f, 0.0f};
    float yaw = 2.25f;
    float pitch = 0.42f;
    float distance = 7.0f;
    double lastX = 0.0;
    double lastY = 0.0;
    bool hasCursor = false;

    Vec3 position() const
    {
        const float horizontal = distance * std::cos(pitch);
        return target + Vec3{
            horizontal * std::cos(yaw),
            distance * std::sin(pitch),
            horizontal * std::sin(yaw)};
    }

    Mat4 view() const { return lookAt(position(), target, {0.0f, 1.0f, 0.0f}); }

    void update(GLFWwindow* window, const ImGuiIO& io, bool orbitEnabled = true)
    {
        double mouseX = 0.0;
        double mouseY = 0.0;
        glfwGetCursorPos(window, &mouseX, &mouseY);
        if (!hasCursor)
        {
            lastX = mouseX;
            lastY = mouseY;
            hasCursor = true;
        }

        const float deltaX = static_cast<float>(mouseX - lastX);
        const float deltaY = static_cast<float>(mouseY - lastY);
        lastX = mouseX;
        lastY = mouseY;

        if (orbitEnabled && !io.WantCaptureMouse && glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS)
        {
            yaw += deltaX * 0.008f;
            pitch = std::clamp(pitch + deltaY * 0.008f, -1.35f, 1.35f);
        }
    }

    void scroll(float amount)
    {
        distance = std::clamp(distance - amount * 0.45f, 2.5f, 14.0f);
    }
};

}
