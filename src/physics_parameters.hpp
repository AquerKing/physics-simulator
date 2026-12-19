#pragma once

namespace physics_simulator {

struct PhysicsParameters {
    float gravity = 9.81f;
    float airDensity = 1.225f;
    float airDragCoefficient = 0.47f;
    float airResistanceMultiplier = 1.0f;

    float pendulumMinimumAngle = 2.0f;
    float pendulumMaximumAngle = 15.0f;
    float cradleMaximumAngle = 89.5f;
    float conicalMaximumAngularSpeed = 4.0f;

    float newtonPendulumLength = 1.0f;
    float newtonBallDiameter = 0.215f;
};

inline PhysicsParameters physicsParameters{};

} // namespace physics_simulator
