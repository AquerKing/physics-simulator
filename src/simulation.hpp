#pragma once
#include "math.hpp"
#include "physics_parameters.hpp"

namespace physics_simulator {
struct PendulumState {
    float angle = 5.0f * kDegrees;
    float angularVelocity = 0.0f;
    float length = 1.0f;
    float mass = 0.2f;
};

struct PendulumPose {
    Vec3 pivot;
    Vec3 direction;
    Vec3 bobPosition;
};

struct NewtonState {
    float mass[5]{0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    float angle[5]{};
    float velocity[5]{};
    float releaseAngle = 30.0f;
    int raisedCount = 1;
    void reset();
    void step(float dt);
};

// One collision trial: heights are measured relative to each ball's lowest position.
struct CradleTrial {
    int count = 1;
    float inputHeight = 0.0f;
    float outputHeights[3]{};
    float inputMasses[3]{};
    float outputMasses[3]{};
};

struct CradleResults {
    float inputSpeed = 0.0f;
    float outputSpeeds[3]{};
    float momentumBefore = 0.0f;
    float momentumAfter = 0.0f;
    float momentumDeviationPercent = 0.0f;
    float energyBefore = 0.0f;
    float energyAfter = 0.0f;
    float energyLossPercent = 0.0f;
};

CradleResults calculateCradleResults(const CradleTrial& trial);
PendulumPose makePendulumPose(const PendulumState&, const Vec3&);
} // namespace physics_simulator
