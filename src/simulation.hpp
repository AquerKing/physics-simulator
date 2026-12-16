#pragma once
#include "math.hpp"
namespace physics_simulator {
struct PendulumState { float angle = 5.0f * kDegrees; float angularVelocity = 0.0f; float length = 1.0f; float mass = 0.2f; };
struct PendulumPose { Vec3 pivot; Vec3 direction; Vec3 bobPosition; };
struct NewtonState { float mass[5]{0.1f,0.1f,0.1f,0.1f,0.1f}; float angle[5]{}; float velocity[5]{}; float releaseAngle=30.0f; int raisedCount=1; void reset(); void step(float dt); };
PendulumPose makePendulumPose(const PendulumState&, const Vec3&);
}
