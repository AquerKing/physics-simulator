#include "simulation.hpp"
#include <algorithm>
#include <cmath>
namespace physics_simulator {
void NewtonState::reset()
    {
        for (int index = 0; index < 5; ++index)
        {
            angle[index] = index < raisedCount ? -releaseAngle * kDegrees : 0.0f;
            velocity[index] = 0.0f;
        }
    }

void NewtonState::step(float dt)
    {
        constexpr float length = 1.0f;
        constexpr float diameter = 0.215f;
        for (int index = 0; index < 5; ++index)
        {
            velocity[index] -= kGravity / length * std::sin(angle[index]) * dt;
            angle[index] += velocity[index] * dt;
            constexpr float maxSupportClearAngle = 89.5f * kDegrees;
            if (angle[index] > maxSupportClearAngle)
            {
                angle[index] = maxSupportClearAngle;
                velocity[index] = 0.0f;
            }
            else if (angle[index] < -maxSupportClearAngle)
            {
                angle[index] = -maxSupportClearAngle;
                velocity[index] = 0.0f;
            }
        }
        for (int pass = 0; pass < 4; ++pass)
        {
            for (int index = 0; index < 4; ++index)
            {
                const float leftX = index * diameter + length * std::sin(angle[index]);
                const float rightX = (index + 1) * diameter + length * std::sin(angle[index + 1]);
                if (rightX - leftX >= diameter)
                    continue;
                const float leftSpeed = length * std::cos(angle[index]) * velocity[index];
                const float rightSpeed = length * std::cos(angle[index + 1]) * velocity[index + 1];
                const float overlap = diameter - (rightX - leftX);
                const float totalMass = mass[index] + mass[index + 1];
                angle[index] -= overlap * mass[index + 1] / totalMass / (length * std::max(0.15f, std::cos(angle[index])));
                angle[index + 1] += overlap * mass[index] / totalMass / (length * std::max(0.15f, std::cos(angle[index + 1])));
                if (leftSpeed > rightSpeed)
                {
                    const float impulse = 2.0f * (leftSpeed - rightSpeed) / (1.0f / mass[index] + 1.0f / mass[index + 1]);
                    velocity[index] -= impulse / (mass[index] * length * std::max(0.15f, std::cos(angle[index])));
                    velocity[index + 1] += impulse / (mass[index + 1] * length * std::max(0.15f, std::cos(angle[index + 1])));
                }
            }
        }
    }
CradleResults calculateCradleResults(const CradleTrial& trial)
{
    CradleResults result;
    result.inputSpeed = std::sqrt(2.0f * kGravity * trial.inputHeight);
    for (int index = 0; index < trial.count; ++index)
    {
        result.outputSpeeds[index] = std::sqrt(2.0f * kGravity * trial.outputHeights[index]);
        result.momentumBefore += trial.inputMasses[index] * result.inputSpeed;
        result.momentumAfter += trial.outputMasses[index] * result.outputSpeeds[index];
        result.energyBefore += trial.inputMasses[index] * kGravity * trial.inputHeight;
        result.energyAfter += trial.outputMasses[index] * kGravity * trial.outputHeights[index];
    }
    if (result.momentumBefore > 0.0f)
        result.momentumDeviationPercent = 100.0f * std::abs(result.momentumAfter - result.momentumBefore) / result.momentumBefore;
    if (result.energyBefore > 0.0f)
        result.energyLossPercent = 100.0f * (result.energyBefore - result.energyAfter) / result.energyBefore;
    return result;
}

PendulumPose makePendulumPose(const PendulumState& state, const Vec3& pivot)
{
    const Vec3 direction{std::sin(state.angle), -std::cos(state.angle), 0.0f};
    return {pivot, direction, pivot + direction * state.length};
}

}
