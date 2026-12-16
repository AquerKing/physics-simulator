#pragma once
#include <cmath>

namespace physics_simulator {

constexpr float kPi = 3.14159265359f;
constexpr float kGravity = 9.81f;
constexpr float kDegrees = kPi / 180.0f;

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3 operator+(const Vec3 &rhs) const {
        return {x + rhs.x, y + rhs.y, z + rhs.z};
    }
    Vec3 operator-(const Vec3 &rhs) const {
        return {x - rhs.x, y - rhs.y, z - rhs.z};
    }
    Vec3 operator*(float value) const {
        return {x * value, y * value, z * value};
    }
};

float dot(const Vec3 &, const Vec3 &);
Vec3 cross(const Vec3 &, const Vec3 &);
Vec3 normalize(const Vec3 &);

struct Mat4 {
    float value[16]{};
    static Mat4 identity();
};

Mat4 operator*(const Mat4 &, const Mat4 &);
Mat4 translate(const Vec3 &);
Mat4 scale(const Vec3 &);
Mat4 rotateZ(float);
Mat4 perspective(float, float, float, float);
Mat4 orthographic(float, float, float, float, float, float);
Mat4 lookAt(const Vec3 &, const Vec3 &, const Vec3 &);

} // namespace physics_simulator
