#include "math.hpp"
namespace physics_simulator {
Mat4 Mat4::identity()
{
    Mat4 result{};
    result.value[0] = result.value[5] = result.value[10] = result.value[15] = 1.0f;
    return result;
}
float dot(const Vec3& a, const Vec3& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

Vec3 cross(const Vec3& a, const Vec3& b)
{
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x};
}

Vec3 normalize(const Vec3& value)
{
    const float length = std::sqrt(dot(value, value));
    return length > 0.00001f ? value * (1.0f / length) : Vec3{};
}



Mat4 operator*(const Mat4& a, const Mat4& b)
{
    Mat4 result{};
    for (int column = 0; column < 4; ++column)
    {
        for (int row = 0; row < 4; ++row)
        {
            result.value[column * 4 + row] =
                a.value[0 * 4 + row] * b.value[column * 4 + 0] +
                a.value[1 * 4 + row] * b.value[column * 4 + 1] +
                a.value[2 * 4 + row] * b.value[column * 4 + 2] +
                a.value[3 * 4 + row] * b.value[column * 4 + 3];
        }
    }
    return result;
}

Mat4 translate(const Vec3& position)
{
    Mat4 result = Mat4::identity();
    result.value[12] = position.x;
    result.value[13] = position.y;
    result.value[14] = position.z;
    return result;
}

Mat4 scale(const Vec3& amount)
{
    Mat4 result = Mat4::identity();
    result.value[0] = amount.x;
    result.value[5] = amount.y;
    result.value[10] = amount.z;
    return result;
}

Mat4 rotateZ(float angle)
{
    Mat4 result = Mat4::identity();
    const float cosine = std::cos(angle);
    const float sine = std::sin(angle);
    result.value[0] = cosine;
    result.value[1] = sine;
    result.value[4] = -sine;
    result.value[5] = cosine;
    return result;
}

Mat4 perspective(float fovY, float aspect, float nearPlane, float farPlane)
{
    Mat4 result{};
    const float tangent = std::tan(fovY * 0.5f);
    result.value[0] = 1.0f / (aspect * tangent);
    result.value[5] = 1.0f / tangent;
    result.value[10] = -(farPlane + nearPlane) / (farPlane - nearPlane);
    result.value[11] = -1.0f;
    result.value[14] = -(2.0f * farPlane * nearPlane) / (farPlane - nearPlane);
    return result;
}

Mat4 orthographic(float left, float right, float bottom, float top, float nearPlane, float farPlane)
{
    Mat4 result = Mat4::identity();
    result.value[0] = 2.0f / (right - left);
    result.value[5] = 2.0f / (top - bottom);
    result.value[10] = -2.0f / (farPlane - nearPlane);
    result.value[12] = -(right + left) / (right - left);
    result.value[13] = -(top + bottom) / (top - bottom);
    result.value[14] = -(farPlane + nearPlane) / (farPlane - nearPlane);
    return result;
}

Mat4 lookAt(const Vec3& eye, const Vec3& target, const Vec3& up)
{
    const Vec3 forward = normalize(target - eye);
    const Vec3 right = normalize(cross(forward, up));
    const Vec3 correctedUp = cross(right, forward);

    Mat4 result = Mat4::identity();
    result.value[0] = right.x;
    result.value[1] = correctedUp.x;
    result.value[2] = -forward.x;
    result.value[4] = right.y;
    result.value[5] = correctedUp.y;
    result.value[6] = -forward.y;
    result.value[8] = right.z;
    result.value[9] = correctedUp.z;
    result.value[10] = -forward.z;
    result.value[12] = -dot(right, eye);
    result.value[13] = -dot(correctedUp, eye);
    result.value[14] = dot(forward, eye);
    return result;
}

}
