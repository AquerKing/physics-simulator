#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#define GL_GLEXT_PROTOTYPES 1
#include <GLFW/glfw3.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <vector>

namespace
{
constexpr float kPi = 3.14159265359f;
constexpr float kGravity = 9.81f;
constexpr float kDegrees = kPi / 180.0f;

struct Vec3
{
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;

    Vec3 operator+(const Vec3& rhs) const { return {x + rhs.x, y + rhs.y, z + rhs.z}; }
    Vec3 operator-(const Vec3& rhs) const { return {x - rhs.x, y - rhs.y, z - rhs.z}; }
    Vec3 operator*(float value) const { return {x * value, y * value, z * value}; }
};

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

struct Mat4
{
    float value[16]{};

    static Mat4 identity()
    {
        Mat4 result{};
        result.value[0] = 1.0f;
        result.value[5] = 1.0f;
        result.value[10] = 1.0f;
        result.value[15] = 1.0f;
        return result;
    }
};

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

struct PendulumState
{
    float angle = 5.0f * kDegrees;
    float angularVelocity = 0.0f;
    float length = 1.0f;
    float mass = 0.2f;
};

struct PendulumPose
{
    Vec3 pivot;
    Vec3 direction;
    Vec3 bobPosition;
};

struct NewtonState
{
    float mass[5]{0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
    float angle[5]{};
    float velocity[5]{};
    float releaseAngle = 30.0f;
    int raisedCount = 1;

    void reset()
    {
        for (int index = 0; index < 5; ++index)
        {
            angle[index] = index < raisedCount ? -releaseAngle * kDegrees : 0.0f;
            velocity[index] = 0.0f;
        }
    }

    void step(float dt)
    {
        constexpr float length = 1.0f;
        constexpr float diameter = 0.24f;
        for (int index = 0; index < 5; ++index)
        {
            velocity[index] -= kGravity / length * std::sin(angle[index]) * dt;
            angle[index] += velocity[index] * dt;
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
};

PendulumPose makePendulumPose(const PendulumState& state, const Vec3& pivot)
{
    const Vec3 direction{std::sin(state.angle), -std::cos(state.angle), 0.0f};
    return {pivot, direction, pivot + direction * state.length};
}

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

    void update(GLFWwindow* window, const ImGuiIO& io)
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

        if (!io.WantCaptureMouse && glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS)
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

struct Vertex
{
    float position[3];
    float normal[3];
};

struct Mesh
{
    GLuint vao = 0;
    GLuint vbo = 0;
    GLuint ebo = 0;
    GLsizei indexCount = 0;

    void upload(const std::vector<Vertex>& vertices, const std::vector<unsigned int>& indices)
    {
        indexCount = static_cast<GLsizei>(indices.size());
        glGenVertexArrays(1, &vao);
        glGenBuffers(1, &vbo);
        glGenBuffers(1, &ebo);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(vertices.size() * sizeof(Vertex)), vertices.data(), GL_STATIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, static_cast<GLsizeiptr>(indices.size() * sizeof(unsigned int)), indices.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), reinterpret_cast<void*>(0));
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex), reinterpret_cast<void*>(sizeof(float) * 3));
        glBindVertexArray(0);
    }

    void draw() const
    {
        glBindVertexArray(vao);
        glDrawElements(GL_TRIANGLES, indexCount, GL_UNSIGNED_INT, nullptr);
    }

    void destroy()
    {
        glDeleteBuffers(1, &ebo);
        glDeleteBuffers(1, &vbo);
        glDeleteVertexArrays(1, &vao);
    }
};

Mesh makeCube()
{
    const float positions[6][4][3] = {
        {{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}},
        {{1, -1, -1}, {-1, -1, -1}, {-1, 1, -1}, {1, 1, -1}},
        {{-1, 1, 1}, {1, 1, 1}, {1, 1, -1}, {-1, 1, -1}},
        {{-1, -1, -1}, {1, -1, -1}, {1, -1, 1}, {-1, -1, 1}},
        {{1, -1, 1}, {1, -1, -1}, {1, 1, -1}, {1, 1, 1}},
        {{-1, -1, -1}, {-1, -1, 1}, {-1, 1, 1}, {-1, 1, -1}}};
    const Vec3 normals[6] = {{0, 0, 1}, {0, 0, -1}, {0, 1, 0}, {0, -1, 0}, {1, 0, 0}, {-1, 0, 0}};
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (int face = 0; face < 6; ++face)
    {
        for (int vertex = 0; vertex < 4; ++vertex)
            vertices.push_back({{positions[face][vertex][0], positions[face][vertex][1], positions[face][vertex][2]}, {normals[face].x, normals[face].y, normals[face].z}});
        const unsigned int base = static_cast<unsigned int>(face * 4);
        indices.insert(indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

Mesh makeSphere(int rings, int segments)
{
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (int ring = 0; ring <= rings; ++ring)
    {
        const float v = static_cast<float>(ring) / static_cast<float>(rings);
        const float phi = v * kPi;
        for (int segment = 0; segment <= segments; ++segment)
        {
            const float u = static_cast<float>(segment) / static_cast<float>(segments);
            const float theta = u * 2.0f * kPi;
            const Vec3 normal{std::sin(phi) * std::cos(theta), std::cos(phi), std::sin(phi) * std::sin(theta)};
            vertices.push_back({{normal.x, normal.y, normal.z}, {normal.x, normal.y, normal.z}});
        }
    }
    for (int ring = 0; ring < rings; ++ring)
    {
        for (int segment = 0; segment < segments; ++segment)
        {
            const unsigned int row = static_cast<unsigned int>(ring * (segments + 1) + segment);
            const unsigned int next = row + static_cast<unsigned int>(segments + 1);
            indices.insert(indices.end(), {row, next, row + 1, row + 1, next, next + 1});
        }
    }
    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

GLuint compileShader(GLenum type, const char* source)
{
    const GLuint shader = glCreateShader(type);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    GLint success = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success)
    {
        char log[2048]{};
        glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Shader compilation failed: %s\n", log);
    }
    return shader;
}

GLuint makeProgram(const char* vertexSource, const char* fragmentSource)
{
    const GLuint vertex = compileShader(GL_VERTEX_SHADER, vertexSource);
    const GLuint fragment = compileShader(GL_FRAGMENT_SHADER, fragmentSource);
    const GLuint program = glCreateProgram();
    glAttachShader(program, vertex);
    glAttachShader(program, fragment);
    glLinkProgram(program);
    GLint success = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success)
    {
        char log[2048]{};
        glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Shader linking failed: %s\n", log);
    }
    glDeleteShader(vertex);
    glDeleteShader(fragment);
    return program;
}

struct DrawItem
{
    const Mesh* mesh;
    Mat4 model;
    Vec3 color;
};

void addBar(std::vector<DrawItem>& items, const Mesh& cube, const Vec3& start, const Vec3& end, float radius, const Vec3& color)
{
    const Vec3 direction = end - start;
    const float length = std::sqrt(dot(direction, direction));
    if (length < 0.0001f)
        return;
    const Vec3 vertical = direction * (1.0f / length);
    const Vec3 reference = std::abs(vertical.z) < 0.9f ? Vec3{0.0f, 0.0f, 1.0f} : Vec3{1.0f, 0.0f, 0.0f};
    const Vec3 horizontal = normalize(cross(vertical, reference));
    const Vec3 depth = cross(horizontal, vertical);
    Mat4 orientation = Mat4::identity();
    orientation.value[0] = horizontal.x;
    orientation.value[1] = horizontal.y;
    orientation.value[2] = horizontal.z;
    orientation.value[4] = vertical.x;
    orientation.value[5] = vertical.y;
    orientation.value[6] = vertical.z;
    orientation.value[8] = depth.x;
    orientation.value[9] = depth.y;
    orientation.value[10] = depth.z;
    items.push_back({&cube, translate((start + end) * 0.5f) * orientation * scale({radius, length * 0.5f, radius}), color});
}

void addStand(std::vector<DrawItem>& items, const Mesh& cube, float centerX, float width, float height)
{
    const Vec3 metal{0.24f, 0.29f, 0.33f};
    const Vec3 base{0.12f, 0.16f, 0.19f};
    items.push_back({&cube, translate({centerX, 0.10f, 0.0f}) * scale({width * 0.55f, 0.10f, 0.48f}), base});
    for (float side : {-1.0f, 1.0f})
        addBar(items, cube, {centerX + side * width * 0.5f, 0.20f, 0.0f}, {centerX + side * width * 0.5f, height, 0.0f}, 0.045f, metal);
    addBar(items, cube, {centerX - width * 0.5f, height, 0.0f}, {centerX + width * 0.5f, height, 0.0f}, 0.055f, metal);
}

void drawDepthItems(GLint modelLocation, const std::vector<DrawItem>& items)
{
    for (const DrawItem& item : items)
    {
        glUniformMatrix4fv(modelLocation, 1, GL_FALSE, item.model.value);
        item.mesh->draw();
    }
}

void drawLitItems(GLint modelLocation, GLint colorLocation, const std::vector<DrawItem>& items)
{
    for (const DrawItem& item : items)
    {
        glUniformMatrix4fv(modelLocation, 1, GL_FALSE, item.model.value);
        glUniform3f(colorLocation, item.color.x, item.color.y, item.color.z);
        item.mesh->draw();
    }
}

void glfwErrorCallback(int error, const char* description)
{
    std::fprintf(stderr, "GLFW Error %d: %s\n", error, description);
}

void scrollCallback(GLFWwindow* window, double, double yOffset)
{
    auto* camera = static_cast<Camera*>(glfwGetWindowUserPointer(window));
    if (camera != nullptr)
        camera->scroll(static_cast<float>(yOffset));
}
} // namespace

int main()
{
    glfwSetErrorCallback(glfwErrorCallback);
    if (!glfwInit())
        return 1;

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
#ifdef __APPLE__
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#endif

    GLFWwindow* window = glfwCreateWindow(1280, 800, "Physics Simulator - Pendulum Lab", nullptr, nullptr);
    if (window == nullptr)
    {
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();
    ImGui::GetStyle().FrameRounding = 3.0f;
    ImGui::GetStyle().GrabRounding = 3.0f;

    if (!ImGui_ImplGlfw_InitForOpenGL(window, true) || !ImGui_ImplOpenGL3_Init("#version 330"))
    {
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }

    const char* depthVertexSource = R"GLSL(
        #version 330 core
        layout(location = 0) in vec3 aPosition;
        uniform mat4 uLightSpace;
        uniform mat4 uModel;
        void main() { gl_Position = uLightSpace * uModel * vec4(aPosition, 1.0); }
    )GLSL";
    const char* depthFragmentSource = R"GLSL(
        #version 330 core
        void main() {}
    )GLSL";
    const char* litVertexSource = R"GLSL(
        #version 330 core
        layout(location = 0) in vec3 aPosition;
        layout(location = 1) in vec3 aNormal;
        uniform mat4 uProjection;
        uniform mat4 uView;
        uniform mat4 uModel;
        uniform mat4 uLightSpace;
        out vec3 vWorldPosition;
        out vec3 vWorldNormal;
        out vec4 vLightPosition;
        void main()
        {
            vec4 worldPosition = uModel * vec4(aPosition, 1.0);
            vWorldPosition = worldPosition.xyz;
            vWorldNormal = mat3(transpose(inverse(uModel))) * aNormal;
            vLightPosition = uLightSpace * worldPosition;
            gl_Position = uProjection * uView * worldPosition;
        }
    )GLSL";
    const char* litFragmentSource = R"GLSL(
        #version 330 core
        in vec3 vWorldPosition;
        in vec3 vWorldNormal;
        in vec4 vLightPosition;
        uniform vec3 uColor;
        uniform vec3 uLightDirection;
        uniform vec3 uLightColor;
        uniform sampler2D uShadowMap;
        uniform bool uEnableShadows;
        out vec4 fragColor;
        float shadowFactor()
        {
            if (!uEnableShadows) return 0.0;
            vec3 projected = vLightPosition.xyz / vLightPosition.w;
            projected = projected * 0.5 + 0.5;
            if (projected.z > 1.0 || projected.x < 0.0 || projected.x > 1.0 || projected.y < 0.0 || projected.y > 1.0)
                return 0.0;
            float bias = max(0.004 * (1.0 - dot(normalize(vWorldNormal), normalize(-uLightDirection))), 0.0008);
            vec2 texelSize = 1.0 / textureSize(uShadowMap, 0);
            float shadow = 0.0;
            for (int x = -1; x <= 1; ++x)
                for (int y = -1; y <= 1; ++y)
                    shadow += projected.z - bias > texture(uShadowMap, projected.xy + vec2(x, y) * texelSize).r ? 1.0 : 0.0;
            return shadow / 9.0;
        }
        void main()
        {
            vec3 normal = normalize(vWorldNormal);
            vec3 lightDirection = normalize(-uLightDirection);
            float diffuse = max(dot(normal, lightDirection), 0.0);
            float shadow = shadowFactor();
            vec3 ambient = uColor * 0.42;
            vec3 lit = uColor * (ambient + uLightColor * diffuse * (1.0 - shadow));
            fragColor = vec4(lit, 1.0);
        }
    )GLSL";

    const GLuint depthProgram = makeProgram(depthVertexSource, depthFragmentSource);
    const GLuint litProgram = makeProgram(litVertexSource, litFragmentSource);
    const GLint depthModelLocation = glGetUniformLocation(depthProgram, "uModel");
    const GLint depthLightSpaceLocation = glGetUniformLocation(depthProgram, "uLightSpace");
    const GLint projectionLocation = glGetUniformLocation(litProgram, "uProjection");
    const GLint viewLocation = glGetUniformLocation(litProgram, "uView");
    const GLint modelLocation = glGetUniformLocation(litProgram, "uModel");
    const GLint lightSpaceLocation = glGetUniformLocation(litProgram, "uLightSpace");
    const GLint colorLocation = glGetUniformLocation(litProgram, "uColor");
    const GLint lightDirectionLocation = glGetUniformLocation(litProgram, "uLightDirection");
    const GLint lightColorLocation = glGetUniformLocation(litProgram, "uLightColor");
    const GLint shadowMapLocation = glGetUniformLocation(litProgram, "uShadowMap");
    const GLint enableShadowsLocation = glGetUniformLocation(litProgram, "uEnableShadows");

    Mesh cube = makeCube();
    Mesh sphere = makeSphere(24, 32);

    PendulumState pendulum;
    NewtonState newton;
    newton.reset();
    float singleAngle = 5.0f;
    float coneLength = 1.0f;
    float coneSpeed = 2.0f;
    float coneMass = 0.2f;
    float simulationTime = 0.0f;
    float accumulator = 0.0f;
    double lastFrame = glfwGetTime();
    bool running = true;
    int mode = 0;
    Camera camera;
    camera.target = {0.0f, 1.5f, 0.0f};
    glfwSetWindowUserPointer(window, &camera);
    glfwSetScrollCallback(window, scrollCallback);

    GLuint shadowFramebuffer = 0;
    GLuint shadowTexture = 0;
    constexpr int shadowSize = 2048;
    glGenFramebuffers(1, &shadowFramebuffer);
    glGenTextures(1, &shadowTexture);
    glBindTexture(GL_TEXTURE_2D, shadowTexture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, shadowSize, shadowSize, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    const float borderColor[] = {1.0f, 1.0f, 1.0f, 1.0f};
    glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, borderColor);
    glBindFramebuffer(GL_FRAMEBUFFER, shadowFramebuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, shadowTexture, 0);
    glDrawBuffer(GL_NONE);
    glReadBuffer(GL_NONE);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        std::fprintf(stderr, "Shadow framebuffer is incomplete.\n");
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    const Vec3 lightDirection = normalize({-0.55f, -1.0f, -0.4f});
    const Vec3 lightPosition = lightDirection * -10.0f;
    const Mat4 lightSpace = orthographic(-8.0f, 8.0f, -5.0f, 7.0f, 1.0f, 25.0f) * lookAt(lightPosition, {0.0f, 1.2f, 0.0f}, {0.0f, 1.0f, 0.0f});
    bool enableShadows = true;
    bool showDemoWindow = false;
    ImVec4 clearColor(0.24f, 0.52f, 0.82f, 1.0f);

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_CULL_FACE);
    glCullFace(GL_BACK);

    while (!glfwWindowShouldClose(window))
    {
        glfwPollEvents();
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        camera.update(window, io);

        if (showDemoWindow)
            ImGui::ShowDemoWindow(&showDemoWindow);
        ImGui::Begin("Pendulum Laboratory");
        const char* modes[] = {"Simple pendulum", "Newton's cradle", "Conical pendulum"};
        if (ImGui::Combo("Experiment", &mode, modes, 3))
        {
            simulationTime = 0.0f;
            accumulator = 0.0f;
            newton.reset();
        }
        ImGui::Separator();
        bool reset = ImGui::Button(running ? "Pause" : "Resume");
        if (reset)
            running = !running;
        ImGui::SameLine();
        reset = ImGui::Button("Reset");
        if (mode == 0)
        {
            reset |= ImGui::SliderFloat("Length (m)", &pendulum.length, 0.5f, 2.0f, "%.2f");
            reset |= ImGui::SliderFloat("Release angle (deg)", &singleAngle, 2.0f, 15.0f, "%.1f");
            ImGui::SliderFloat("Bob mass (kg)", &pendulum.mass, 0.05f, 0.5f, "%.2f");
            ImGui::Text("Period: %.2f s", 2.0f * kPi * std::sqrt(pendulum.length / kGravity));
        }
        else if (mode == 1)
        {
            reset |= ImGui::SliderInt("Raised balls", &newton.raisedCount, 1, 3);
            reset |= ImGui::SliderFloat("Release angle (deg)", &newton.releaseAngle, 10.0f, 90.0f, "%.1f");
            for (int index = 0; index < 5; ++index)
            {
                char label[32];
                std::snprintf(label, sizeof(label), "Ball %d mass (kg)", index + 1);
                ImGui::SliderFloat(label, &newton.mass[index], 0.05f, 0.5f, "%.2f");
            }
        }
        else
        {
            reset |= ImGui::SliderFloat("Length (m)", &coneLength, 0.5f, 2.0f, "%.2f");
            reset |= ImGui::SliderFloat("Angular speed (rad/s)", &coneSpeed, 0.5f, 5.0f, "%.2f");
            ImGui::SliderFloat("Bob mass (kg)", &coneMass, 0.05f, 0.5f, "%.2f");
            if (coneSpeed * coneSpeed * coneLength <= kGravity)
                ImGui::TextWrapped("Speed too low for a steady cone: bob hangs vertically.");
            else
                ImGui::Text("Cone angle: %.1f deg", std::acos(kGravity / (coneSpeed * coneSpeed * coneLength)) / kDegrees);
        }
        if (reset)
        {
            simulationTime = 0.0f;
            accumulator = 0.0f;
            newton.reset();
        }
        ImGui::Checkbox("Enable shadow map", &enableShadows);
        ImGui::Text("Drag to orbit, scroll to zoom");
        ImGui::Checkbox("Show ImGui Demo", &showDemoWindow);
        ImGui::Text("FPS %.1f", io.Framerate);
        ImGui::End();

        const double now = glfwGetTime();
        const float frameTime = std::min(0.05f, static_cast<float>(now - lastFrame));
        lastFrame = now;
        if (running)
        {
            simulationTime += frameTime;
            if (mode == 1)
            {
                accumulator += frameTime;
                while (accumulator >= 1.0f / 480.0f)
                {
                    newton.step(1.0f / 480.0f);
                    accumulator -= 1.0f / 480.0f;
                }
            }
        }
        std::vector<DrawItem> items = {
            {&cube, translate({0.0f, -0.12f, 0.0f}) * scale({6.0f, 0.12f, 4.5f}), {0.34f, 0.37f, 0.40f}}};
        const Vec3 steel{0.70f, 0.75f, 0.79f};
        const Vec3 stringColor{0.82f, 0.80f, 0.71f};
        if (mode == 0)
        {
            addStand(items, cube, 0.0f, 1.5f, 2.8f);
            pendulum.angle = singleAngle * kDegrees * std::cos(std::sqrt(kGravity / pendulum.length) * simulationTime);
            const PendulumPose pose = makePendulumPose(pendulum, {0.0f, 2.8f, 0.0f});
            addBar(items, cube, pose.pivot, pose.bobPosition, 0.008f, stringColor);
            items.push_back({&sphere, translate(pose.bobPosition) * scale({0.12f, 0.12f, 0.12f}), steel});
            items.push_back({&sphere, translate(pose.pivot) * scale({0.07f, 0.07f, 0.07f}), steel});
        }
        else if (mode == 1)
        {
            addStand(items, cube, 0.0f, 2.1f, 2.6f);
            for (int index = 0; index < 5; ++index)
            {
                const Vec3 pivot{(index - 2) * 0.24f, 2.6f, 0.0f};
                const Vec3 bob = pivot + Vec3{std::sin(newton.angle[index]), -std::cos(newton.angle[index]), 0.0f};
                addBar(items, cube, pivot, bob, 0.007f, stringColor);
                items.push_back({&sphere, translate(bob) * scale({0.12f, 0.12f, 0.12f}), steel});
            }
        }
        else
        {
            addStand(items, cube, 0.0f, 1.8f, 2.8f);
            items.push_back({&cube, translate({0.0f, 0.22f, 0.0f}) * scale({1.25f, 0.035f, 1.25f}), {0.69f, 0.55f, 0.32f}});
            const float cosine = std::min(1.0f, kGravity / (coneSpeed * coneSpeed * coneLength));
            const float radius = coneLength * std::sqrt(1.0f - cosine * cosine);
            const Vec3 pivot{0.0f, 2.8f, 0.0f};
            const Vec3 bob{radius * std::cos(coneSpeed * simulationTime), pivot.y - coneLength * cosine, radius * std::sin(coneSpeed * simulationTime)};
            addBar(items, cube, pivot, bob, 0.008f, stringColor);
            items.push_back({&sphere, translate(bob) * scale({0.12f, 0.12f, 0.12f}), steel});
            items.push_back({&sphere, translate(pivot) * scale({0.07f, 0.07f, 0.07f}), steel});
        }

        if (enableShadows)
        {
            glViewport(0, 0, shadowSize, shadowSize);
            glBindFramebuffer(GL_FRAMEBUFFER, shadowFramebuffer);
            glClear(GL_DEPTH_BUFFER_BIT);
            glUseProgram(depthProgram);
            glUniformMatrix4fv(depthLightSpaceLocation, 1, GL_FALSE, lightSpace.value);
            glCullFace(GL_FRONT);
            drawDepthItems(depthModelLocation, items);
            glCullFace(GL_BACK);
            glBindFramebuffer(GL_FRAMEBUFFER, 0);
        }

        int displayWidth = 0;
        int displayHeight = 0;
        glfwGetFramebufferSize(window, &displayWidth, &displayHeight);
        glViewport(0, 0, displayWidth, displayHeight);
        glClearColor(clearColor.x, clearColor.y, clearColor.z, clearColor.w);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glUseProgram(litProgram);
        const Mat4 projection = perspective(45.0f * kPi / 180.0f, displayHeight > 0 ? static_cast<float>(displayWidth) / static_cast<float>(displayHeight) : 1.0f, 0.05f, 40.0f);
        const Mat4 view = camera.view();
        glUniformMatrix4fv(projectionLocation, 1, GL_FALSE, projection.value);
        glUniformMatrix4fv(viewLocation, 1, GL_FALSE, view.value);
        glUniformMatrix4fv(lightSpaceLocation, 1, GL_FALSE, lightSpace.value);
        glUniform3f(lightDirectionLocation, lightDirection.x, lightDirection.y, lightDirection.z);
        glUniform3f(lightColorLocation, 1.0f, 0.92f, 0.78f);
        glUniform1i(shadowMapLocation, 0);
        glUniform1i(enableShadowsLocation, enableShadows ? 1 : 0);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, shadowTexture);
        drawLitItems(modelLocation, colorLocation, items);

        ImGui::Render();
        glDisable(GL_DEPTH_TEST);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glEnable(GL_DEPTH_TEST);
        glfwSwapBuffers(window);
    }

    glDeleteFramebuffers(1, &shadowFramebuffer);
    glDeleteTextures(1, &shadowTexture);
    glDeleteProgram(depthProgram);
    glDeleteProgram(litProgram);
    cube.destroy();
    sphere.destroy();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
