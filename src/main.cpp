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
    // This is the boundary where a future physics solver can publish its state.
    float angle = 0.18f;
    float angularVelocity = 0.0f;
    float length = 1.65f;
    float mass = 1.0f;
};

struct PendulumPose
{
    Vec3 pivot;
    Vec3 direction;
    Vec3 bobPosition;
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
            vec3 ambient = uColor * 0.25;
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
    Camera camera;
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
    ImVec4 clearColor(0.055f, 0.075f, 0.10f, 1.0f);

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
        ImGui::Begin("Pendulum Experiment");
        ImGui::Text("3D laboratory scene");
        ImGui::Separator();
        ImGui::Checkbox("Enable shadow map", &enableShadows);
        ImGui::SliderFloat("Pendulum angle", &pendulum.angle, -0.75f, 0.75f, "%.2f rad");
        ImGui::Text("Length: %.2f m", pendulum.length);
        ImGui::Text("Camera distance: %.2f", camera.distance);
        ImGui::Checkbox("Show ImGui Demo", &showDemoWindow);
        ImGui::Text("FPS %.1f", io.Framerate);
        ImGui::End();

        const Vec3 pivot{0.0f, 3.0f, 0.0f};
        const PendulumPose pendulumPose = makePendulumPose(pendulum, pivot);
        const float rodRadius = 0.022f;
        const float pivotRadius = 0.12f;
        const float bobRadius = 0.23f;
        const float visibleRodLength = std::max(0.05f, pendulum.length - pivotRadius - bobRadius);
        const Vec3 rodCenter = pendulumPose.pivot + pendulumPose.direction * (pivotRadius + visibleRodLength * 0.5f);
        std::vector<DrawItem> items = {
            {&cube, translate({0.0f, -0.12f, 0.0f}) * scale({6.0f, 0.12f, 4.5f}), {0.34f, 0.37f, 0.40f}},
            {&cube, translate({0.0f, 0.16f, -0.52f}) * scale({1.65f, 0.16f, 0.95f}), {0.16f, 0.20f, 0.25f}},
            {&cube, translate({0.0f, 1.65f, -1.05f}) * scale({0.14f, 1.65f, 0.14f}), {0.19f, 0.23f, 0.28f}},
            {&cube, translate({0.0f, 3.15f, -0.52f}) * scale({0.16f, 0.16f, 0.67f}), {0.20f, 0.25f, 0.30f}},
            {&cube, translate(rodCenter) * rotateZ(std::atan2(pendulumPose.direction.x, -pendulumPose.direction.y)) * scale({rodRadius, visibleRodLength * 0.5f, rodRadius}), {0.78f, 0.80f, 0.83f}},
            {&sphere, translate(pendulumPose.bobPosition) * scale({bobRadius, bobRadius, bobRadius}), {0.72f, 0.27f, 0.08f}},
            {&sphere, translate(pendulumPose.pivot) * scale({pivotRadius, pivotRadius, pivotRadius}), {0.82f, 0.82f, 0.84f}}};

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
