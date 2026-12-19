#include "glad/gl.h"
#define GLFW_INCLUDE_NONE
#include "camera.hpp"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include "physics_parameters.hpp"
#include "render.hpp"
#include "simulation.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

namespace physics_simulator {
namespace {
void glfwErrorCallback(int error, const char* description) {
    std::fprintf(stderr, "GLFW Error %d: %s\n", error, description);
}

void scrollCallback(GLFWwindow* window, double, double yOffset) {
    auto* camera = static_cast<Camera*>(glfwGetWindowUserPointer(window));
    if (camera)
        camera->scroll(static_cast<float>(yOffset));
}

// Project the prepared ball centers into ImGui window coordinates for mouse picking.
ImVec2 projectBall(const Vec3& point, const Mat4& viewProjection, const ImVec2& display) {
    const float* m = viewProjection.value;
    const float x = m[0] * point.x + m[4] * point.y + m[8] * point.z + m[12];
    const float y = m[1] * point.x + m[5] * point.y + m[9] * point.z + m[13];
    const float w = m[3] * point.x + m[7] * point.y + m[11] * point.z + m[15];
    if (w <= 0.0f)
        return {-10000.0f, -10000.0f};
    return {display.x * (x / w + 1.0f) * 0.5f, display.y * (1.0f - y / w) * 0.5f};
}

void stepPendulumWithAirResistance(Vec3& offset, Vec3& velocity, float length, float mass, float bobRadius, float dt) {
    if (length <= 0.0f || dt <= 0.0f)
        return;

    Vec3 radial = normalize(offset);
    velocity = velocity - radial * dot(velocity, radial);
    const float speed = std::sqrt(dot(velocity, velocity));
    const float dragScale = 0.5f * physicsParameters.airDensity * physicsParameters.airDragCoefficient *
                            physicsParameters.airResistanceMultiplier * kPi * bobRadius * bobRadius /
                            std::max(0.001f, mass);
    Vec3 acceleration{0.0f, -physicsParameters.gravity, 0.0f};
    acceleration = acceleration - velocity * (dragScale * speed);
    const Vec3 tangentVelocity = velocity - radial * dot(velocity, radial);
    acceleration = acceleration - radial * (dot(acceleration, radial) + dot(tangentVelocity, tangentVelocity) / length);

    velocity = velocity + acceleration * dt;
    offset = offset + velocity * dt;
    radial = normalize(offset);
    offset = radial * length;
    velocity = velocity - radial * dot(velocity, radial);
}
} // namespace

int runApplication() {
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
    if (window == nullptr) {
        glfwTerminate();
        return 1;
    }
    glfwMakeContextCurrent(window);
    if (gladLoadGL(reinterpret_cast<GLADloadfunc>(glfwGetProcAddress)) == 0) {
        glfwDestroyWindow(window);
        glfwTerminate();
        return 1;
    }
    glfwSwapInterval(1);

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
    ImGui::StyleColorsDark();
    ImGui::GetStyle().FrameRounding = 3.0f;
    ImGui::GetStyle().GrabRounding = 3.0f;

    if (!ImGui_ImplGlfw_InitForOpenGL(window, true) || !ImGui_ImplOpenGL3_Init("#version 330")) {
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
    const char* trailVertexSource = R"GLSL(
        #version 330 core
        layout(location = 0) in vec3 aPosition;
        uniform mat4 uProjection;
        uniform mat4 uView;
        void main() { gl_Position = uProjection * uView * vec4(aPosition, 1.0); }
    )GLSL";
    const char* trailFragmentSource = R"GLSL(
        #version 330 core
        uniform vec3 uColor;
        out vec4 fragColor;
        void main() { fragColor = vec4(uColor, 1.0); }
    )GLSL";
    const GLuint trailProgram = makeProgram(trailVertexSource, trailFragmentSource);
    const GLint depthModelLocation = glad_glGetUniformLocation(depthProgram, "uModel");
    const GLint depthLightSpaceLocation = glad_glGetUniformLocation(depthProgram, "uLightSpace");
    const GLint projectionLocation = glad_glGetUniformLocation(litProgram, "uProjection");
    const GLint viewLocation = glad_glGetUniformLocation(litProgram, "uView");
    const GLint modelLocation = glad_glGetUniformLocation(litProgram, "uModel");
    const GLint lightSpaceLocation = glad_glGetUniformLocation(litProgram, "uLightSpace");
    const GLint colorLocation = glad_glGetUniformLocation(litProgram, "uColor");
    const GLint lightDirectionLocation = glad_glGetUniformLocation(litProgram, "uLightDirection");
    const GLint lightColorLocation = glad_glGetUniformLocation(litProgram, "uLightColor");
    const GLint shadowMapLocation = glad_glGetUniformLocation(litProgram, "uShadowMap");
    const GLint enableShadowsLocation = glad_glGetUniformLocation(litProgram, "uEnableShadows");
    const GLint trailProjectionLocation = glad_glGetUniformLocation(trailProgram, "uProjection");
    const GLint trailViewLocation = glad_glGetUniformLocation(trailProgram, "uView");
    const GLint trailColorLocation = glad_glGetUniformLocation(trailProgram, "uColor");

    GLuint coneTrailVao = 0;
    GLuint coneTrailVbo = 0;
    std::size_t coneTrailCapacity = 1024;
    glad_glGenVertexArrays(1, &coneTrailVao);
    glad_glGenBuffers(1, &coneTrailVbo);
    glad_glBindVertexArray(coneTrailVao);
    glad_glBindBuffer(GL_ARRAY_BUFFER, coneTrailVbo);
    glad_glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(coneTrailCapacity * sizeof(Vec3)), nullptr,
                      GL_DYNAMIC_DRAW);
    glad_glEnableVertexAttribArray(0);
    glad_glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vec3), nullptr);
    glad_glBindVertexArray(0);

    Mesh cube = makeCube();
    Mesh sphere = makeSphere(24, 32);
    Mesh hinge = makeLowerHemisphere(16, 32);

    PendulumState pendulum;
    NewtonState newton;
    newton.reset();
    float singleAngle = 5.0f;
    float coneLength = 1.0f;
    float coneSpeed = 3.5f;
    float coneMass = 0.2f;
    bool pendulumAirResistance = false;
    Vec3 pendulumBobOffset{pendulum.length * std::sin(singleAngle * kDegrees),
                           -pendulum.length * std::cos(singleAngle * kDegrees), 0.0f};
    Vec3 pendulumBobVelocity{};
    bool coneAirResistance = false;
    Vec3 coneBobOffset{};
    Vec3 coneBobVelocity{};
    float simulationTime = 0.0f;
    float accumulator = 0.0f;
    double lastFrame = glfwGetTime();
    bool running = false;
    int mode = 0;
    std::vector<double> manualCrossings;
    std::vector<CradleTrial> cradleTrials;
    std::vector<std::pair<float, Vec3>> coneTrail;
    coneTrail.reserve(coneTrailCapacity);
    int coneTrailMode = 0;
    auto uploadConeTrailPoint = [&](std::size_t index) {
        glad_glBindBuffer(GL_ARRAY_BUFFER, coneTrailVbo);
        glad_glBufferSubData(GL_ARRAY_BUFFER, static_cast<GLintptr>(index * sizeof(Vec3)), sizeof(Vec3),
                             &coneTrail[index].second);
    };
    auto appendConeTrailSample = [&](float sampleTime, const Vec3& position) {
        coneTrail.emplace_back(sampleTime, position);
        if (coneTrail.size() > coneTrailCapacity) {
            coneTrailCapacity = std::max(coneTrailCapacity * 2, coneTrail.size());
            std::vector<Vec3> trailPositions;
            trailPositions.reserve(coneTrail.size());
            for (const auto& sample : coneTrail)
                trailPositions.push_back(sample.second);
            glad_glBindBuffer(GL_ARRAY_BUFFER, coneTrailVbo);
            glad_glBufferData(GL_ARRAY_BUFFER, static_cast<GLsizeiptr>(coneTrailCapacity * sizeof(Vec3)), nullptr,
                              GL_DYNAMIC_DRAW);
            glad_glBufferSubData(GL_ARRAY_BUFFER, 0, static_cast<GLsizeiptr>(trailPositions.size() * sizeof(Vec3)),
                                 trailPositions.data());
        } else
            uploadConeTrailPoint(coneTrail.size() - 1);
    };
    auto syncConeTrailEndpoint = [&](float sampleTime, const Vec3& position) {
        if (!coneTrail.empty() && sampleTime <= coneTrail.back().first + 1e-5f) {
            coneTrail.back() = {sampleTime, position};
            uploadConeTrailPoint(coneTrail.size() - 1);
            return;
        }
        appendConeTrailSample(sampleTime, position);
    };
    bool coneReferenceSet = false;
    float coneReferenceAngle = 0.0f;
    double coneLastSample = 0.0;
    std::vector<double> conePeriods;
    bool coneTiming = false;
    double coneLastCrossing = 0.0;
    float coneInitialRadius = 0.0f;
    bool coneMeasurementComplete = false;
    double coneCompletedMeanPeriod = 0.0;
    auto resetConeBody = [&]() {
        const float cosine = std::clamp(physicsParameters.gravity / (coneSpeed * coneSpeed * coneLength), 0.0f, 1.0f);
        const float radius = coneLength * std::sqrt(1.0f - cosine * cosine);
        coneBobOffset = {radius, -coneLength * cosine, 0.0f};
        coneBobVelocity = {0.0f, 0.0f, coneSpeed * radius};
    };
    resetConeBody();
    auto resetConeMeasurement = [&]() {
        running = false;
        simulationTime = 0.0f;
        coneTrail.clear();
        coneReferenceSet = false;
        coneReferenceAngle = 0.0f;
        coneLastSample = 0.0;
        resetConeBody();
        conePeriods.clear();
        coneTiming = false;
        coneLastCrossing = 0.0;
        coneInitialRadius = std::sqrt(coneBobOffset.x * coneBobOffset.x + coneBobOffset.z * coneBobOffset.z);
        coneMeasurementComplete = false;
        coneCompletedMeanPeriod = 0.0;
    };
    bool draggingCradle = false;
    bool cradleStarted = false;
    bool cradleTrialRecorded = false;
    int selectedBalls = 1;
    std::array<float, 3> measuredCradleHeights{};
    std::array<bool, 3> cradleHeightSet{};
    int guideOutputSlot = -1;
    float guideHeight = 0.0f;
    float cradleInputHeight = 0.0f;
    float cradleDragStartY = 0.0f;
    float cradleDragStartAngle = 0.0f;
    auto resetCradleSimulation = [&]() {
        running = false;
        cradleStarted = false;
        draggingCradle = false;
        cradleTrialRecorded = false;
        simulationTime = 0.0f;
        accumulator = 0.0f;
        newton.raisedCount = selectedBalls;
        newton.reset();
        cradleInputHeight = 0.0f;
        measuredCradleHeights.fill(0.0f);
        cradleHeightSet.fill(false);
        guideOutputSlot = -1;
        guideHeight = 0.0f;
    };
    resetCradleSimulation();
    Camera camera;
    camera.target = {0.0f, 1.5f, 0.0f};
    glfwSetWindowUserPointer(window, &camera);
    glfwSetScrollCallback(window, scrollCallback);

    GLuint shadowFramebuffer = 0;
    GLuint shadowTexture = 0;
    constexpr int shadowSize = 2048;
    glad_glGenFramebuffers(1, &shadowFramebuffer);
    glad_glGenTextures(1, &shadowTexture);
    glad_glBindTexture(GL_TEXTURE_2D, shadowTexture);
    glad_glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, shadowSize, shadowSize, 0, GL_DEPTH_COMPONENT, GL_FLOAT,
                      nullptr);
    glad_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glad_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glad_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_BORDER);
    glad_glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_BORDER);
    const float borderColor[] = {1.0f, 1.0f, 1.0f, 1.0f};
    glad_glTexParameterfv(GL_TEXTURE_2D, GL_TEXTURE_BORDER_COLOR, borderColor);
    glad_glBindFramebuffer(GL_FRAMEBUFFER, shadowFramebuffer);
    glad_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_TEXTURE_2D, shadowTexture, 0);
    glad_glDrawBuffer(GL_NONE);
    glad_glReadBuffer(GL_NONE);
    if (glad_glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        std::fprintf(stderr, "Shadow framebuffer is incomplete.\n");
    glad_glBindFramebuffer(GL_FRAMEBUFFER, 0);

    const Vec3 lightDirection = normalize({-0.55f, -1.0f, -0.4f});
    const Vec3 lightPosition = lightDirection * -10.0f;
    const Mat4 lightSpace = orthographic(-8.0f, 8.0f, -5.0f, 7.0f, 1.0f, 25.0f) *
                            lookAt(lightPosition, {0.0f, 1.2f, 0.0f}, {0.0f, 1.0f, 0.0f});
    bool enableShadows = true;
    float panelScale = 1.20f;
    ImVec4 clearColor(0.24f, 0.52f, 0.82f, 1.0f);

    glad_glEnable(GL_DEPTH_TEST);
    glad_glEnable(GL_CULL_FACE);
    glad_glCullFace(GL_BACK);

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();
        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();
        if (mode == 1 && !cradleStarted && !camera.freeLook && !io.WantCaptureMouse &&
            ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            const Mat4 projection =
                perspective(45.0f * kDegrees, io.DisplaySize.x / std::max(1.0f, io.DisplaySize.y), 0.05f, 40.0f);
            const Mat4 viewProjection = projection * camera.view();
            float nearestDistanceSquared = 24.0f * 24.0f;
            int hit = -1;
            for (int index = 0; index < 3; ++index) {
                const Vec3 pivot{(index - 2) * physicsParameters.newtonBallDiameter, 2.545f, 0.0f};
                const Vec3 ball = pivot + Vec3{std::sin(newton.angle[index]), -std::cos(newton.angle[index]), 0.0f};
                const ImVec2 position = projectBall(ball, viewProjection, io.DisplaySize);
                const float dx = io.MousePos.x - position.x;
                const float dy = io.MousePos.y - position.y;
                const float distanceSquared = dx * dx + dy * dy;
                if (distanceSquared < nearestDistanceSquared) {
                    nearestDistanceSquared = distanceSquared;
                    hit = index;
                }
            }
            if (hit >= 0) {
                if (selectedBalls != hit + 1) {
                    selectedBalls = hit + 1;
                    cradleTrials.clear();
                    resetCradleSimulation();
                }
                draggingCradle = true;
                cradleDragStartY = io.MousePos.y;
                cradleDragStartAngle = newton.releaseAngle;
            }
        }
        if (draggingCradle) {
            if (ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
                const float angle = std::clamp(cradleDragStartAngle + (cradleDragStartY - io.MousePos.y) * 0.35f, 5.0f,
                                               physicsParameters.cradleMaximumAngle);
                if (angle != newton.releaseAngle) {
                    newton.releaseAngle = angle;
                    cradleTrials.clear();
                    resetCradleSimulation();
                    draggingCradle = true;
                }
            } else
                draggingCradle = false;
        }
        const float cameraDeltaTime = std::min(0.05f, static_cast<float>(glfwGetTime() - lastFrame));
        camera.update(window, io, cameraDeltaTime, !draggingCradle);

        ImGui::SetNextWindowSize({510.0f, 660.0f}, ImGuiCond_FirstUseEver);
        ImGui::Begin("Pendulum Laboratory");
        ImGui::SetWindowFontScale(panelScale);
        ImGui::SliderFloat("Panel scale", &panelScale, 1.0f, 1.7f, "%.1fx");
        const char* modes[] = {"Simple pendulum", "Newton's cradle", "Conical pendulum"};
        if (ImGui::Combo("Experiment", &mode, modes, 3)) {
            simulationTime = 0.0f;
            accumulator = 0.0f;
            running = false;
            resetCradleSimulation();
            manualCrossings.clear();
            cradleTrials.clear();
            conePeriods.clear();
            coneTrail.clear();
            coneReferenceSet = false;
            coneTiming = false;
            resetConeMeasurement();
            pendulum.angle = singleAngle * kDegrees;
            pendulumBobOffset = {pendulum.length * std::sin(pendulum.angle),
                                 -pendulum.length * std::cos(pendulum.angle), 0.0f};
            pendulumBobVelocity = {};
        }
        ImGui::Separator();
        bool resetExperiment = false;
        ImGui::SliderFloat("Air drag coefficient (Cd)", &physicsParameters.airDragCoefficient, 0.0f, 2.0f, "%.3f");
        ImGui::SliderFloat("Air resistance multiplier", &physicsParameters.airResistanceMultiplier, 0.0f, 5.0f,
                           "%.2fx");
        if (mode == 0) {
            resetExperiment |= ImGui::SliderFloat("Length (m)", &pendulum.length, 0.5f, 2.0f, "%.2f");
            resetExperiment |=
                ImGui::SliderFloat("Release angle (deg)", &singleAngle, physicsParameters.pendulumMinimumAngle,
                                   physicsParameters.pendulumMaximumAngle, "%.1f");
            resetExperiment |= ImGui::Checkbox("Air resistance", &pendulumAirResistance);
            resetExperiment |= ImGui::SliderFloat("Bob mass (kg)", &pendulum.mass, 0.05f, 0.5f, "%.2f");
            const double theoreticalPeriod = 2.0 * kPi * std::sqrt(pendulum.length / physicsParameters.gravity);
            if (ImGui::Button(running ? "Stop" : "Release")) {
                running = !running;
                if (running) {
                    simulationTime = 0.0f;
                    pendulum.angle = singleAngle * kDegrees;
                    pendulumBobOffset = {pendulum.length * std::sin(pendulum.angle),
                                         -pendulum.length * std::cos(pendulum.angle), 0.0f};
                    pendulumBobVelocity = {};
                    manualCrossings.clear();
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("Manual record") && running)
                manualCrossings.push_back(simulationTime);
            ImGui::SameLine();
            if (ImGui::Button("Reset##simple_pendulum")) {
                running = false;
                simulationTime = 0.0f;
                pendulum.angle = singleAngle * kDegrees;
                pendulumBobOffset = {pendulum.length * std::sin(pendulum.angle),
                                     -pendulum.length * std::cos(pendulum.angle), 0.0f};
                pendulumBobVelocity = {};
                manualCrossings.clear();
            }
            const auto& crossings = manualCrossings;
            ImGui::Text("Lowest-point records: %d", static_cast<int>(crossings.size()));
            const size_t completeCycles = crossings.empty() ? 0 : (crossings.size() - 1) / 2;
            if (completeCycles < 10)
                ImGui::TextDisabled("Record %d more lowest-point passes to reach 10 complete cycles.",
                                    static_cast<int>(21 - crossings.size()));

            else {
                ImGui::SeparatorText("Results");
                ImGui::Text("Theoretical period     %.3f s", theoreticalPeriod);
                ImGui::Text("Standard gravity       %.3f m/s^2", static_cast<double>(physicsParameters.gravity));
                // Two lowest-point passes make one full cycle; same-direction passes delimit full periods.
                const double measuredPeriod = (crossings[completeCycles * 2] - crossings[0]) / completeCycles;
                if (measuredPeriod > 0.0) {
                    const double measuredGravity =
                        4.0 * kPi * kPi * pendulum.length / (measuredPeriod * measuredPeriod);
                    ImGui::Text("Measured period        %.3f s (%d cycles)", measuredPeriod,
                                static_cast<int>(completeCycles));
                    ImGui::Text("Measured gravity       %.3f m/s^2", measuredGravity);
                    ImGui::TextColored({0.45f, 0.88f, 0.97f, 1.0f}, "Absolute error         %.3f m/s^2",
                                       std::abs(measuredGravity - physicsParameters.gravity));
                    ImGui::Text("Relative error         %.2f%%",
                                100.0 * std::abs(measuredGravity - physicsParameters.gravity) /
                                    physicsParameters.gravity);
                }
            }
        } else if (mode == 1) {
            const float maxCradleAngle = physicsParameters.cradleMaximumAngle;
            bool parametersChanged = false;
            ImGui::BeginDisabled(cradleStarted);
            ImGui::Text("Select the left balls:");
            for (int count = 1; count <= 3; ++count) {
                if (count > 1)
                    ImGui::SameLine();
                char label[20];
                std::snprintf(label, sizeof(label), "%d ball%s", count, count == 1 ? "" : "s");
                if (ImGui::RadioButton(label, selectedBalls == count)) {
                    selectedBalls = count;
                    parametersChanged = true;
                }
            }
            parametersChanged |=
                ImGui::DragFloat("Release angle (deg)", &newton.releaseAngle, 0.25f, 5.0f, maxCradleAngle, "%.1f");
            newton.releaseAngle = std::clamp(newton.releaseAngle, 5.0f, maxCradleAngle);
            for (int index = 0; index < 5; ++index) {
                char label[32];
                std::snprintf(label, sizeof(label), "Ball %d mass (kg)", index + 1);
                parametersChanged |= ImGui::SliderFloat(label, &newton.mass[index], 0.05f, 0.5f, "%.2f");
            }
            ImGui::EndDisabled();
            if (parametersChanged) {
                cradleTrials.clear();
                resetCradleSimulation();
            }
            ImGui::TextDisabled("Drag a left ball upward to set its release angle.");
            if (ImGui::Button(!cradleStarted ? "Release" : (running ? "Pause" : "Resume"))) {
                if (!cradleStarted) {
                    // Only the selected balls may be raised before release.
                    bool othersStill = true;
                    for (int index = selectedBalls; index < 5; ++index)
                        othersStill &=
                            std::abs(newton.angle[index]) < 0.001f && std::abs(newton.velocity[index]) < 0.001f;
                    if (othersStill && newton.releaseAngle > 0.0f) {
                        newton.raisedCount = selectedBalls;
                        newton.reset();
                        cradleInputHeight = 1.0f - std::cos(newton.releaseAngle * kDegrees);
                        measuredCradleHeights.fill(0.0f);
                        cradleHeightSet.fill(false);
                        guideOutputSlot = -1;
                        guideHeight = 0.0f;
                        cradleTrialRecorded = false;
                        accumulator = 0.0f;
                        simulationTime = 0.0f;
                        cradleStarted = true;
                        running = true;
                    }
                } else
                    running = !running;
            }
            ImGui::SameLine();
            if (ImGui::Button("Reset simulation##cradle"))
                resetCradleSimulation();
            ImGui::SameLine();
            if (ImGui::Button("Reset parameters##cradle")) {
                selectedBalls = 1;
                newton = NewtonState{};
                cradleTrials.clear();
                resetCradleSimulation();
            }
            const int firstOutput = 5 - selectedBalls;
            const float inputHeight =
                cradleStarted ? cradleInputHeight : 1.0f - std::cos(newton.releaseAngle * kDegrees);
            ImGui::Text("Pull height: %.3f m | impact speed: %.3f m/s", inputHeight,
                        std::sqrt(2.0f * physicsParameters.gravity * inputHeight));
            ImGui::SeparatorText("Step 1: Measure outgoing balls");
            ImGui::TextWrapped("Pause near the highest swing. For each outgoing ball, align the ruler guide with its "
                               "center and save that ball's reading beside the ruler.");
            int savedBallCount = 0;
            bool allHeightsEntered = true;
            for (int index = 0; index < selectedBalls; ++index) {
                ImGui::Text("Ball %d: %s", firstOutput + index + 1,
                            cradleHeightSet[index] ? "height saved" : "awaiting ruler reading");
                if (cradleHeightSet[index]) {
                    ImGui::SameLine();
                    ImGui::Text("%.3f m", measuredCradleHeights[index]);
                }
                savedBallCount += cradleHeightSet[index] ? 1 : 0;
                allHeightsEntered &= cradleHeightSet[index] && measuredCradleHeights[index] > 0.0f;
            }
            ImGui::Text("Ball readings saved: %d / %d", savedBallCount, selectedBalls);
            ImGui::SeparatorText("Step 2: Complete this trial");

            const bool recordDisabled = !cradleStarted || cradleTrialRecorded || !allHeightsEntered;
            if (recordDisabled)
                ImGui::BeginDisabled();
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.13f, 0.38f, 0.56f, 1.0f));
            if (ImGui::Button("Complete trial##cradle") && !recordDisabled) {
                CradleTrial trial;
                trial.count = selectedBalls;
                trial.inputHeight = cradleInputHeight;
                for (int index = 0; index < selectedBalls; ++index) {
                    trial.inputMasses[index] = newton.mass[index];
                    const int outputIndex = firstOutput + index;
                    trial.outputHeights[index] = measuredCradleHeights[index];
                    trial.outputMasses[index] = newton.mass[outputIndex];
                }
                cradleTrials.push_back(trial);
                cradleTrialRecorded = true;
            }
            ImGui::PopStyleColor();
            if (recordDisabled)
                ImGui::EndDisabled();
            ImGui::Text("Completed trials: %d / 3 minimum", static_cast<int>(cradleTrials.size()));

            if (cradleTrials.size() >= 3) {
                ImGui::SeparatorText("Results after 3+ trials");
                float totalMomentumDeviation = 0.0f;
                float totalEnergyLoss = 0.0f;
                for (const CradleTrial& trial : cradleTrials) {
                    const CradleResults result = calculateCradleResults(trial);
                    totalMomentumDeviation += result.momentumDeviationPercent;
                    totalEnergyLoss += result.energyLossPercent;
                }
                const CradleTrial& latestTrial = cradleTrials.back();
                const CradleResults latest = calculateCradleResults(latestTrial);
                ImGui::Text("Latest trial input speed: %.3f m/s", latest.inputSpeed);
                for (int index = 0; index < latestTrial.count; ++index)
                    ImGui::Text("Ball %d: h = %.3f m, output speed = %.3f m/s", 5 - latestTrial.count + index + 1,
                                latestTrial.outputHeights[index], latest.outputSpeeds[index]);
                ImGui::Text("Latest trial momentum: %.4f -> %.4f kg m/s", latest.momentumBefore, latest.momentumAfter);
                if (ImGui::BeginTable("cradleResults", 3, ImGuiTableFlags_BordersInnerH | ImGuiTableFlags_RowBg)) {
                    ImGui::TableSetupColumn("Metric", ImGuiTableColumnFlags_WidthStretch, 1.5f);
                    ImGui::TableSetupColumn("Latest", ImGuiTableColumnFlags_WidthStretch);
                    ImGui::TableSetupColumn("Average", ImGuiTableColumnFlags_WidthStretch);
                    ImGui::TableHeadersRow();
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::TextWrapped("Momentum deviation");
                    ImGui::TableNextColumn();
                    ImGui::Text("%.2f%%", latest.momentumDeviationPercent);
                    ImGui::TableNextColumn();
                    ImGui::Text("%.2f%%", totalMomentumDeviation / cradleTrials.size());
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::Text("Energy loss");
                    ImGui::TableNextColumn();
                    ImGui::Text("%.2f%%", latest.energyLossPercent);
                    ImGui::TableNextColumn();
                    ImGui::Text("%.2f%%", totalEnergyLoss / cradleTrials.size());
                    ImGui::EndTable();
                }
            }
        } else {
            resetExperiment |= ImGui::SliderFloat("Length (m)", &coneLength, 0.65f, 2.0f, "%.2f");
            const float maxSafeConeSpeed = physicsParameters.conicalMaximumAngularSpeed;
            const float minimumConeSpeed = std::sqrt(physicsParameters.gravity / coneLength) + 0.02f;
            coneSpeed = std::clamp(coneSpeed, minimumConeSpeed, maxSafeConeSpeed);
            resetExperiment |=
                ImGui::SliderFloat("Angular speed (rad/s)", &coneSpeed, minimumConeSpeed, maxSafeConeSpeed, "%.2f");
            resetExperiment |= ImGui::SliderFloat("Bob mass (kg)", &coneMass, 0.05f, 0.5f, "%.2f");
            resetExperiment |= ImGui::Checkbox("Air resistance", &coneAirResistance);
            const char* trailModes[] = {"Recent trail", "Full history"};
            ImGui::Combo("Trail display", &coneTrailMode, trailModes, 2);
            if (coneSpeed > maxSafeConeSpeed) {
                coneSpeed = maxSafeConeSpeed;
                running = false;
                ImGui::TextWrapped("Safety limit exceeded. The conical pendulum was stopped.");
            }
            if (ImGui::Button(running ? "Pause" : simulationTime > 0.0f ? "Resume" : "Start")) {
                running = !running;
                if (running) {
                    if (simulationTime <= 0.0f) {
                        resetConeBody();
                        coneInitialRadius =
                            std::sqrt(coneBobOffset.x * coneBobOffset.x + coneBobOffset.z * coneBobOffset.z);
                        conePeriods.clear();
                        coneMeasurementComplete = false;
                        coneCompletedMeanPeriod = 0.0;
                    }
                    coneLastSample = glfwGetTime();
                    if (coneTrail.empty())
                        appendConeTrailSample(simulationTime, {coneBobOffset.x, 0.27f, coneBobOffset.z});
                } else
                    syncConeTrailEndpoint(simulationTime, {coneBobOffset.x, 0.27f, coneBobOffset.z});
            }
            ImGui::SameLine();
            if (ImGui::Button("Reset experiment"))
                resetConeMeasurement();
            const bool canMarkReference = !running && simulationTime > 0.0f;
            ImGui::BeginDisabled(!canMarkReference);
            if (ImGui::Button(coneReferenceSet ? "Move reference line to bob" : "Mark reference line")) {
                syncConeTrailEndpoint(simulationTime, {coneBobOffset.x, 0.27f, coneBobOffset.z});
                coneReferenceAngle = std::atan2(coneBobOffset.z, coneBobOffset.x);
                coneReferenceSet = true;
                conePeriods.clear();
                coneTiming = false;
                coneLastCrossing = 0.0;
                coneMeasurementComplete = false;
            }
            ImGui::EndDisabled();

            const float displayedRadius =
                std::sqrt(coneBobOffset.x * coneBobOffset.x + coneBobOffset.z * coneBobOffset.z);
            ImGui::Text("Initial orbit radius: %.3f m", coneInitialRadius);
            if (coneAirResistance)
                ImGui::Text("Current orbit radius: %.3f m", displayedRadius);
            ImGui::TextDisabled("Air resistance changes angular speed and orbit radius during motion.");
            ImGui::Separator();
            ImGui::TextDisabled("Use the line as an angular reference. Record crossings in the same direction.");
            const bool canTime = running && coneReferenceSet && displayedRadius > 0.001f && !coneMeasurementComplete;
            ImGui::BeginDisabled(!canTime);
            if (ImGui::Button(coneTiming ? "Record one cycle" : "Start timing")) {
                if (coneTiming)
                    conePeriods.push_back(static_cast<double>(simulationTime) - coneLastCrossing);
                coneLastCrossing = simulationTime;
                coneTiming = true;
            }
            ImGui::EndDisabled();
            ImGui::SameLine();
            if (ImGui::Button("Clear timing")) {
                conePeriods.clear();
                coneTiming = false;
                coneLastCrossing = 0.0;
                coneMeasurementComplete = false;
                coneCompletedMeanPeriod = 0.0;
            }
            ImGui::Text("Completed cycles: %d | running time: %.2f s", static_cast<int>(conePeriods.size()),
                        simulationTime);
            if (coneTiming)
                ImGui::Text("Time since last crossing: %.2f s", simulationTime - coneLastCrossing);
            const bool canComplete = !conePeriods.empty() && !coneMeasurementComplete;
            ImGui::BeginDisabled(!canComplete);
            if (ImGui::Button("Complete")) {
                coneCompletedMeanPeriod =
                    std::accumulate(conePeriods.begin(), conePeriods.end(), 0.0) / conePeriods.size();
                coneMeasurementComplete = true;
                coneTiming = false;
            }
            ImGui::EndDisabled();
            if (coneMeasurementComplete) {
                ImGui::SeparatorText("Results");
                ImGui::Text("Initial orbit radius     %.3f m", coneInitialRadius);
                ImGui::Text("Average period           %.3f s (%d cycles)", coneCompletedMeanPeriod,
                            static_cast<int>(conePeriods.size()));
                if (coneCompletedMeanPeriod > 0.0) {
                    const double theoryOmega = coneSpeed;
                    const double measuredOmega = 2.0 * kPi / coneCompletedMeanPeriod;
                    ImGui::Text("Measured angular speed   %.3f rad/s", measuredOmega);
                    ImGui::Text("Initial theoretical speed %.3f rad/s", theoryOmega);
                    ImGui::TextColored({0.45f, 0.88f, 0.97f, 1.0f}, "Absolute error           %.3f rad/s",
                                       std::abs(measuredOmega - theoryOmega));
                    ImGui::TextColored({0.45f, 0.88f, 0.97f, 1.0f}, "Relative error           %.2f%%",
                                       100.0 * std::abs(measuredOmega - theoryOmega) / theoryOmega);
                }
            } else if (conePeriods.empty())
                ImGui::Text("Record one or more complete cycles, pause, then complete the measurement.");
        }
        if (resetExperiment) {
            running = false;
            simulationTime = 0.0f;
            accumulator = 0.0f;
            manualCrossings.clear();
            if (mode == 0) {
                pendulum.angle = singleAngle * kDegrees;
                pendulumBobOffset = {pendulum.length * std::sin(pendulum.angle),
                                     -pendulum.length * std::cos(pendulum.angle), 0.0f};
                pendulumBobVelocity = {};
            }
            if (mode == 2)
                resetConeMeasurement();
            if (mode == 1) {
                cradleTrials.clear();
                resetCradleSimulation();
            }
        }
        ImGui::End();

        const double now = glfwGetTime();
        const float frameTime = std::min(0.05f, static_cast<float>(now - lastFrame));
        lastFrame = now;
        if (running) {
            simulationTime += frameTime;
            if (mode == 1) {
                accumulator += frameTime;
                while (accumulator >= 1.0f / 480.0f) {
                    newton.step(1.0f / 480.0f);
                    accumulator -= 1.0f / 480.0f;
                }
            } else if (mode == 0 && pendulumAirResistance) {
                const float bobRadius = 0.09f + (pendulum.mass - 0.05f) * (0.10f / 0.45f);
                float remaining = frameTime;
                while (remaining > 0.0f) {
                    const float step = std::min(remaining, 1.0f / 480.0f);
                    stepPendulumWithAirResistance(pendulumBobOffset, pendulumBobVelocity, pendulum.length,
                                                  pendulum.mass, bobRadius, step);
                    remaining -= step;
                }
                pendulum.angle = std::atan2(pendulumBobOffset.x, -pendulumBobOffset.y);
            } else if (mode == 2) {
                if (coneAirResistance) {
                    float remaining = frameTime;
                    while (remaining > 0.0f) {
                        const float step = std::min(remaining, 1.0f / 480.0f);
                        stepPendulumWithAirResistance(coneBobOffset, coneBobVelocity, coneLength, coneMass, 0.14f,
                                                      step);
                        remaining -= step;
                    }
                } else {
                    const float cosine =
                        std::clamp(physicsParameters.gravity / (coneSpeed * coneSpeed * coneLength), 0.0f, 1.0f);
                    const float radius = coneLength * std::sqrt(1.0f - cosine * cosine);
                    const float phase = coneSpeed * simulationTime;
                    coneBobOffset = {radius * std::cos(phase), -coneLength * cosine, radius * std::sin(phase)};
                    coneBobVelocity = {-radius * coneSpeed * std::sin(phase), 0.0f,
                                       radius * coneSpeed * std::cos(phase)};
                }
            }
        }
        if (mode == 2 && running) {
            if (now - coneLastSample >= 0.02) {
                appendConeTrailSample(simulationTime, {coneBobOffset.x, 0.27f, coneBobOffset.z});
                coneLastSample = now;
            }
        }
        std::vector<DrawItem> items = {
            {&cube, translate({0.0f, -0.12f, 0.0f}) * scale({6.0f, 0.12f, 4.5f}), {0.34f, 0.37f, 0.40f}}};
        const Vec3 steel{0.70f, 0.75f, 0.79f};
        const Vec3 stringColor{0.82f, 0.80f, 0.71f};
        if (mode == 0) {
            const float frameTop = pendulum.length + 1.8f;
            constexpr float frameBeamHalfThickness = 0.055f;
            constexpr float hingeRadius = 0.045f;
            const float bobRadius = 0.09f + (pendulum.mass - 0.05f) * (0.10f / 0.45f);
            const Vec3 pivot{0.0f, frameTop - frameBeamHalfThickness, 0.0f};
            camera.target.y = frameTop * 0.52f;
            if (running && !pendulumAirResistance) {
                const float omega = std::sqrt(physicsParameters.gravity / pendulum.length);
                pendulum.angle = singleAngle * kDegrees * std::cos(omega * static_cast<float>(simulationTime));
            }
            const PendulumPose pose = makePendulumPose(pendulum, pivot);
            const Vec3 direction = normalize(pose.bobPosition - pose.pivot);
            const float supportWidth = 2.0f * (pendulum.length * std::sin(15.0f * kDegrees) + bobRadius + 0.16f);
            addStand(items, cube, 0.0f, std::max(1.5f, supportWidth), frameTop);

            addBar(items, cube, pose.pivot, pose.bobPosition - direction * bobRadius, 0.012f, stringColor);
            items.push_back({&hinge, translate(pose.pivot) * scale({hingeRadius, hingeRadius, hingeRadius}), steel});
            items.push_back({&sphere, translate(pose.bobPosition) * scale({bobRadius, bobRadius, bobRadius}), steel});
        } else if (mode == 1) {
            constexpr float frameTop = 2.6f;
            constexpr float frameBeamHalfThickness = 0.055f;
            constexpr float hingeRadius = 0.045f;
            constexpr float ballRadius = 0.105f;
            const float ballSpacing = physicsParameters.newtonBallDiameter;
            constexpr float cradleSupportWidth = 3.35f;
            addStand(items, cube, 0.0f, cradleSupportWidth, frameTop);
            for (int index = 0; index < 5; ++index) {
                const Vec3 pivot{(index - 2) * ballSpacing, frameTop - frameBeamHalfThickness, 0.0f};
                newton.angle[index] = std::clamp(newton.angle[index], -physicsParameters.cradleMaximumAngle * kDegrees,
                                                 physicsParameters.cradleMaximumAngle * kDegrees);
                const Vec3 direction{std::sin(newton.angle[index]), -std::cos(newton.angle[index]), 0.0f};
                const Vec3 bob = pivot + direction;
                addBar(items, cube, pivot, bob - direction * ballRadius, 0.010f, stringColor);
                items.push_back({&hinge, translate(pivot) * scale({hingeRadius, hingeRadius, hingeRadius}), steel});
                const Vec3 ballColor = index < selectedBalls ? Vec3{0.95f, 0.48f, 0.16f} : steel;
                items.push_back({&sphere, translate(bob) * scale({ballRadius, ballRadius, ballRadius}), ballColor});
            }
            // The zero mark is the center of a hanging ball; each tick is 0.1 m.
            const float rulerBottom = frameTop - frameBeamHalfThickness - 1.0f;
            const Vec3 rulerColor{0.94f, 0.81f, 0.27f};
            constexpr float rulerX = 1.86f; // Outside the right support and ball sweep.
            addBar(items, cube, {rulerX, rulerBottom, 0.0f}, {rulerX, rulerBottom + 1.0f, 0.0f}, 0.006f, rulerColor);
            for (int tick = 0; tick <= 10; ++tick) {
                const float y = rulerBottom + tick * 0.1f;
                const float tickLength = tick % 5 == 0 ? 0.14f : 0.065f;
                addBar(items, cube, {rulerX, y, 0.0f}, {rulerX + tickLength, y, 0.0f}, 0.005f, rulerColor);
            }
            const Mat4 rulerViewProjection =
                perspective(45.0f * kDegrees, io.DisplaySize.x / std::max(1.0f, io.DisplaySize.y), 0.05f, 40.0f) *
                camera.view();
            const ImVec2 rulerTopScreen =
                projectBall({rulerX, rulerBottom + 1.0f, 0.0f}, rulerViewProjection, io.DisplaySize);
            const ImVec2 rulerBottomScreen =
                projectBall({rulerX, rulerBottom, 0.0f}, rulerViewProjection, io.DisplaySize);
            // A single ruler slider remains available throughout the experiment.
            // Selecting a ball loads its last saved reading without changing the guide.
            const float sliderHeight = std::clamp(rulerBottomScreen.y - rulerTopScreen.y, 100.0f, 300.0f);
            constexpr float guidePanelWidth = 145.0f;
            constexpr float tickLabelWidth = 42.0f;
            constexpr float rulerUiGap = 6.0f;
            const float rulerRight = std::max(rulerTopScreen.x, rulerBottomScreen.x);
            const float rulerUiWidth = 8.0f + tickLabelWidth + rulerUiGap + guidePanelWidth * panelScale;
            const float rulerUiLeft =
                std::clamp(rulerRight + 8.0f, 0.0f, std::max(0.0f, io.DisplaySize.x - rulerUiWidth));
            const float tickLabelX = rulerUiLeft + 8.0f;
            const ImVec2 guideWindowPosition{
                tickLabelX + tickLabelWidth + rulerUiGap,
                std::clamp(rulerTopScreen.y - 8.0f, 0.0f, std::max(0.0f, io.DisplaySize.y - sliderHeight - 130.0f))};
            for (int tick : {0, 5, 10}) {
                const Vec3 mark{rulerX, rulerBottom + tick * 0.1f, 0.0f};
                const ImVec2 tickPosition = projectBall(mark, rulerViewProjection, io.DisplaySize);
                char label[16];
                std::snprintf(label, sizeof(label), "%.1f m", tick * 0.1f);
                ImGui::GetBackgroundDrawList()->AddText({tickLabelX, tickPosition.y - 7.0f},
                                                        IM_COL32(255, 222, 115, 255), label);
            }
            ImGui::SetNextWindowPos(guideWindowPosition);
            ImGui::SetNextWindowBgAlpha(0.82f);
            const ImGuiWindowFlags guideFlags = ImGuiWindowFlags_NoTitleBar | ImGuiWindowFlags_NoResize |
                                                ImGuiWindowFlags_AlwaysAutoResize | ImGuiWindowFlags_NoMove |
                                                ImGuiWindowFlags_NoSavedSettings;
            ImGui::Begin("Cradle ruler guide", nullptr, guideFlags);
            ImGui::VSliderFloat("##rulerHeight", {28.0f, sliderHeight}, &guideHeight, 0.0f, 1.0f, "",
                                ImGuiSliderFlags_AlwaysClamp);
            ImGui::Text("%.3f m", guideHeight);
            if (ImGui::RadioButton("No ball", guideOutputSlot == -1))
                guideOutputSlot = -1;
            for (int slot = 0; slot < selectedBalls; ++slot) {
                char label[20];
                std::snprintf(label, sizeof(label), "Ball %d", 5 - selectedBalls + slot + 1);
                if (ImGui::RadioButton(label, guideOutputSlot == slot)) {
                    guideOutputSlot = slot;
                    if (cradleHeightSet[slot])
                        guideHeight = measuredCradleHeights[slot];
                }
            }
            const bool saveDisabled =
                !cradleStarted || cradleTrialRecorded || guideOutputSlot < 0 || guideHeight <= 0.0f;
            if (saveDisabled)
                ImGui::BeginDisabled();
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.12f, 0.42f, 0.30f, 1.0f));
            if (ImGui::Button("Save ball reading") && !saveDisabled) {
                measuredCradleHeights[guideOutputSlot] = guideHeight;
                cradleHeightSet[guideOutputSlot] = true;
            }
            ImGui::PopStyleColor();
            if (saveDisabled)
                ImGui::EndDisabled();
            ImGui::End();
            const float guideY = rulerBottom + guideHeight;
            const ImVec2 guideStart = projectBall({-0.85f, guideY, 0.0f}, rulerViewProjection, io.DisplaySize);
            const ImVec2 guideEnd = projectBall({rulerX, guideY, 0.0f}, rulerViewProjection, io.DisplaySize);
            ImDrawList* guideDrawList = ImGui::GetBackgroundDrawList();
            guideDrawList->AddLine(guideStart, guideEnd, IM_COL32(115, 234, 255, 210), 2.0f);
            guideDrawList->AddCircleFilled(guideEnd, 4.0f, IM_COL32(115, 234, 255, 255));
            if (guideOutputSlot >= 0 && guideOutputSlot < selectedBalls) {
                const int ballIndex = 5 - selectedBalls + guideOutputSlot;
                const Vec3 pivot{(ballIndex - 2) * physicsParameters.newtonBallDiameter,
                                 frameTop - frameBeamHalfThickness, 0.0f};
                const Vec3 ballCenter =
                    pivot + Vec3{std::sin(newton.angle[ballIndex]), -std::cos(newton.angle[ballIndex]), 0.0f};
                const ImVec2 centerScreen = projectBall(ballCenter, rulerViewProjection, io.DisplaySize);
                guideDrawList->AddCircleFilled(centerScreen, 5.0f, IM_COL32(115, 234, 255, 255));
            }
        } else {
            const float cosine =
                std::clamp(physicsParameters.gravity / (coneSpeed * coneSpeed * coneLength), 0.0f, 1.0f);
            const float trayRadius = coneLength * std::sqrt(1.0f - cosine * cosine);
            constexpr float frameTop = 2.8f;
            constexpr float frameBeamHalfThickness = 0.055f;
            constexpr float hingeRadius = 0.045f;
            constexpr float bobRadius = 0.14f;
            const Vec3 pivot{0.0f, frameTop - frameBeamHalfThickness, 0.0f};
            const Vec3 bob = pivot + coneBobOffset;
            const Vec3 direction = normalize(bob - pivot);
            const float safeFrameWidth = 2.0f * (trayRadius + bobRadius + 0.25f);
            addStand(items, cube, 0.0f, std::max(1.8f, safeFrameWidth), frameTop);
            items.push_back(
                {&cube,
                 translate({0.0f, 0.22f, 0.0f}) * scale({std::max(1.25f, 2.0f * (trayRadius + 0.18f)), 0.035f,
                                                         std::max(1.25f, 2.0f * (trayRadius + 0.18f))}),
                 {0.69f, 0.55f, 0.32f}});
            for (int ring = 1; ring <= static_cast<int>((trayRadius + 0.15f) / 0.22f); ++ring) {
                const float r = ring * 0.22f;
                for (int segment = 0; segment < 48; ++segment) {
                    const float a0 = 2.0f * kPi * segment / 48.0f;
                    const float a1 = 2.0f * kPi * (segment + 1) / 48.0f;
                    addBar(items, cube, {r * std::cos(a0), 0.26f, r * std::sin(a0)},
                           {r * std::cos(a1), 0.26f, r * std::sin(a1)}, 0.003f, {0.30f, 0.25f, 0.16f});
                }
            }
            addBar(items, cube, pivot, bob - direction * bobRadius, 0.012f, stringColor);
            items.push_back({&hinge, translate(pivot) * scale({hingeRadius, hingeRadius, hingeRadius}), steel});
            items.push_back({&sphere, translate(bob) * scale({bobRadius, bobRadius, bobRadius}), steel});
        }

        if (enableShadows) {
            glad_glViewport(0, 0, shadowSize, shadowSize);
            glad_glBindFramebuffer(GL_FRAMEBUFFER, shadowFramebuffer);
            glad_glClear(GL_DEPTH_BUFFER_BIT);
            glad_glUseProgram(depthProgram);
            glad_glUniformMatrix4fv(depthLightSpaceLocation, 1, GL_FALSE, lightSpace.value);
            glad_glCullFace(GL_FRONT);
            drawDepthItems(depthModelLocation, items);
            glad_glCullFace(GL_BACK);
            glad_glBindFramebuffer(GL_FRAMEBUFFER, 0);
        }

        int displayWidth = 0;
        int displayHeight = 0;
        glfwGetFramebufferSize(window, &displayWidth, &displayHeight);
        glad_glViewport(0, 0, displayWidth, displayHeight);
        glad_glClearColor(clearColor.x, clearColor.y, clearColor.z, clearColor.w);
        glad_glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

        glad_glUseProgram(litProgram);
        const Mat4 projection =
            perspective(45.0f * kPi / 180.0f,
                        displayHeight > 0 ? static_cast<float>(displayWidth) / static_cast<float>(displayHeight) : 1.0f,
                        0.05f, 40.0f);
        const Mat4 view = camera.view();
        glad_glUniformMatrix4fv(projectionLocation, 1, GL_FALSE, projection.value);
        glad_glUniformMatrix4fv(viewLocation, 1, GL_FALSE, view.value);
        glad_glUniformMatrix4fv(lightSpaceLocation, 1, GL_FALSE, lightSpace.value);
        glad_glUniform3f(lightDirectionLocation, lightDirection.x, lightDirection.y, lightDirection.z);
        glad_glUniform3f(lightColorLocation, 1.0f, 0.92f, 0.78f);
        glad_glUniform1i(shadowMapLocation, 0);
        glad_glUniform1i(enableShadowsLocation, enableShadows ? 1 : 0);
        glad_glActiveTexture(GL_TEXTURE0);
        glad_glBindTexture(GL_TEXTURE_2D, shadowTexture);
        drawLitItems(modelLocation, colorLocation, items);
        if (mode == 2 && coneTrail.size() >= 2) {
            std::size_t firstTrailPoint = 0;
            if (coneTrailMode == 0) {
                const float radiusSquared = coneBobOffset.x * coneBobOffset.x + coneBobOffset.z * coneBobOffset.z;
                float orbitSpeed = coneSpeed;
                if (radiusSquared > 0.00001f)
                    orbitSpeed = std::abs((coneBobOffset.x * coneBobVelocity.z - coneBobOffset.z * coneBobVelocity.x) /
                                          radiusSquared);
                const float trailDuration = 2.0f * kPi / (3.0f * std::max(0.1f, orbitSpeed));
                const float cutoff = simulationTime - trailDuration;
                const auto firstVisible =
                    std::lower_bound(coneTrail.begin(), coneTrail.end(), cutoff,
                                     [](const auto& sample, float time) { return sample.first < time; });
                firstTrailPoint = static_cast<std::size_t>(std::distance(coneTrail.begin(), firstVisible));
                if (firstTrailPoint > 0)
                    --firstTrailPoint;
            }
            const std::size_t visiblePointCount = coneTrail.size() - firstTrailPoint;
            if (visiblePointCount >= 2) {
                glad_glUseProgram(trailProgram);
                glad_glUniformMatrix4fv(trailProjectionLocation, 1, GL_FALSE, projection.value);
                glad_glUniformMatrix4fv(trailViewLocation, 1, GL_FALSE, view.value);
                glad_glUniform3f(trailColorLocation, 1.0f, 0.88f, 0.08f);
                glad_glBindVertexArray(coneTrailVao);
                glad_glLineWidth(2.0f);
                glad_glDrawArrays(GL_LINE_STRIP, static_cast<GLint>(firstTrailPoint),
                                  static_cast<GLsizei>(visiblePointCount));
                glad_glBindVertexArray(0);
            }
        }
        if (mode == 0) {
            const float frameTop = pendulum.length + 1.8f;
            const Vec3 pivot{0.0f, frameTop - 0.055f, 0.0f};
            const Vec3 lowestPoint = pivot + Vec3{0.0f, -pendulum.length, 0.0f};
            const Mat4 pendulumViewProjection = projection * view;
            const ImVec2 pivotScreen = projectBall(pivot, pendulumViewProjection, io.DisplaySize);
            const ImVec2 lowestScreen = projectBall(lowestPoint, pendulumViewProjection, io.DisplaySize);
            ImDrawList* drawList = ImGui::GetBackgroundDrawList();
            const ImU32 markerColor = IM_COL32(255, 215, 92, 220);
            drawList->AddLine(pivotScreen, lowestScreen, markerColor, 2.0f);
            drawList->AddLine({lowestScreen.x - 8.0f, lowestScreen.y}, {lowestScreen.x + 8.0f, lowestScreen.y},
                              markerColor, 2.0f);
        } else if (mode == 2 && coneReferenceSet) {
            const float cosine =
                std::clamp(physicsParameters.gravity / (coneSpeed * coneSpeed * coneLength), 0.0f, 1.0f);
            const float trayRadius = coneLength * std::sqrt(1.0f - cosine * cosine);
            const Vec3 radial{std::cos(coneReferenceAngle), 0.0f, std::sin(coneReferenceAngle)};
            const Mat4 coneViewProjection = projection * view;
            const ImVec2 lineStart = projectBall({0.0f, 0.275f, 0.0f}, coneViewProjection, io.DisplaySize);
            const ImVec2 lineEnd =
                projectBall({radial.x * trayRadius, 0.275f, radial.z * trayRadius}, coneViewProjection, io.DisplaySize);
            ImGui::GetBackgroundDrawList()->AddLine(lineStart, lineEnd, IM_COL32(75, 225, 255, 230), 2.0f);
        }

        ImGui::Render();
        glad_glDisable(GL_DEPTH_TEST);
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
        glad_glEnable(GL_DEPTH_TEST);
        glfwSwapBuffers(window);
    }

    glad_glDeleteFramebuffers(1, &shadowFramebuffer);
    glad_glDeleteTextures(1, &shadowTexture);
    glad_glDeleteProgram(depthProgram);
    glad_glDeleteProgram(litProgram);
    glad_glDeleteProgram(trailProgram);
    glad_glDeleteBuffers(1, &coneTrailVbo);
    glad_glDeleteVertexArrays(1, &coneTrailVao);
    cube.destroy();
    sphere.destroy();
    hinge.destroy();
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}

} // namespace physics_simulator
