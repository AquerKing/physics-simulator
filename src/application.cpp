#include "glad/gl.h"
#define GLFW_INCLUDE_NONE
#include "camera.hpp"
#include "simulation.hpp"
#include "render.hpp"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include <array>
#include <numeric>
namespace physics_simulator {
namespace {
void glfwErrorCallback(int error, const char* description) { std::fprintf(stderr, "GLFW Error %d: %s\n", error, description); }
void scrollCallback(GLFWwindow* window, double, double yOffset) { auto* camera=static_cast<Camera*>(glfwGetWindowUserPointer(window)); if(camera) camera->scroll(static_cast<float>(yOffset)); }
}
int runApplication()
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
    if (gladLoadGL(reinterpret_cast<GLADloadfunc>(glfwGetProcAddress)) == 0)
    {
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

    Mesh cube = makeCube();
    Mesh sphere = makeSphere(24, 32);
    Mesh hinge = makeLowerHemisphere(16, 32);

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
    bool running = false;
    int mode = 0;
    std::vector<double> manualCrossings;
    std::vector<float> cradleHeights;
    std::array<Vec3, 256> coneTrail{};
    int coneTrailCount = 0;
    double coneRunStart = 0.0;
    double coneLastSample = 0.0;
    std::vector<double> conePeriods;
    bool draggingCradle = false;
    int selectedBalls = 1;
    float cradlePullAngle = 0.0f;
    float recordedLiftHeight = 0.0f;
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
    glad_glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH_COMPONENT24, shadowSize, shadowSize, 0, GL_DEPTH_COMPONENT, GL_FLOAT, nullptr);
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
    const Mat4 lightSpace = orthographic(-8.0f, 8.0f, -5.0f, 7.0f, 1.0f, 25.0f) * lookAt(lightPosition, {0.0f, 1.2f, 0.0f}, {0.0f, 1.0f, 0.0f});
    bool enableShadows = true;
    bool showDemoWindow = false;
    ImVec4 clearColor(0.24f, 0.52f, 0.82f, 1.0f);

    glad_glEnable(GL_DEPTH_TEST);
    glad_glEnable(GL_CULL_FACE);
    glad_glCullFace(GL_BACK);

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
            running = false;
            newton.reset();
            manualCrossings.clear();
            cradleHeights.clear();
            conePeriods.clear();
            coneTrailCount = 0;
        }
        ImGui::Separator();
        bool resetExperiment = false;
        if (mode == 0)
        {
            resetExperiment |= ImGui::SliderFloat("Length (m)", &pendulum.length, 0.5f, 2.0f, "%.2f");
            resetExperiment |= ImGui::SliderFloat("Release angle (deg)", &singleAngle, 2.0f, 15.0f, "%.1f");
            ImGui::SliderFloat("Bob mass (kg)", &pendulum.mass, 0.05f, 0.5f, "%.2f");
            const double theoreticalPeriod = 2.0 * kPi * std::sqrt(pendulum.length / kGravity);
            ImGui::Text("Theoretical T: %.3f s", theoreticalPeriod);
            ImGui::Text("Reference g: %.3f m/s^2", static_cast<double>(kGravity));
            if (ImGui::Button(running ? "Stop" : "Release"))
            {
                running = !running;
                if (running)
                {
                    simulationTime = 0.0f;
                    pendulum.angle = singleAngle * kDegrees;
                    manualCrossings.clear();
                }
            }
            ImGui::SameLine();
            if (ImGui::Button("Manual record") && running)
                manualCrossings.push_back(simulationTime);
            ImGui::SameLine();
            if (ImGui::Button("Reset##simple_pendulum"))
            {
                running = false;
                simulationTime = 0.0f;
                pendulum.angle = singleAngle * kDegrees;
                manualCrossings.clear();
            }
            const auto& crossings = manualCrossings;
            ImGui::Text("Lowest-point records: %d", static_cast<int>(crossings.size()));
            ImGui::TextWrapped("Record each lowest-point pass. At least 11 passes are needed for 5 complete cycles; more records keep updating the result.");
            if (crossings.size() > 10)
            {
                // Two lowest-point passes make one full cycle. Use the last pass
                // with the same travel direction as the first recorded pass.
                const size_t completeCycles = (crossings.size() - 1) / 2;
                const double measuredPeriod = (crossings[completeCycles * 2] - crossings[0]) / completeCycles;
                if (measuredPeriod > 0.0)
                {
                    const double measuredGravity = 4.0 * kPi * kPi * pendulum.length / (measuredPeriod * measuredPeriod);
                    ImGui::Text("Measured T: %.3f s (%d complete cycles)", measuredPeriod, static_cast<int>(completeCycles));
                    ImGui::Text("Measured g: %.3f m/s^2", measuredGravity);
                    ImGui::Text("Absolute error |g - g_ref|: %.3f m/s^2", std::abs(measuredGravity - kGravity));
                }
            }
        }
        else if (mode == 1)
        {
            resetExperiment |= ImGui::SliderInt("Selected left balls", &selectedBalls, 1, 3);
            constexpr float maxCradleAngle = 89.5f;
            resetExperiment |= ImGui::SliderFloat("Pull angle (deg)", &cradlePullAngle, 0.0f, maxCradleAngle, "%.1f");
            resetExperiment |= ImGui::SliderFloat("Release angle (deg)", &newton.releaseAngle, 10.0f, maxCradleAngle, "%.1f");
            for (int index = 0; index < 5; ++index)
            {
                char label[32];
                std::snprintf(label, sizeof(label), "Ball %d mass (kg)", index + 1);
                ImGui::SliderFloat(label, &newton.mass[index], 0.05f, 0.5f, "%.2f");
            }
            ImGui::Text("Use Pull angle or drag the selected balls in the viewport (max %.1f deg).", maxCradleAngle);
            if (ImGui::IsMouseDragging(ImGuiMouseButton_Left) && !io.WantCaptureMouse)
            {
                draggingCradle = true;
                const ImVec2 delta = ImGui::GetMouseDragDelta(ImGuiMouseButton_Left);
                cradlePullAngle = std::clamp(std::abs(delta.y) * 0.35f, 0.0f, 90.0f);
            }
            if (draggingCradle && ImGui::IsMouseReleased(ImGuiMouseButton_Left))
            {
                newton.raisedCount = selectedBalls;
                newton.releaseAngle = std::clamp(cradlePullAngle, 0.0f, maxCradleAngle);
                newton.reset(); draggingCradle = false;
            }
            if (ImGui::Button(running ? "Pause" : "Release cradle"))
            {
                if (!running)
                {
                    bool othersStill = true;
                    for (int i = selectedBalls; i < 5; ++i) othersStill &= std::abs(newton.velocity[i]) < 0.02f && std::abs(newton.angle[i]) < 0.03f;
                    if (othersStill)
                    {
                        newton.raisedCount = selectedBalls;
                        newton.releaseAngle = std::clamp(cradlePullAngle > 0.0f ? cradlePullAngle : newton.releaseAngle, 0.0f, maxCradleAngle);
                        newton.reset(); running = true; cradleHeights.clear();
                    }
                    else ImGui::TextWrapped("Wait for the other balls to stop before releasing.");
                }
                else running = false;
            }
            ImGui::SameLine();
            if (ImGui::Button("Record height"))
            {
                recordedLiftHeight = 1.0f - std::cos(std::abs(newton.angle[4]));
                cradleHeights.push_back(recordedLiftHeight);
            }
            ImGui::Text("Rightmost ball lift: %.3f m; trials: %d / 3", recordedLiftHeight, static_cast<int>(cradleHeights.size()));
            if (!cradleHeights.empty())
            {
                const float avgHeight = std::accumulate(cradleHeights.begin(), cradleHeights.end(), 0.0f) / cradleHeights.size();
                const float pBefore = newton.mass[0] * std::sqrt(2.0f * kGravity * (1.0f - std::cos(newton.releaseAngle * kDegrees)));
                const float pAfter = newton.mass[4] * std::sqrt(2.0f * kGravity * avgHeight);
                const float momentumError = pBefore > 1e-5f ? std::abs(pAfter - pBefore) / pBefore * 100.0f : 0.0f;
                const float kineticLoss = pBefore > 1e-5f ? std::clamp(1.0f - (pAfter * pAfter / (2.0f * newton.mass[4])) / (pBefore * pBefore / (2.0f * newton.mass[0])), 0.0f, 1.0f) * 100.0f : 0.0f;
                ImGui::Text("Momentum deviation: %.1f%%; kinetic energy loss: %.1f%%", momentumError, kineticLoss);
            }
        }
        else
        {
            resetExperiment |= ImGui::SliderFloat("Length (m)", &coneLength, 0.5f, 2.0f, "%.2f");
            constexpr float maxSafeConeSpeed = 4.0f;
            resetExperiment |= ImGui::SliderFloat("Angular speed (rad/s)", &coneSpeed, 0.5f, maxSafeConeSpeed, "%.2f");
            ImGui::SliderFloat("Bob mass (kg)", &coneMass, 0.05f, 0.5f, "%.2f");
            if (coneSpeed > maxSafeConeSpeed)
            {
                coneSpeed = maxSafeConeSpeed; running = false;
                ImGui::TextWrapped("Safety limit exceeded. The conical pendulum was stopped.");
            }
            if (ImGui::Button(running ? "Pause" : "Start"))
            {
                running = !running;
                if (running) { coneTrailCount = 0; simulationTime = 0.0f; coneRunStart = glfwGetTime(); coneLastSample = coneRunStart; }
            }
            ImGui::SameLine();
            const float cosine = std::clamp(kGravity / (coneSpeed * coneSpeed * coneLength), 0.0f, 1.0f);
            const float measuredRadius = coneLength * std::sqrt(1.0f - cosine * cosine);
            const float theoreticalOmega = std::sqrt(kGravity / std::max(0.01f, coneLength * cosine));
            if (ImGui::Button("Record period") && simulationTime > 0.0f)
            {
                conePeriods.push_back(simulationTime);
                simulationTime = 0.0f;
                coneRunStart = glfwGetTime();
            }
            if (!conePeriods.empty())
            {
                const double measuredPeriod = std::accumulate(conePeriods.begin(), conePeriods.end(), 0.0) / conePeriods.size();
                const float measuredOmega = static_cast<float>(2.0 * kPi / measuredPeriod);
                const float theoreticalOmegaForRadius = measuredRadius > 0.001f ? std::sqrt(kGravity / std::max(0.001f, coneLength * std::sqrt(1.0f - std::pow(measuredRadius / coneLength, 2.0f)))) : coneSpeed;
                ImGui::Text("Measured omega: %.3f rad/s; theory: %.3f; error %.1f%%", measuredOmega, theoreticalOmegaForRadius, std::abs(measuredOmega - theoreticalOmegaForRadius) / std::max(0.001f, theoreticalOmegaForRadius) * 100.0f);
            }
            ImGui::Text("Radius: %.3f m | Theoretical omega: %.3f rad/s", measuredRadius, theoreticalOmega);
            ImGui::Text("Elapsed: %.2f s | drag to orbit, scroll to zoom", simulationTime);
        }
        if (resetExperiment)
        {
            running = false; simulationTime = 0.0f; accumulator = 0.0f;
            manualCrossings.clear();
            coneTrailCount = 0; cradleHeights.clear(); newton.reset();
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
        if (mode == 2 && running && now - coneLastSample >= 0.04 && coneTrailCount < static_cast<int>(coneTrail.size()))
        {
            const float cosineForTrail = std::clamp(kGravity / (coneSpeed * coneSpeed * coneLength), 0.0f, 1.0f);
            const float trailRadius = coneLength * std::sqrt(1.0f - cosineForTrail * cosineForTrail);
            coneTrail[coneTrailCount++] = {trailRadius * std::cos(coneSpeed * static_cast<float>(simulationTime)), 0.0f,
                                           trailRadius * std::sin(coneSpeed * static_cast<float>(simulationTime))};
            coneLastSample = now;
        }
        std::vector<DrawItem> items = {
            {&cube, translate({0.0f, -0.12f, 0.0f}) * scale({6.0f, 0.12f, 4.5f}), {0.34f, 0.37f, 0.40f}}};
        const Vec3 steel{0.70f, 0.75f, 0.79f};
        const Vec3 stringColor{0.82f, 0.80f, 0.71f};
        if (mode == 0)
        {
            const float frameTop = pendulum.length + 1.8f;
            constexpr float frameBeamHalfThickness = 0.055f;
            constexpr float hingeRadius = 0.045f;
            const float bobRadius = 0.09f + (pendulum.mass - 0.05f) * (0.10f / 0.45f);
            const Vec3 pivot{0.0f, frameTop - frameBeamHalfThickness, 0.0f};
            camera.target.y = frameTop * 0.52f;
            if (running)
            {
                const float omega = std::sqrt(kGravity / pendulum.length);
                pendulum.angle = singleAngle * kDegrees * std::cos(omega * static_cast<float>(simulationTime));
            }
            const PendulumPose pose = makePendulumPose(pendulum, pivot);
            const Vec3 direction = normalize(pose.bobPosition - pose.pivot);
            const float supportWidth = 2.0f * (pendulum.length * std::sin(15.0f * kDegrees) + bobRadius + 0.16f);
            addStand(items, cube, 0.0f, std::max(1.5f, supportWidth), frameTop);
            addBar(items, cube, pose.pivot, pose.bobPosition - direction * bobRadius, 0.012f, stringColor);
            items.push_back({&hinge, translate(pose.pivot) * scale({hingeRadius, hingeRadius, hingeRadius}), steel});
            items.push_back({&sphere, translate(pose.bobPosition) * scale({bobRadius, bobRadius, bobRadius}), steel});
        }
        else if (mode == 1)
        {
            constexpr float frameTop = 2.6f;
            constexpr float frameBeamHalfThickness = 0.055f;
            constexpr float hingeRadius = 0.045f;
            constexpr float ballRadius = 0.105f;
            constexpr float ballSpacing = 0.215f;
            constexpr float cradleSupportWidth = 3.35f;
            addStand(items, cube, 0.0f, cradleSupportWidth, frameTop);
            for (int index = 0; index < 5; ++index)
            {
                const Vec3 pivot{(index - 2) * ballSpacing, frameTop - frameBeamHalfThickness, 0.0f};
                newton.angle[index] = std::clamp(newton.angle[index], -89.5f * kDegrees, 89.5f * kDegrees);
                const Vec3 direction{std::sin(newton.angle[index]), -std::cos(newton.angle[index]), 0.0f};
                const Vec3 bob = pivot + direction;
                addBar(items, cube, pivot, bob - direction * ballRadius, 0.010f, stringColor);
                items.push_back({&hinge, translate(pivot) * scale({hingeRadius, hingeRadius, hingeRadius}), steel});
                const Vec3 ballColor = index < selectedBalls ? Vec3{0.95f, 0.48f, 0.16f} : steel;
                items.push_back({&sphere, translate(bob) * scale({ballRadius, ballRadius, ballRadius}), ballColor});
            }
        }
        else
        {
            const float cosine = std::min(1.0f, kGravity / (coneSpeed * coneSpeed * coneLength));
            const float radius = coneLength * std::sqrt(1.0f - cosine * cosine);
            constexpr float frameTop = 2.8f;
            constexpr float frameBeamHalfThickness = 0.055f;
            constexpr float hingeRadius = 0.045f;
            constexpr float bobRadius = 0.14f;
            const Vec3 pivot{0.0f, frameTop - frameBeamHalfThickness, 0.0f};
            const Vec3 bob{radius * std::cos(coneSpeed * simulationTime), pivot.y - coneLength * cosine, radius * std::sin(coneSpeed * simulationTime)};
            const Vec3 direction = normalize(bob - pivot);
            const float safeFrameWidth = 2.0f * (radius + bobRadius + 0.25f);
            addStand(items, cube, 0.0f, std::max(1.8f, safeFrameWidth), frameTop);
            items.push_back({&cube, translate({0.0f, 0.22f, 0.0f}) * scale({1.25f, 0.035f, 1.25f}), {0.69f, 0.55f, 0.32f}});
            const Vec3 trailColor{0.92f, 0.32f, 0.12f};
            for (int i = 1; i < coneTrailCount; ++i)
                addBar(items, cube, coneTrail[i - 1] + Vec3{0.0f, 0.27f, 0.0f}, coneTrail[i] + Vec3{0.0f, 0.27f, 0.0f}, 0.008f, trailColor);
            for (int ring = 1; ring <= 4; ++ring)
            {
                const float r = ring * 0.22f;
                for (int segment = 0; segment < 48; ++segment)
                {
                    const float a0 = 2.0f * kPi * segment / 48.0f;
                    const float a1 = 2.0f * kPi * (segment + 1) / 48.0f;
                    addBar(items, cube, {r * std::cos(a0), 0.26f, r * std::sin(a0)}, {r * std::cos(a1), 0.26f, r * std::sin(a1)}, 0.003f, {0.30f, 0.25f, 0.16f});
                }
            }
            addBar(items, cube, pivot, bob - direction * bobRadius, 0.012f, stringColor);
            items.push_back({&hinge, translate(pivot) * scale({hingeRadius, hingeRadius, hingeRadius}), steel});
            items.push_back({&sphere, translate(bob) * scale({bobRadius, bobRadius, bobRadius}), steel});
        }

        if (enableShadows)
        {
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
        const Mat4 projection = perspective(45.0f * kPi / 180.0f, displayHeight > 0 ? static_cast<float>(displayWidth) / static_cast<float>(displayHeight) : 1.0f, 0.05f, 40.0f);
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

}
