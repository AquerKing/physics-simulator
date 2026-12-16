#include "render.hpp"
#include <cmath>
#include <cstdio>
#include <initializer_list>
namespace physics_simulator {

void Mesh::upload(const std::vector<Vertex> &vertices,
                  const std::vector<unsigned int> &indices) {
    indexCount = static_cast<GLsizei>(indices.size());
    glad_glGenVertexArrays(1, &vao);
    glad_glGenBuffers(1, &vbo);
    glad_glGenBuffers(1, &ebo);
    glad_glBindVertexArray(vao);
    glad_glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glad_glBufferData(GL_ARRAY_BUFFER,
                      static_cast<GLsizeiptr>(vertices.size() * sizeof(Vertex)),
                      vertices.data(), GL_STATIC_DRAW);
    glad_glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
    glad_glBufferData(
        GL_ELEMENT_ARRAY_BUFFER,
        static_cast<GLsizeiptr>(indices.size() * sizeof(unsigned int)),
        indices.data(), GL_STATIC_DRAW);
    glad_glEnableVertexAttribArray(0);
    glad_glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                               reinterpret_cast<void *>(0));
    glad_glEnableVertexAttribArray(1);
    glad_glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, sizeof(Vertex),
                               reinterpret_cast<void *>(sizeof(float) * 3));
    glad_glBindVertexArray(0);
}

void Mesh::draw() const {
    glad_glBindVertexArray(vao);
    glad_glDrawElements(GL_TRIANGLES, indexCount, GL_UNSIGNED_INT, nullptr);
}

void Mesh::destroy() {
    glad_glDeleteBuffers(1, &ebo);
    glad_glDeleteBuffers(1, &vbo);
    glad_glDeleteVertexArrays(1, &vao);
}

Mesh makeCube() {
    const float positions[6][4][3] = {
        {{-1, -1, 1}, {1, -1, 1}, {1, 1, 1}, {-1, 1, 1}},
        {{1, -1, -1}, {-1, -1, -1}, {-1, 1, -1}, {1, 1, -1}},
        {{-1, 1, 1}, {1, 1, 1}, {1, 1, -1}, {-1, 1, -1}},
        {{-1, -1, -1}, {1, -1, -1}, {1, -1, 1}, {-1, -1, 1}},
        {{1, -1, 1}, {1, -1, -1}, {1, 1, -1}, {1, 1, 1}},
        {{-1, -1, -1}, {-1, -1, 1}, {-1, 1, 1}, {-1, 1, -1}}};
    const Vec3 normals[6] = {{0, 0, 1},  {0, 0, -1}, {0, 1, 0},
                             {0, -1, 0}, {1, 0, 0},  {-1, 0, 0}};
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (int face = 0; face < 6; ++face) {
        for (int vertex = 0; vertex < 4; ++vertex)
            vertices.push_back(
                {{positions[face][vertex][0], positions[face][vertex][1],
                  positions[face][vertex][2]},
                 {normals[face].x, normals[face].y, normals[face].z}});
        const unsigned int base = static_cast<unsigned int>(face * 4);
        indices.insert(indices.end(),
                       {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

Mesh makeSphere(int rings, int segments) {
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;
    for (int ring = 0; ring <= rings; ++ring) {
        const float v = static_cast<float>(ring) / static_cast<float>(rings);
        const float phi = v * kPi;
        for (int segment = 0; segment <= segments; ++segment) {
            const float u =
                static_cast<float>(segment) / static_cast<float>(segments);
            const float theta = u * 2.0f * kPi;
            const Vec3 normal{std::sin(phi) * std::cos(theta), std::cos(phi),
                              std::sin(phi) * std::sin(theta)};
            vertices.push_back({{normal.x, normal.y, normal.z},
                                {normal.x, normal.y, normal.z}});
        }
    }
    for (int ring = 0; ring < rings; ++ring) {
        for (int segment = 0; segment < segments; ++segment) {
            const unsigned int row =
                static_cast<unsigned int>(ring * (segments + 1) + segment);
            const unsigned int next =
                row + static_cast<unsigned int>(segments + 1);
            indices.insert(indices.end(),
                           {row, next, row + 1, row + 1, next, next + 1});
        }
    }
    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

Mesh makeLowerHemisphere(int rings, int segments) {
    std::vector<Vertex> vertices;
    std::vector<unsigned int> indices;

    for (int ring = 0; ring <= rings; ++ring) {
        const float v = static_cast<float>(ring) / static_cast<float>(rings);
        const float phi = (0.5f + 0.5f * v) * kPi;
        for (int segment = 0; segment <= segments; ++segment) {
            const float u =
                static_cast<float>(segment) / static_cast<float>(segments);
            const float theta = u * 2.0f * kPi;
            const Vec3 normal{std::sin(phi) * std::cos(theta), std::cos(phi),
                              std::sin(phi) * std::sin(theta)};
            vertices.push_back({{normal.x, normal.y, normal.z},
                                {normal.x, normal.y, normal.z}});
        }
    }

    for (int ring = 0; ring < rings; ++ring) {
        for (int segment = 0; segment < segments; ++segment) {
            const unsigned int row =
                static_cast<unsigned int>(ring * (segments + 1) + segment);
            const unsigned int next =
                row + static_cast<unsigned int>(segments + 1);
            indices.insert(indices.end(),
                           {row, row + 1, next, row + 1, next + 1, next});
        }
    }

    const unsigned int capCenter = static_cast<unsigned int>(vertices.size());
    vertices.push_back({{0.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}});
    const unsigned int equator = 0;
    for (int segment = 0; segment < segments; ++segment) {
        indices.insert(indices.end(),
                       {capCenter,
                        equator + static_cast<unsigned int>(segment + 1),
                        equator + static_cast<unsigned int>(segment)});
    }

    Mesh mesh;
    mesh.upload(vertices, indices);
    return mesh;
}

GLuint compileShader(GLenum type, const char *source) {
    const GLuint shader = glad_glCreateShader(type);
    glad_glShaderSource(shader, 1, &source, nullptr);
    glad_glCompileShader(shader);
    GLint success = GL_FALSE;
    glad_glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
    if (!success) {
        char log[2048]{};
        glad_glGetShaderInfoLog(shader, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Shader compilation failed: %s\n", log);
    }
    return shader;
}

GLuint makeProgram(const char *vertexSource, const char *fragmentSource) {
    const GLuint vertex = compileShader(GL_VERTEX_SHADER, vertexSource);
    const GLuint fragment = compileShader(GL_FRAGMENT_SHADER, fragmentSource);
    const GLuint program = glad_glCreateProgram();
    glad_glAttachShader(program, vertex);
    glad_glAttachShader(program, fragment);
    glad_glLinkProgram(program);
    GLint success = GL_FALSE;
    glad_glGetProgramiv(program, GL_LINK_STATUS, &success);
    if (!success) {
        char log[2048]{};
        glad_glGetProgramInfoLog(program, sizeof(log), nullptr, log);
        std::fprintf(stderr, "Shader linking failed: %s\n", log);
    }
    glad_glDeleteShader(vertex);
    glad_glDeleteShader(fragment);
    return program;
}

void addBar(std::vector<DrawItem> &items, const Mesh &cube, const Vec3 &start,
            const Vec3 &end, float radius, const Vec3 &color) {
    const Vec3 direction = end - start;
    const float length = std::sqrt(dot(direction, direction));
    if (length < 0.0001f)
        return;
    const Vec3 vertical = direction * (1.0f / length);
    const Vec3 reference = std::abs(vertical.z) < 0.9f ? Vec3{0.0f, 0.0f, 1.0f}
                                                       : Vec3{1.0f, 0.0f, 0.0f};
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
    items.push_back({&cube,
                     translate((start + end) * 0.5f) * orientation *
                         scale({radius, length * 0.5f, radius}),
                     color});
}

void addStand(std::vector<DrawItem> &items, const Mesh &cube, float centerX,
              float width, float height) {
    const Vec3 metal{0.24f, 0.29f, 0.33f};
    const Vec3 base{0.12f, 0.16f, 0.19f};
    items.push_back({&cube,
                     translate({centerX, 0.10f, 0.0f}) *
                         scale({width * 0.55f, 0.10f, 0.48f}),
                     base});
    for (float side : {-1.0f, 1.0f})
        addBar(items, cube, {centerX + side * width * 0.5f, 0.20f, 0.0f},
               {centerX + side * width * 0.5f, height, 0.0f}, 0.045f, metal);
    addBar(items, cube, {centerX - width * 0.5f, height, 0.0f},
           {centerX + width * 0.5f, height, 0.0f}, 0.055f, metal);
}

void drawDepthItems(GLint modelLocation, const std::vector<DrawItem> &items) {
    for (const DrawItem &item : items) {
        glad_glUniformMatrix4fv(modelLocation, 1, GL_FALSE, item.model.value);
        item.mesh->draw();
    }
}

void drawLitItems(GLint modelLocation, GLint colorLocation,
                  const std::vector<DrawItem> &items) {
    for (const DrawItem &item : items) {
        glad_glUniformMatrix4fv(modelLocation, 1, GL_FALSE, item.model.value);
        glad_glUniform3f(colorLocation, item.color.x, item.color.y,
                         item.color.z);
        item.mesh->draw();
    }
}

} // namespace physics_simulator
