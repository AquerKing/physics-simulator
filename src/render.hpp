#pragma once
#include "glad/gl.h"
#include "math.hpp"
#define GLFW_INCLUDE_NONE
#include <vector>

namespace physics_simulator {
struct Vertex {
    float position[3];
    float normal[3];
};

struct Mesh {
    GLuint vao = 0, vbo = 0, ebo = 0;
    GLsizei indexCount = 0;
    void upload(const std::vector<Vertex>&, const std::vector<unsigned int>&);
    void draw() const;
    void destroy();
};

Mesh makeCube();
Mesh makeSphere(int rings, int segments);
Mesh makeLowerHemisphere(int rings, int segments);
GLuint compileShader(GLenum, const char*);
GLuint makeProgram(const char*, const char*);

struct DrawItem {
    const Mesh* mesh;
    Mat4 model;
    Vec3 color;
};

void addBar(std::vector<DrawItem>&, const Mesh&, const Vec3&, const Vec3&, float, const Vec3&);
void addStand(std::vector<DrawItem>&, const Mesh&, float, float, float);
void drawDepthItems(GLint, const std::vector<DrawItem>&);
void drawLitItems(GLint, GLint, const std::vector<DrawItem>&);
} // namespace physics_simulator
