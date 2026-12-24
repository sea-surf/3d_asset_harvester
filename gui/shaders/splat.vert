#version 450

struct GpuSplat {
    vec3 pos;
    uint classBit;
    vec4 color;
    vec4 covA; // c00, c01, c02, c11
    vec4 covB; // c12, c22, pad0, pad1
};

layout(std430, set = 0, binding = 0) readonly buffer SplatBuffer {
    GpuSplat splats[];
};

layout(push_constant) uniform PushConsts {
    vec4 r0;
    vec4 r1;
    vec4 r2;
    vec2 focal;
    vec2 viewport;
    float scaleMult;
    uint classMask;
    int shaded;
    int pad;
} u;

layout(location = 0) in vec2 a_pos;
layout(location = 1) in int a_index;

layout(location = 0) out vec4 v_color;
layout(location = 1) out vec2 v_pos;

void main() {
    GpuSplat s = splats[a_index];
    if (u.classMask != 0xffffffffu && (s.classBit & u.classMask) == 0u) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
    }

    vec3 pc = vec3(
        dot(u.r0.xyz, s.pos) + u.r0.w,
        dot(u.r1.xyz, s.pos) + u.r1.w,
        dot(u.r2.xyz, s.pos) + u.r2.w
    );
    if (pc.z < 0.05) {
        gl_Position = vec4(0.0, 0.0, 2.0, 1.0);
        return;
    }

    float iz = 1.0 / pc.z;
    vec3 t0 = (u.focal.x * iz) * (u.r0.xyz - (pc.x * iz) * u.r2.xyz);
    vec3 t1 = (u.focal.y * iz) * (u.r1.xyz - (pc.y * iz) * u.r2.xyz);

    float c00 = s.covA.x, c01 = s.covA.y, c02 = s.covA.z, c11 = s.covA.w;
    float c12 = s.covB.x, c22 = s.covB.y;
    float sm2 = u.scaleMult * u.scaleMult;

    vec3 St0 = sm2 * vec3(
        c00 * t0.x + c01 * t0.y + c02 * t0.z,
        c01 * t0.x + c11 * t0.y + c12 * t0.z,
        c02 * t0.x + c12 * t0.y + c22 * t0.z
    );
    vec3 St1 = sm2 * vec3(
        c00 * t1.x + c01 * t1.y + c02 * t1.z,
        c01 * t1.x + c11 * t1.y + c12 * t1.z,
        c02 * t1.x + c12 * t1.y + c22 * t1.z
    );

    float a = dot(t0, St0) + 0.3;
    float b = dot(t0, St1);
    float d = dot(t1, St1) + 0.3;

    float mid = 0.5 * (a + d);
    float rad2 = length(vec2(0.5 * (a - d), b));
    float l1 = mid + rad2;
    float l2 = max(mid - rad2, 0.1);
    vec2 dv = (abs(b) < 1e-8) ? (a >= d ? vec2(1.0, 0.0) : vec2(0.0, 1.0)) : normalize(vec2(b, l1 - a));
    vec2 major = min(sqrt(2.0 * l1), 1024.0) * dv;
    vec2 minor = min(sqrt(2.0 * l2), 1024.0) * vec2(dv.y, -dv.x);

    vec2 center = vec2(u.focal.x * pc.x * iz, u.focal.y * pc.y * iz);
    vec2 px = center + a_pos.x * major + a_pos.y * minor;

    v_color = s.color;
    v_pos = a_pos;
    gl_Position = vec4(px.x / (0.5 * u.viewport.x), px.y / (0.5 * u.viewport.y), 0.0, 1.0);
}
