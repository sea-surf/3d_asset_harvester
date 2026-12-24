#version 450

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

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_nrm;
layout(location = 2) in uvec4 a_rgba_cls;

layout(location = 0) out vec3 v_c;
layout(location = 1) out vec3 v_n;
layout(location = 2) out vec3 v_view;
layout(location = 3) flat out int v_drop;

void main() {
    uint cls = a_rgba_cls.w;
    int drop = 0;
    if (u.classMask != 0xffffffffu && ((1u << cls) & u.classMask) == 0u) {
        drop = 1;
    }
    v_drop = drop;

    vec3 pc = vec3(
        dot(u.r0.xyz, a_pos) + u.r0.w,
        dot(u.r1.xyz, a_pos) + u.r1.w,
        dot(u.r2.xyz, a_pos) + u.r2.w
    );
    v_n = vec3(dot(u.r0.xyz, a_nrm), dot(u.r1.xyz, a_nrm), dot(u.r2.xyz, a_nrm));
    v_c = vec3(a_rgba_cls.xyz) / 255.0;
    v_view = pc;

    float near = 0.02;
    float far = 1000.0;
    gl_Position = vec4(
        pc.x * u.focal.x / (0.5 * u.viewport.x),
        pc.y * u.focal.y / (0.5 * u.viewport.y),
        (far / (far - near)) * (pc.z - near),
        pc.z
    );
}
