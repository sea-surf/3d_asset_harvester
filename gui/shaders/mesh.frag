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

layout(location = 0) in vec3 v_c;
layout(location = 1) in vec3 v_n;
layout(location = 2) in vec3 v_view;
layout(location = 3) flat in int v_drop;

layout(location = 0) out vec4 outColor;

void main() {
    if (v_drop == 1) discard;
    vec3 n = normalize(v_n);
    vec3 vw = normalize(v_view);
    float l = abs(dot(n, vw));
    vec3 base = (u.shaded == 1) ? vec3(0.78, 0.79, 0.81) : v_c;
    float k = (u.shaded == 1) ? (0.22 + 0.78 * l) : (0.64 + 0.36 * l);
    outColor = vec4(base * k, 1.0);
}
