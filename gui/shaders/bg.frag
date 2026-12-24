#version 450
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 outColor;
void main() {
    vec2 d = (v_uv - vec2(0.5, 0.45)) * vec2(1.0, 0.85);
    float t = clamp(length(d) / 0.72, 0.0, 1.0);
    t = t * t * (3.0 - 2.0 * t);
    vec3 cCenter = vec3(0.106, 0.106, 0.122); // #1b1b1f
    vec3 cEdge   = vec3(0.051, 0.051, 0.059); // #0d0d0f
    outColor = vec4(mix(cCenter, cEdge, t), 1.0);
}
