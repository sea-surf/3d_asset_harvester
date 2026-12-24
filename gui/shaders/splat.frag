#version 450
layout(location = 0) in vec4 v_color;
layout(location = 1) in vec2 v_pos;
layout(location = 0) out vec4 outColor;

void main() {
    float A = -dot(v_pos, v_pos);
    if (A < -4.0) discard;
    float B = exp(A) * v_color.a;
    if (B < (1.0 / 255.0)) discard;
    outColor = vec4(B * v_color.rgb, B);
}
