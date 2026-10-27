#version 330

uniform sampler2D Texture;

in vec2 v_im_coords;
in float v_opacity;

out vec4 frag_color;

void main() {
    // Viewport 的纹理是预乘 alpha 的（颜色已经乘过一次 alpha），
    // 这里除回去，再交给普通的 SRC_ALPHA 混合；否则半透明的边缘会被乘两次，细线变细
    vec4 color = texture(Texture, v_im_coords);
    if (color.a <= 0.0) discard;
    frag_color = vec4(color.rgb / color.a, color.a * v_opacity);
}
