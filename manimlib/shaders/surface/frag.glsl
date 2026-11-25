#version 330

in vec4 v_color;
out vec4 frag_color;

void main() {
    frag_color = v_color;
    // 完全透明的像素直接丢掉：不然它虽然看不见，还是会写深度，把后面的东西挡住
    if (frag_color.a == 0) discard;
}
