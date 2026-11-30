#version 450 core
#extension GL_EXT_samplerless_texture_functions : require

// Fills a color target with one texel: the value of a DCC "single" clear.
layout(binding = 0, set = 0) uniform TEXTURE texel;
layout(location = 0) out VECTOR color;

void main() {
	color = texelFetch(texel, ivec2(0), 0);
}
