//
// Copyright (C) 2024, Inria
// MORPHEO research group, https://team.inria.fr/morpheo
// All rights reserved.
//
// This software is free for non-commercial, research and evaluation use
// under the terms of the LICENSE.md file.
//
// For inquiries contact briac.toussaint@inria.fr, jean-sebastien.franco@inria.fr
//

//-- #version 460 core
//-- #extension GL_ARB_shading_language_include :   require
//-- #extension GL_NV_gpu_shader5 : enable
//-- #extension GL_NV_shader_buffer_load : enable
//-- #extension GL_ARB_bindless_texture : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/GPUCommonTypes.h"

//-- layout(points) in;
//-- layout(line_strip, max_vertices=4) out;

___out vec4 color_fs;

___in segment segment_gs[];

uniform mat4 canvas_transform;

void main(void){
	const float PI_OVER_2 = 1.5707963267948966;
	
	vec2 a = segment_gs[0].a;
	vec2 b = segment_gs[0].b;
	
	vec2 c = 0.5f*(a+b);
	vec2 e = b-a;
	vec2 n = vec2(-e.y, e.x);
	
	//float hue = clamp(atan(b.y-a.y, b.x-a.x) / PI_OVER_2 * 0.5f + 0.5f, 0.0f, 1.0f);
	//vec3 hsv = vec3(hue, 1.0f, 1.0f);
	//vec4 c = vec4(hsv2rgb(hsv), 1.0f);
	
	gl_Position = canvas_transform * vec4(a.x, a.y, 0, 1);
	color_fs = vec4(0, 1, 0, 1);
	EmitVertex();
	gl_Position = canvas_transform * vec4(b.x, b.y, 0, 1);
	color_fs = vec4(0, 1, 0, 1);
	EmitVertex();
	EndPrimitive();

	
	gl_Position = canvas_transform * vec4(c, 0, 1);
	color_fs = vec4(1, 0, 0, 1);
	EmitVertex();
	gl_Position = canvas_transform * vec4(c+n, 0, 1);
	color_fs = vec4(1, 0, 0, 1);
	EmitVertex();
	EndPrimitive();
}
