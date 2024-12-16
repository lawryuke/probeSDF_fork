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
//-- #extension GL_ARB_bindless_texture : enable

#include "../common/GLSLDefines.h"

___out vec4 out_Color;

___in vec2 texCoords;

uniform uvec2 handle;
uniform vec2 uv_scale;


void main(void){

	/*-- layout(rgba16f)--*/ image2D Image = /*-- layout(rgba16f)--*/ image2D(packUint2x32(handle));
	vec4 c = imageLoad(Image, ivec2(texCoords*uv_scale*imageSize(Image)));
//    c.w = 1.0f - c.w;
	out_Color = c;
	
}
