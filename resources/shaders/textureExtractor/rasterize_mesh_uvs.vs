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

/*-- layout(location = 0) in --*/ vec3 position;
/*-- layout(location = 2) in --*/ vec2 uv;

___out vec3 pos_fs;
___out vec2 uv_fs;

void main(void){
	pos_fs = position;
    uv_fs = uv;

    gl_Position = vec4(uv.x * 2.0f - 1.0f, uv.y * 2.0f - 1.0f, 0, 1);

}
