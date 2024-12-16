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

/*-- layout(location = 0) in --*/ vec2 position;

___out vec3 world_pos;
___flat ___out float flat_pos;

uniform mat4 projectionView;
uniform mat4 transform;
uniform int SelectedAxis;


void main(void){

	vec4 ws = transform * vec4(position * 1.0f, 0.0, 1.0);
    world_pos = vec3(ws);
	
	gl_Position = projectionView * ws;

    if(SelectedAxis == 0){
        flat_pos = ws.x;
    }else if(SelectedAxis == 1){
        flat_pos = ws.y;
    }else{
        flat_pos = ws.z;
    }

}
