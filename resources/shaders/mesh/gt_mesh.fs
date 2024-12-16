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
//-- #extension GL_NV_shader_atomic_float : enable
//-- #extension GL_KHR_shader_subgroup_arithmetic : enable
//-- #extension GL_KHR_shader_subgroup_vote : enable
//-- #extension GL_KHR_shader_subgroup_ballot : enable
//-- #extension GL_NV_shader_subgroup_partitioned : enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/GPUCommonTypes.h"

___out vec4 out_Color;

uniform vec3 camPos;
uniform ivec2 mousePos;

___in vec3 pos_fs;
___in vec3 normal_fs;
___in vec3 mesh_pos_fs; // 3d coords before transform is applied

/*-- layout(origin_upper_left, pixel_center_integer) in --*/ vec4 gl_FragCoord;
//-- layout(binding = 0, std430) restrict volatile buffer AtomicsBlock{
vec4 cursor3d[100];
int count;
//-- };


void main(void){

    vec3 toCam = normalize(camPos - pos_fs);
    vec3 N = normalize(normal_fs);
    float d = abs(dot(toCam, N));

//    out_Color = vec4(d, d, d, 0.5f);
    out_Color = vec4(d, d, d, 1.0f);

    if(mousePos == ivec2(gl_FragCoord)){

        float dist = length(camPos - pos_fs);

        int index = atomicAdd(count, 1);
        cursor3d[index] = vec4(mesh_pos_fs, dist);

    }

}
