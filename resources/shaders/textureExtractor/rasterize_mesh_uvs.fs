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
#include "../common/sampling3D.h"

___out vec4 out_Color;

uniform mat4 transform;

___in vec3 pos_fs;
___in vec2 uv_fs;

void main(void){

    vec3 world_pos = vec3(transform * vec4(pos_fs, 1.0f));

    int atlas_coords[8];
    vec3 fract_p;

    bool ok = getAtlasCoords(world_pos, atlas_coords, fract_p, false);

    vec4 color = vec4(0);
    if(ok){
        float weights[8];
        buildLerpWeights(fract_p, weights);

        for(int i=0; i<8; i++){
            color += texelFetch(sampler3D(svo.voxels_colors.tex), unpackivec3(atlas_coords[i]), 0) * weights[i];
        }
    }

    out_Color = vec4(color.y, color.z, color.w, 1);
}
