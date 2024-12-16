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

//-- layout(std140, binding = 2) uniform CommonUniformsBlock2
//-- {
EnvmapGPU envmap;
//-- };

/*-- layout(location = 0) in --*/ vec2 position;

___out vec3 world_pos;

uniform mat4 projectionView;
uniform mat4 transform;
uniform int SelectedAxis;
uniform int SelectedFace;

const int PX = 0;
const int NX = 1;
const int PY = 2;
const int NY = 3;
const int PZ = 4;
const int NZ = 5;

// in [-1, 1]^3, endpoints included
vec3 unproject2world(const vec3 normalized_coords, const int face){
    // in [-1, 1]^3, endpoints included
    const ivec4 res = envmap.frustum_voxel_res[face];
    const vec4 proj = envmap.frustum_proj[face];

    const float fx = proj.x;
    const float fy = proj.y;
    const float k1 = proj.z;
    const float k2 = proj.w;

    const float z = -k2 / (normalized_coords.z + k1);
    const float x = -normalized_coords.x * z / fx;
    const float y = -normalized_coords.y * z / fy;

    vec3 scene_coords = envmap.center;
    switch(face){
        case PX: // positive X
            scene_coords += vec3(-z, y, x);
            break;
        case NX: // negative X
            scene_coords += vec3(z, y, x);
            break;
        case PY: // positive Y
            scene_coords += vec3(y, -z, x);
            break;
        case NY: // negative Y
            scene_coords += vec3(y, z, x);
            break;
        case PZ: // positive Z
            scene_coords += vec3(x, y, -z);
            break;
        case NZ: // negative Z
            scene_coords += vec3(x, y, z);
            break;
        default:
            break;
    }
    return scene_coords;
}


void main(void){

    vec3 normalized_pos = vec3(transform * vec4(position, 0.0f, 1.0f));
    world_pos = vec3(unproject2world(normalized_pos, SelectedFace));
	gl_Position = projectionView * vec4(world_pos, 1.0f);

}
