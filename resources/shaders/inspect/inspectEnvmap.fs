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
//-- #extension GL_NV_shader_atomic_fp16_vector : enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_arithmetic : enable
//-- #extension GL_KHR_shader_subgroup_vote : enable
//-- #extension GL_KHR_shader_subgroup_clustered : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable
//-- #extension GL_NV_shader_subgroup_partitioned : enable
//-- #extension GL_KHR_shader_subgroup_ballot : enable
//-- #extension GL_NV_shader_atomic_float : 		enable

#include "../common/GPUCommonTypes.h"

//-- layout(std140, binding = 2) uniform CommonUniformsBlock2
//-- {
EnvmapGPU envmap;
//-- };


___out vec4 out_Color;

___in vec2 texCoords;

/*-- layout(origin_upper_left, pixel_center_integer) in --*/ vec4 gl_FragCoord;

uniform int face;
uniform int layer;
uniform int shCoeff;
uniform int type;
uniform float multiplier;
uniform ivec2 mousePos;

//-- layout(binding = 0, std430) restrict writeonly buffer Block{
	vec4 mouseData;
//-- };

const int TSDFS = 0;
const int TSDFS_ADAM = 1;
const int TSDFS_ADAM_G1 = 2;
const int TSDFS_ADAM_G2 = 3;
const int TSDFS_GRADS = 4;
const int FEATURES = 5;
const int FEATURES_ADAM = 6;
const int FEATURES_ADAM_G1 = 7;
const int FEATURES_ADAM_G2 = 8;
const int FEATURES_GRADS = 9;
const int PREDICTIONS = 10;
const int PREDICTIONS_GRADS = 11;
const int OCCUPANCY = 12;
const int VISIBILITY = 13;
const int MLP_COEFFS = 14;
const int MLP_COEFFS_ADAM = 15;
const int MLP_COEFFS_ADAM_G1 = 16;
const int MLP_COEFFS_ADAM_G2 = 17;
const int MLP_COEFFS_GRADS = 18;

void main(void){

    if(type >= MLP_COEFFS && type <= MLP_COEFFS_GRADS){
        const ivec2 res = ivec2(3*16+2, 16);
        const ivec2 c = ivec2(clamp(texCoords * vec2(res), ivec2(0), res-1));

        int index = -1;
        if(c.x >= 0 && c.x <= 15 && c.y <= 2){
            // C
            index = 2*16*16 + c.x + c.y*16;
        }else if(c.x >= 17 && c.x <= 32){
            // B
            index = 1*16*16 + (c.x-17) + c.y*16;
        }else if(c.x >= 34 && c.x <= 49){
            // A
            index = 0*16*16 + (c.x-34) + c.y*16;
        }

        if(index < 0)return;
        switch(type) {
            case MLP_COEFFS: {
                const float f = ArrayLoad(float, envmap.mlp_coeffs, index, 0.0f);
                out_Color = vec4(f, 0, -f, 1.0f);
                if (mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
            }
                break;
            case MLP_COEFFS_ADAM: {
                const float g1 = ArrayLoad(float, envmap.mlp_coeffs_adam_g1, index, 0.0f);
                const float g2 = ArrayLoad(float, envmap.mlp_coeffs_adam_g2, index, 0.0f);
                const float g = g1 / (g2 + float(1.0E-6f));
                out_Color = vec4(g, 0, -g, 1.0f);
                if (mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
            }
                break;
            case MLP_COEFFS_ADAM_G1: {
                const float g1 = ArrayLoad(float, envmap.mlp_coeffs_adam_g1, index, 0.0f);
                out_Color = vec4(g1, 0, -g1, 1.0f);
                if (mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
            }
                break;
            case MLP_COEFFS_ADAM_G2: {
                const float g2 = ArrayLoad(float, envmap.mlp_coeffs_adam_g2, index, 0.0f);
                out_Color = vec4(g2, 0, -g2, 1.0f);
                if (mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
            }
                break;
            case MLP_COEFFS_GRADS: {
                const float g = ArrayLoad(float, envmap.mlp_coeffs_grads, index, 0.0f);
                out_Color = vec4(g, 0, -g, 1.0f);
                if (mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
            }
                break;
        }

        return;
    }

    out_Color = vec4(0);

    const ivec4 res = envmap.frustum_voxel_res[face];

    const uvec3 cell_coord_s0 = clamp(
        ivec3(texCoords * vec2(res), layer),
        ivec3(0),
        ivec3(res)-1);
    const uvec3 cell_coord_s2 = cell_coord_s0 >> 2u;
    const uvec3 cell_coord_s4 = cell_coord_s0 >> 4u;
    const uvec3 cell_coord_s6 = cell_coord_s0 >> 6u;

    const ivec4 coarserRes = envmap.frustum_coarser_res[face];
    const ivec4 coarseRes = envmap.frustum_coarse_res[face];
    const int num_s6 = coarserRes.x * coarserRes.y * coarserRes.z;
    const int num_s4 = envmap.num_occupancy_tiles;
    const int num_s2 = envmap.num_voxel_tiles;
    const int num_s0 = envmap.num_voxel_tiles * 64;

    const uint idx_s6 = cell_coord_s6.x +
                        cell_coord_s6.y * coarserRes.x +
                        cell_coord_s6.z * coarserRes.x * coarserRes.y;

    const uint64_t mask_s4 = ArrayLoad(uint64_t, envmap.coarse_occupancy_masks[face], int(idx_s6), 0);
    const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
    if(!checkMask(mask_s4, suffix_s4)){
        if(type == OCCUPANCY){
            out_Color = vec4(idx_s6 / float(num_s6), 0, 0, 0);
            if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(idx_s6, 0, 0, 0);
        }
        return;
    }

    const int idx_s4 = ArrayLoad(int, envmap.coarse_occupancy[face], int(idx_s6 << 6 | suffix_s4), -1);
    const uint64_t mask_s2 = ArrayLoad(uint64_t, envmap.fine_occupancy_masks, idx_s4, 0);
    const uint suffix_s2 =  wind3D(cell_coord_s2 & 3u, 4u);
    if(!checkMask(mask_s2, suffix_s2)){
        if(type == OCCUPANCY){
            out_Color = vec4(0, 0, (idx_s4%64) / 64.0f, idx_s6 / float(num_s6));
            if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(0, 0, idx_s4%64, idx_s6);
        }
        return;
    }

    const int idx_s2 = ArrayLoad(int, envmap.fine_occupancy, int(idx_s4 << 6 | suffix_s2), -1);
    const uint64_t mask_s0 = ArrayLoad(uint64_t, envmap.voxel_masks, idx_s2, 0);
    const uint suffix_s0 =  wind3D(cell_coord_s0 & 3u, 4u);
    if(!checkMask(mask_s0, suffix_s0)){
        if(type == OCCUPANCY){
            out_Color = vec4(0, (idx_s2%64)/64.0f, (idx_s4%64) / 64.0f, idx_s6 / float(num_s6));
            if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(0, idx_s2%64, idx_s4%64, idx_s6);
        }
        return;
    }

    const int idx_s0 = int(idx_s2 << 6 | suffix_s0);

    out_Color = vec4(0, 0, 0, 1);
    switch(type){
        case TSDFS:
        {
            const float f = ArrayLoad(float16_t, envmap.tsdfs, idx_s0, float16_t(0));
            out_Color = vec4(f, 0, -f, 1);
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
        case TSDFS_ADAM:
        {
            const float g1 = ArrayLoad(float16_t, envmap.tsdfs_adam_g1, idx_s0, float16_t(0));
            const float g2 = ArrayLoad(float16_t, envmap.tsdfs_adam_g2, idx_s0, float16_t(0));
            const float f = g1 / (g2 + float(1.0E-6f));
            out_Color = vec4(f, 0, -f, 1);
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
        case TSDFS_ADAM_G1:
        {
            const float g1 = ArrayLoad(float16_t, envmap.tsdfs_adam_g1, idx_s0, float16_t(0));
            out_Color = vec4(g1, 0, -g1, 1);
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
        case TSDFS_ADAM_G2:
        {
            const float g2 = ArrayLoad(float16_t, envmap.tsdfs_adam_g2, idx_s0, float16_t(0));
            out_Color = vec4(g2, 0, -g2, 1);
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
        case TSDFS_GRADS:
        {
            const float f = ArrayLoad(float16_t, envmap.tsdfs_grads, idx_s0, float16_t(0));
            out_Color = vec4(f, 0, -f, 1);
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
        case FEATURES:
        {
            out_Color = ArrayLoad(f16vec4, envmap.features, idx_s0, f16vec4(0));
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
        case FEATURES_ADAM:
        {
            const vec4 g1 = ArrayLoad(f16vec4, envmap.features_adam_g1, idx_s0, f16vec4(0));
            const vec4 g2 = ArrayLoad(f16vec4, envmap.features_adam_g2, idx_s0, f16vec4(0));
            out_Color = g1 / (g2 + vec4(1.0E-6f));
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
        case FEATURES_ADAM_G1:
        {
            out_Color = ArrayLoad(f16vec4, envmap.features_adam_g1, idx_s0, f16vec4(0));
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
        case FEATURES_ADAM_G2:
        {
            out_Color = ArrayLoad(f16vec4, envmap.features_adam_g2, idx_s0, f16vec4(0));
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
        case FEATURES_GRADS:
        {
            out_Color = ArrayLoad(f16vec4, envmap.features_grads, idx_s0, f16vec4(0));
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
        case PREDICTIONS:
        {
            out_Color = ArrayLoad(f16vec4, envmap.predictions, idx_s0, f16vec4(0)).yzwx;
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
        case PREDICTIONS_GRADS:
        {
            out_Color = ArrayLoad(f16vec4, envmap.predictions_grads, idx_s0, f16vec4(0)).yzwx;
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
        case OCCUPANCY:
        {
            out_Color = vec4((idx_s0%64) / 64.0f, (idx_s2%64)/64.0f, (idx_s4%64) / 64.0f, idx_s6 / float(num_s6));
            if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(idx_s0%64, idx_s2%64, idx_s4%64, idx_s6);
        }
            break;
        case VISIBILITY:
        {
            const bool visible = (ArrayLoad(int, envmap.visibility, (idx_s2/32), 0) & (1 << (idx_s2%32))) != 0;
            out_Color = vec4(float(visible), 0, float(!visible), 1);
            if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        }
            break;
	default:
		break;
    }


    out_Color = abs(out_Color);


}
