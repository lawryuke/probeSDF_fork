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
//-- #extension GL_NV_shader_thread_group : require
//-- #extension GL_KHR_shader_subgroup_shuffle_relative : enable
//-- #extension GL_NV_shader_atomic_fp16_vector : enable
//-- #extension GL_ARB_shader_clock : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable
//-- #extension GL_KHR_shader_subgroup_clustered : enable
//-- #extension GL_KHR_shader_subgroup_arithmetic : enable
//-- #extension GL_NV_shader_atomic_float : 		enable
//-- #extension GL_NV_shader_subgroup_partitioned : enable
//-- #extension GL_KHR_shader_subgroup_ballot : enable
//-- #extension GL_KHR_shader_subgroup_vote : enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/GPUCommonTypes.h"

//-- layout(std140, binding = 2) uniform CommonUniformsBlock2
//-- {
EnvmapGPU envmap;
//-- };

___out vec4 out_Color;

___in vec3 world_pos;

uniform int PlaneCutMode;
uniform int PlaneCutType;
uniform ivec2 mousePos;
uniform int SelectedAxis;
uniform int SelectedFace;
uniform int SelectedSHCoeff;
uniform int LerpedValues;
uniform float PlaneCutOffset;
uniform vec3 camCenter;

#include "../common/SceneUniforms.h"

// PlaneCutType
const int VALUES = 0;
const int ADAM = 1;
const int ADAM_G1 = 2;
const int ADAM_G2 = 3;
const int GRADIENTS = 4;
const int VISIBILITY = 5;

// PlaneCutMode
const int TSDFS = 0;
const int FEATURES = 1;
const int PREDICTIONS = 2;
const int PREDICTIONS_GRADS = 3;
const int ANGULAR_FEATURES = 4;

/*-- layout(origin_upper_left, pixel_center_integer) in --*/ vec4 gl_FragCoord;
//-- layout(binding = 0, std430) restrict writeonly buffer Block{
vec4 mouseData;
//-- };

const int PX = 0;
const int NX = 1;
const int PY = 2;
const int NY = 3;
const int PZ = 4;
const int NZ = 5;

vec3 project2ndc(vec3 C, const int face) {
    C -= envmap.center;

    switch (face) {
        case PX: // positive X
            C = vec3(C.z, C.y, -C.x);
            break;
        case NX: // negative X
            C = vec3(C.z, C.y, C.x);
            break;
        case PY: // positive Y
            C = vec3(C.z, C.x, -C.y);
            break;
        case NY: // negative Y
            C = vec3(C.z, C.x, C.y);
            break;
        case PZ: // positive Z
            C = vec3(C.x, C.y, -C.z);
            break;
        case NZ: // negative Z
            C = vec3(C.x, C.y, C.z);
            break;
        default:
            break;
    }

    const ivec4 res = envmap.frustum_voxel_res[face];
    const vec4 proj = envmap.frustum_proj[face];

    const float fx = proj.x;
    const float fy = proj.y;
    const float k1 = proj.z;
    const float k2 = proj.w;

    const float x = C.x, y = C.y, z = C.z;

    // in [-1, 1]^3, endpoints included
    const float ndc_z = -(k1 * z + k2) / z;
    const float ndc_y = -y * fy / z;
    const float ndc_x = -x * fx / z;

    return clamp(vec3(ndc_x, ndc_y, ndc_z), vec3(-1), vec3(+1));
}

void main(void) {
    out_Color = vec4(0);

    vec3 ndc = project2ndc(world_pos, SelectedFace);
    ndc[SelectedAxis] = PlaneCutOffset;
    ndc = ndc * 0.5f + 0.5f;

    const ivec4 frustum_voxel_res = envmap.frustum_voxel_res[SelectedFace];
    const uvec3 cell_coord_s0 = uvec3(clamp(
            ivec3(0.5f + ndc * vec3(frustum_voxel_res - 1)),
            ivec3(0),
            ivec3(frustum_voxel_res) - 1));

    const ivec4 res = envmap.frustum_voxel_res[SelectedFace];

    const uvec3 cell_coord_s2 = cell_coord_s0 >> 2u;
    const uvec3 cell_coord_s4 = cell_coord_s0 >> 4u;
    const uvec3 cell_coord_s6 = cell_coord_s0 >> 6u;

    const ivec4 coarserRes = envmap.frustum_coarser_res[SelectedFace];
    const ivec4 coarseRes = envmap.frustum_coarse_res[SelectedFace];
    const int num_s6 = coarserRes.x * coarserRes.y * coarserRes.z;
    const int num_s4 = envmap.num_occupancy_tiles;
    const int num_s2 = envmap.num_voxel_tiles;
    const int num_s0 = envmap.num_voxel_tiles * 64;

    const uint idx_s6 = cell_coord_s6.x +
                        cell_coord_s6.y * coarserRes.x +
                        cell_coord_s6.z * coarserRes.x * coarserRes.y;

    const uint64_t mask_s4 = ArrayLoad(uint64_t, envmap.coarse_occupancy_masks[SelectedFace], int(idx_s6), 0);
    const uint suffix_s4 = wind3D(cell_coord_s4 & 3u, 4u);
    if (!checkMask(mask_s4, suffix_s4)) {
        ___discard;
        return;
    }

    const int idx_s4 = ArrayLoad(int, envmap.coarse_occupancy[SelectedFace], int(idx_s6 << 6 | suffix_s4), -1);
    const uint64_t mask_s2 = ArrayLoad(uint64_t, envmap.fine_occupancy_masks, idx_s4, 0);
    const uint suffix_s2 = wind3D(cell_coord_s2 & 3u, 4u);
    if (!checkMask(mask_s2, suffix_s2)) {
        ___discard;
        return;
    }

    const int idx_s2 = ArrayLoad(int, envmap.fine_occupancy, int(idx_s4 << 6 | suffix_s2), -1);
    const uint64_t mask_s0 = ArrayLoad(uint64_t, envmap.voxel_masks, idx_s2, 0);
    const uint suffix_s0 = wind3D(cell_coord_s0 & 3u, 4u);
    if (!checkMask(mask_s0, suffix_s0)) {
        ___discard;
        return;
    }

    const int idx_s0 = int(idx_s2 << 6 | suffix_s0);

//    const ivec4 occupancy_tile = ArrayLoad(i16vec4, envmap.occupancy_tiles, idx_s4, i16vec4(-1));
//    const vec3 r = vec3(envmap.frustum_coarse_res[SelectedFace]);
//    out_Color = vec4(vec3(occupancy_tile.x, occupancy_tile.y, occupancy_tile.z) / r, occupancy_tile.w / 5.0f);
//    if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(occupancy_tile);

//    const vec3 r = vec3(envmap.frustum_voxel_res[SelectedFace]);
//    const ivec4 voxel_tile = ArrayLoad(i16vec4, envmap.voxel_tiles, idx_s2, i16vec4(-1));
//    out_Color = vec4(vec3(uvec3(voxel_tile)*4u + cell_coord_s0 % 4u) / r, voxel_tile.w / 5.0f);
//    if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(voxel_tile);
//    return;

//    out_Color = vec4((idx_s0%64) / 64.0f, (idx_s2%64)/64.0f, (idx_s4%64) / 64.0f, idx_s6 / float(num_s6));
//    if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(idx_s0%64, idx_s2%64, idx_s4%64, idx_s6);
//    return;

    if (PlaneCutType == VISIBILITY) {
        const bool visible = (ArrayLoad(int, envmap.visibility, (idx_s2/32), 0) & (1 << (idx_s2%32))) != 0;
        out_Color = vec4(float(visible), 0, float(!visible), 1);
        if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        return;
    }

    if (PlaneCutMode == TSDFS) {
        switch (PlaneCutType) {
            case VALUES: {
                float f;
                if(LerpedValues > 0){
                    f = ArrayLoad(float16_t, envmap.convolved_tsdfs, idx_s0, float16_t(0));
                }else{
                    f = ArrayLoad(float16_t, envmap.tsdfs, idx_s0, float16_t(0));
                }
                if (mousePos == ivec2(gl_FragCoord)) mouseData = vec4(f, 0, 0, 0);
                out_Color = vec4(hsv2rgb(vec3(f*0.5+0.5, 1, 1)), 1);
            }
                break;
            case ADAM: {
                const float g1 = ArrayLoad(float16_t, envmap.tsdfs_adam_g1, idx_s0, float16_t(0));
                const float g2 = ArrayLoad(float16_t, envmap.tsdfs_adam_g2, idx_s0, float16_t(0));
                const float f = g1 / (g2 + float(1.0E-6f));
                out_Color = vec4(max(f, 0.0f), 0, max(-f, 0.0f), 1);
                if (mousePos == ivec2(gl_FragCoord)) mouseData = vec4(f, 0, 0, 0);
            }
                break;
            case ADAM_G1: {
                const float g1 = ArrayLoad(float16_t, envmap.tsdfs_adam_g1, idx_s0, float16_t(0));
                out_Color = vec4(max(g1, 0.0f), 0, max(-g1, 0.0f), 1);
                if (mousePos == ivec2(gl_FragCoord)) mouseData = vec4(g1, 0, 0, 0);
            }
                break;
            case ADAM_G2: {
                const float g2 = ArrayLoad(float16_t, envmap.tsdfs_adam_g2, idx_s0, float16_t(0));
                out_Color = vec4(g2, 0, 0, 1);
                if (mousePos == ivec2(gl_FragCoord)) mouseData = vec4(g2, 0, 0, 0);
            }
                break;
            case GRADIENTS: {
                float f;
                if(LerpedValues > 0){
                    f = ArrayLoad(float16_t, envmap.convolved_tsdfs_grads, idx_s0, float16_t(0));
                }else{
                    f = ArrayLoad(float16_t, envmap.tsdfs_grads, idx_s0, float16_t(0));
                }
                out_Color = vec4(f, 0, -f, 1);
                if (mousePos == ivec2(gl_FragCoord)) mouseData = vec4(f, 0, 0, 0);
            }
                break;
        }
    } else if (PlaneCutMode == FEATURES) {
        switch (PlaneCutType) {
            case VALUES: {
                if(LerpedValues > 0){
                    out_Color = ArrayLoad(f16vec4, envmap.convolved_features, idx_s0, f16vec4(0));
                }else{
                    out_Color = ArrayLoad(f16vec4, envmap.features, idx_s0, f16vec4(0));
                }
                if (mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
            }
                break;
            case ADAM: {
                const vec4 g1 = ArrayLoad(f16vec4, envmap.features_adam_g1, idx_s0, f16vec4(0));
                const vec4 g2 = ArrayLoad(f16vec4, envmap.features_adam_g2, idx_s0, f16vec4(0));
                out_Color = g1 / (g2 + vec4(1.0E-6f));
                if (mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
            }
                break;
            case ADAM_G1: {
                out_Color = ArrayLoad(f16vec4, envmap.features_adam_g1, idx_s0, f16vec4(0));
                if (mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
            }
                break;
            case ADAM_G2: {
                out_Color = ArrayLoad(f16vec4, envmap.features_adam_g2, idx_s0, f16vec4(0));
                if (mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
            }
                break;
            case GRADIENTS: {
                if(LerpedValues > 0){
                    out_Color = ArrayLoad(f16vec4, envmap.convolved_features_grads, idx_s0, f16vec4(0));
                }else{
                    out_Color = ArrayLoad(f16vec4, envmap.features_grads, idx_s0, f16vec4(0));
                }
                if (mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
            }
                break;
        }
        out_Color = abs(out_Color);

    }else if(PlaneCutMode == PREDICTIONS){
        out_Color = ArrayLoad(f16vec4, envmap.predictions, idx_s0, f16vec4(0)).yzwx;
        if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        out_Color = abs(out_Color);
    }else if(PlaneCutMode == PREDICTIONS_GRADS){
        out_Color = ArrayLoad(f16vec4, envmap.predictions_grads, idx_s0, f16vec4(0)).yzwx;
        if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
        out_Color = abs(out_Color);
    }else if (PlaneCutMode == ANGULAR_FEATURES) {
        const int SH_Order = envmap.SH_Order;

        const uint corner = wind3D((cell_coord_s0%16u) / 8u, 2u);

        vec4 data = vec4(0.0f);
        if (PlaneCutType == VALUES) {
            if(SelectedSHCoeff == -1){
                const vec3 V = normalize(world_pos - camCenter);
                const float x=V.x, y=V.y, z=V.z;

                if (LerpedValues > 0) {
                    sampler3D packedFeatures = sampler3D(envmap.angular_features_tex.tex);

                    vec3 fetchCoords = vec3(unwind2D(idx_s4, envmap.packed_angular_features_half_dims), 0) * 2.0f;
                    fetchCoords += (vec3(cell_coord_s0 % 16u) + 0.5f) / 16.0f + 0.5f;
                    fetchCoords /= vec3(envmap.packed_angular_features_half_dims * 2,
                                        envmap.packed_angular_features_half_dims * 2, 2*SH_Order*SH_Order);
                    const float offset = 2.0f / (2*SH_Order*SH_Order);
                    data = textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*0), 0);
                    if(SH_Order >= 2){
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*1), 0) * x;
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*2), 0) * y;
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*3), 0) * z;
                    }
                    if(SH_Order >= 3){
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*4), 0) * (x*y);
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*5), 0) * (y*z);
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*6), 0) * (3.0f*z*z - 1.0f);
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*7), 0) * (x*z);
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*8), 0) * (x*x-y*y);
                    }
                    if(SH_Order >= 4){
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset* 9), 0) * y * (3.0f * x*x - y*y);
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*10), 0) * (x*y*z);
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*11), 0) * y * (5.0f*z*z - 1.0f);
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*12), 0) * z * (5.0f*z*z - 3.0f);
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*13), 0) * x * (5.0f*z*z - 1.0f);
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*14), 0) * z * (x*x - y*y);
                        data += textureLod(packedFeatures, fetchCoords+vec3(0,0,offset*15), 0) * x * (x*x - 3.0f*y*y);
                    }

                }else{
                    const int sh_coeff_idx = int((idx_s4 * SH_Order * SH_Order) * 8 + corner);

                    data = vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 0*8), f16vec4(0)));
                    if(SH_Order >= 2){
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 1*8), f16vec4(0))) * x;
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 2*8), f16vec4(0))) * y;
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 3*8), f16vec4(0))) * z;
                    }
                    if(SH_Order >= 3){
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 4*8), f16vec4(0))) * (x*y);
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 5*8), f16vec4(0))) * (y*z);
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 6*8), f16vec4(0))) * (3.0f*z*z - 1.0f);
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 7*8), f16vec4(0))) * (x*z);
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 8*8), f16vec4(0))) * (x*x-y*y);
                    }
                    if(SH_Order >= 4){
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx +  9*8), f16vec4(0))) * y * (3.0f * x*x - y*y);
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 10*8), f16vec4(0))) * (x*y*z);
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 11*8), f16vec4(0))) * y * (5.0f*z*z - 1.0f);
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 12*8), f16vec4(0))) * z * (5.0f*z*z - 3.0f);
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 13*8), f16vec4(0))) * x * (5.0f*z*z - 1.0f);
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 14*8), f16vec4(0))) * z * (x*x - y*y);
                        data += vec4(ArrayLoad(f16vec4, envmap.angular_features, (sh_coeff_idx + 15*8), f16vec4(0))) * x * (x*x - 3.0f*y*y);
                    }
                }
            }else{
                if (LerpedValues > 0) {
                    sampler3D packedFeatures = sampler3D(envmap.angular_features_tex.tex);

                    vec3 fetchCoords =
                            vec3(unwind2D(idx_s4, envmap.packed_angular_features_half_dims), SelectedSHCoeff) * 2.0f;
                    fetchCoords += (vec3(cell_coord_s0 % 16u) + 0.5f) / 16.0f + 0.5f;
                    fetchCoords /= vec3(envmap.packed_angular_features_half_dims * 2,
                                        envmap.packed_angular_features_half_dims * 2, 2*SH_Order*SH_Order);
                    data = textureLod(packedFeatures, fetchCoords, 0);
                } else {
                    const int sh_coeff_idx = int((idx_s4 * SH_Order * SH_Order + SelectedSHCoeff) * 8 + corner);
                    data = ArrayLoad(f16vec4, envmap.angular_features, sh_coeff_idx, f16vec4(0));

                }
            }
        } else if (PlaneCutType == GRADIENTS) {
//            if (envmap.angular_features_grads.ptr != 0) {
//                const int sh_coeff_idx = int((idx_s4 * SH_Order * SH_Order + max(SelectedSHCoeff, 0)) * 8 + corner);
//                data = ArrayLoad(f16vec4, envmap.angular_features_grads, sh_coeff_idx, f16vec4(0));
//            }
            if (envmap.angular_features_averaged_grads.ptr != 0) {
                const int sh_coeff_idx = int((idx_s4 * SH_Order * SH_Order + max(SelectedSHCoeff, 0)) * 8 + corner);
                data = ArrayLoad(f16vec4, envmap.angular_features_averaged_grads, sh_coeff_idx, f16vec4(0));
            }
        } else {
            if (envmap.angular_features_adam_g1.ptr != 0 &&
                envmap.angular_features_adam_g2.ptr != 0) {
                const int sh_coeff_idx = int((idx_s4 * SH_Order * SH_Order + max(SelectedSHCoeff, 0)) * 8 + corner);
                const vec4 g1 = ArrayLoad(f16vec4, envmap.angular_features_adam_g1, sh_coeff_idx, f16vec4(0));
                const vec4 g2 = ArrayLoad(f16vec4, envmap.angular_features_adam_g2, sh_coeff_idx, f16vec4(0));

                if (PlaneCutType == ADAM) {
                    data = g1 / (g2 + vec4(1.0E-6));
                } else if (PlaneCutType == ADAM_G2) {
                    data = g2;
                } else {
                    data = g1;
                }
            }
        }

        if (mousePos == ivec2(gl_FragCoord)) mouseData = data;
        out_Color = abs(data);
    }

    if (any(isnan(out_Color)) || any(isinf(out_Color))) {
        out_Color = vec4(0, 1, 1, 1);
    }

//	out_Color = abs(out_Color);

}



