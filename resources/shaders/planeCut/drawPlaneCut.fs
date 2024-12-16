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

___in vec2 tex_coords;
___out vec4 out_Color;

___in vec3 world_pos;
___flat ___in float flat_pos;

uniform int PlaneCutMode;
uniform int PlaneCutRasterMode;
uniform int PlaneCutType;
uniform ivec2 mousePos;
uniform int ConvolvedValues;
uniform int FeatureBand;
uniform int SelectedAxis;
uniform int SelectedSHCoeff;

#include "../common/SceneUniforms.h"
#include "../common/sampling3D.h"

// PlaneCutType
const int VALUES = 0;
const int ADAM = 1;
const int ADAM_G1 = 2;
const int ADAM_G2 = 3;
const int GRADIENTS = 4;
const int VISIBILITY = 5;

// PlaneCutMode
const int TSDF = 0;
const int NORMAL = 1;
const int PREDICTED_COLOR = 2;
const int FEATURES = 3;
const int ANGULAR_FEATURES = 4;

/*-- layout(origin_upper_left, pixel_center_integer) in --*/ vec4 gl_FragCoord;
//-- layout(binding = 0, std430) restrict writeonly buffer Block{
	vec4 mouseData;
//-- };

float sigmoid(float x){
    const bool big = x >= 10.0f;
    const float e = exp(x);
    float res = e / (1.0f + e);
    if(big) res = 1.0f;
    return res;
}

vec4 sigmoidXYZ(vec4 v){
    return vec4(sigmoid(v.x), sigmoid(v.y), sigmoid(v.z), v.w);
}

bool isInsideGrid2(vec3 world_pos, ___out bool inoutFlag, ___out int level){
    bool insideGrid = false;
    const ivec3 grid_coord = ivec3(floor(toGridCoord(world_pos)));
    level = 0;
    if(all(greaterThanEqual(grid_coord, ivec3(0))) && all(lessThan(grid_coord, svo.voxels_per_side))){
        isampler3D coarseOccupancy = isampler3D(svo.blockDescriptorLevel[0].occupancy.tex);
        int atlasCoords = texelFetch(coarseOccupancy, grid_coord >> 4, 0).x;
        if(atlasCoords >= 0){
            level = 1;
            isampler3D fineOccupancy = isampler3D(svo.blockDescriptorLevel[1].occupancy.tex);
            const ivec3 c0 = (unpackivec3(atlasCoords) << 2) | ((grid_coord >> 2) & 3);
            atlasCoords = texelFetch(fineOccupancy, c0, 0).x;
            if(atlasCoords >= 0){
                level = 2;
                const ivec3 fineCoords = (unpackivec3(atlasCoords) << 2) | (grid_coord & 3);
                const uint64_t mask = fetchCompressedOccupancy(2, fineCoords >> 2);
                insideGrid = checkMask(mask, fineCoords & 3);

                inoutFlag = checkMask(fetchInOutFlags(2, fineCoords >> 2), fineCoords & 3);
            }else{
                inoutFlag = checkMask(fetchInOutFlags(1, c0 >> 2), c0 & 3);
            }
        }else{
            inoutFlag = checkMask(fetchInOutFlags(0, grid_coord >> 6), (grid_coord >> 4) & 3);
        }
    }

    return insideGrid;
}

void main(void){
	out_Color = vec4(0);

    vec3 ws = vec3(world_pos);
    if(SelectedAxis == 0){
        ws.x = flat_pos;
    }else if(SelectedAxis == 1){
        ws.y = flat_pos;
    }else{
        ws.z = flat_pos;
    }

	const vec3 grid_pos = toGridCoord(ws);

    if((PlaneCutMode != FEATURES && PlaneCutMode != ANGULAR_FEATURES) || PlaneCutType == VISIBILITY){

        bool inoutFlag;
        int level;
        bool insideGrid = isInsideGrid2(ws, inoutFlag, level);
        if(!insideGrid){

            if(level == 0){
                out_Color = vec4(vec3(0), 0.5f);
            }else if(level == 1){
                out_Color = vec4(vec3(0.5f), 0.5f);
            }else if(level == 2){
                out_Color = vec4(vec3(0.85f), 0.5f);
            }
        return;
            ___discard;
        }

        const ivec3 atlasCoords = getNearestAtlasCoord(ws);

        if(atlasCoords.x == -1){
            out_Color = vec4(1, 0, 1, 1);
            return;
        }

        const int voxel_id = wind3D(atlasCoords/4, svo.blockDescriptorLevel[2].compressedOccupancyTextureSide) * 64 + wind3D(atlasCoords % 4, 4);

        if(PlaneCutType == VALUES){

            float tsdf = 0.0f;
            float multiplier = 1.0f;
            if(PlaneCutMode == TSDF){
                sampler3D tex = sampler3D(ConvolvedValues > 0 ? svo.convolved_tsdf.tex : svo.tsdf.tex);
                tsdf = texelFetch(tex, atlasCoords, 0).x;
                out_Color = vec4(tsdf, 0, 0, 1);
            }else if(PlaneCutMode == NORMAL){
                sampler3D tex = sampler3D(svo.normals.tex);
                vec3 N = vec3(texelFetch(tex, atlasCoords, 0));
                out_Color = vec4(N * 0.5f + 0.5f, 0);
            }else if(PlaneCutMode == PREDICTED_COLOR){
                sampler3D tex = sampler3D(ConvolvedValues > 0 ? svo.convolved_voxels_colors.tex : svo.voxels_colors.tex);
                vec4 Q = texelFetch(tex, atlasCoords, 0);
                out_Color = vec4(Q.y, Q.z, Q.w, Q.x);
            }

            if(mousePos == ivec2(gl_FragCoord)){
                mouseData = out_Color;
            }

            if(PlaneCutMode == TSDF){
                out_Color = vec4(hsv2rgb(vec3(tsdf*0.5+0.5, 1, 1)), 1);
            }

            out_Color *= multiplier;

        }else if(PlaneCutType == ADAM || PlaneCutType == ADAM_G1 || PlaneCutType == ADAM_G2 || PlaneCutType == GRADIENTS){

            uint64_t tex_g1 = 0;
            uint64_t tex_g2 = 0;
            uint64_t tex_grad = 0;
            if(PlaneCutMode == TSDF){
                tex_grad = ConvolvedValues > 0 ? svo.convolved_tsdf_grads.tex : svo.tsdf_grads.tex;
                tex_g1 = svo.adam_g1.tex;
                tex_g2 = svo.adam_g2.tex;
            }else if(PlaneCutMode == NORMAL){
                tex_grad = svo.normals_grads.tex;
            }

            vec4 data = vec4(0.0f);
            if(PlaneCutMode == PREDICTED_COLOR && PlaneCutType == GRADIENTS){
                data = ArrayLoad(f16vec4, svo.voxels_colors_grads_linear, voxel_id, f16vec4(0.0f));
            }else{
                if(PlaneCutType == GRADIENTS){
                    data = texelFetch(sampler3D(tex_grad), atlasCoords, 0);
                }else{
                    const vec4 g1 = texelFetch(sampler3D(tex_g1), atlasCoords, 0);
                    const vec4 g2 = texelFetch(sampler3D(tex_g2), atlasCoords, 0);

                    if(PlaneCutType == ADAM) {
                        data = g1 * inversesqrt(g2 * g2 + adam_epsilon);
                    }else if(PlaneCutType == ADAM_G2){
                        data = g2;
                    }else{
                        data = g1;
                    }
                }
            }

            if(PlaneCutMode == TSDF){
                out_Color = vec4(data.x, 0, -data.x, 1);
            }else if(PlaneCutMode == NORMAL){
                out_Color = abs(vec4(data.x, data.y, data.z, 0));
            }else if(PlaneCutMode == PREDICTED_COLOR){
                out_Color = abs(vec4(data.y, data.z, data.w, data.x));
            }

            if(mousePos == ivec2(gl_FragCoord)){
                mouseData = out_Color;
            }

        }else if(PlaneCutType == VISIBILITY){
            uint vis = ArrayLoad(uint8_t, svo.visibilityCounters, voxel_id, uint8_t(0));
            out_Color = vec4(vis * sceneUniforms.hyperparameters.InvCamsInBatch, 0, 0, 1);

            if(mousePos == ivec2(gl_FragCoord)){
                mouseData = vec4(vis, 0, 0, 0);
            }

        }
    }else if(PlaneCutMode == FEATURES){
        const int numBlockDescriptors = svo.blockDescriptorLevel[1].capacity;
        const int block_id = getNearestCoarseBlockIndex(ws);

        vec3 p = toGridCoord(ws) - vec3(0.5f);
        const ivec3 voxel_p = ivec3(round(p));

        vec4 data = vec4(0.0f);

        if(block_id < 0) {
            ___discard;
        }

        const ivec3 lims = (svo.voxels_per_side + 15) / 16 - 1;
        const ivec3 coarseCoords = voxel_p / 16;

        int coarse_block_id = texelFetch(isampler3D(svo.blockDescriptorLevel[0].occupancy.tex), coarseCoords, 0).x;

        const int S = svo.blockDescriptorLevel[1].compressedOccupancyTextureSide;
        coarse_block_id = wind3D(unpackivec3(coarse_block_id), S);

        // x (y, z) | y (z, x) | z (x,y)

        const ivec3 gCoord = voxel_p % 16;
        ivec3 local_indices;
        local_indices.x = wind2D(gCoord.yz / 4, 4) * 16 + wind2D(gCoord.yz % 4, 4);
        local_indices.y = wind2D(gCoord.zx / 4, 4) * 16 + wind2D(gCoord.zx % 4, 4);
        local_indices.z = wind2D(gCoord.xy / 4, 4) * 16 + wind2D(gCoord.xy % 4, 4);

        const ivec3 indices = (numBlockDescriptors * ivec3(0, 1, 2) + coarse_block_id) * 256 + local_indices;

        if (PlaneCutType == VALUES) {
            vec4 f0 = ArrayLoad(vec4, svo.features.features[FeatureBand], indices[0], vec4(0));
            vec4 f1 = ArrayLoad(vec4, svo.features.features[FeatureBand], indices[1], vec4(0));
            vec4 f2 = ArrayLoad(vec4, svo.features.features[FeatureBand], indices[2], vec4(0));
//            data = f0 * f1 * f2;
//            data = ArrayLoad(vec4, svo.features.features[FeatureBand], indices[SelectedAxis], vec4(0));
            data = ArrayLoad(f16vec4, svo.features.features16f[FeatureBand], indices[SelectedAxis], f16vec4(0));
        } else if (PlaneCutType == GRADIENTS) {
            if (svo.features.features_grads[FeatureBand].ptr != 0) {
                data = ArrayLoad(f16vec4, svo.features.features_grads[FeatureBand], indices[SelectedAxis],
                                 f16vec4(0));
            }
        } else {
            if (svo.features.features_adam_g1[FeatureBand].ptr != 0 &&
                svo.features.features_adam_g2[FeatureBand].ptr != 0) {
                const vec4 g1 = ArrayLoad(vec4, svo.features.features_adam_g1[FeatureBand], indices[SelectedAxis],
                                          vec4(0));
                const vec4 g2 = ArrayLoad(vec4, svo.features.features_adam_g2[FeatureBand], indices[SelectedAxis],
                                          vec4(0));

                if (PlaneCutType == ADAM) {
//                    data = g1 * inversesqrt(g2 * g2 + adam_epsilon);
                    const float lr = sceneUniforms.hyperparameters.LearningRate;
                    vec2 beta = sceneUniforms.hyperparameters.BiasCorrections;
                    data = beta.x * g1 * inversesqrt(beta.y * g2 * g2 + adam_epsilon);
                } else if (PlaneCutType == ADAM_G2) {
                    data = g2;
                } else {
                    data = g1;
                }
            }
        }

        out_Color = data;
        if(mousePos == ivec2(gl_FragCoord)){
            mouseData = out_Color;
        }
    }else if(PlaneCutMode == ANGULAR_FEATURES){
        const int numBlockDescriptors = svo.blockDescriptorLevel[1].capacity;
        const int block_id = getNearestCoarseBlockIndex(ws);
        const int AngularFeaturesSHCoeffs = svo.AngularFeaturesSHCoeffs;

        vec3 p = toGridCoord(ws) - vec3(0.5f);
        const ivec3 voxel_p = ivec3(round(p));

        vec4 data = vec4(0.0f);

        if(block_id < 0) {
            ___discard;
        }

        const ivec3 lims = (svo.voxels_per_side + 15) / 16 - 1;
        const ivec3 coarseCoords = voxel_p / 16;

//        int coarse_block_id = block_id; //texelFetch(isampler3D(svo.blockDescriptorLevel[0].occupancy.tex), coarseCoords, 0).x;
//        const int S = svo.blockDescriptorLevel[1].compressedOccupancyTextureSide;
//        coarse_block_id = wind3D(unpackivec3(coarse_block_id), S);

        // x (y, z) | y (z, x) | z (x,y)

        const int sh_coeff_idx = (block_id * AngularFeaturesSHCoeffs + SelectedSHCoeff) * 8 + wind3D((voxel_p % 16) / 8, 2);

        if (PlaneCutType == VALUES) {
            if(ConvolvedValues > 0){
                sampler3D packedFeatures = sampler3D(svo.angular_features.packed_features16f[FeatureBand].tex);
                // it's possible the texture is bigger than expected due to the volumetric loader not reallocating a smaller texture
                const int realW = textureSize(packedFeatures, 0).x / 2;
                const int W = svo.packedAngularFeaturesTexHalfWidth;
                vec3 fetchCoords = vec3(unwind2D(block_id, W), SelectedSHCoeff)*2.0f;
                fetchCoords += (vec3(voxel_p % 16)+0.5f) / 16.0f + 0.5f;
                fetchCoords /= vec3(realW*2, realW*2, 2*AngularFeaturesSHCoeffs);
                data = textureLod(packedFeatures, fetchCoords, 0);
            }else{
                data = ArrayLoad(f16vec4, svo.angular_features.features16f[FeatureBand], sh_coeff_idx, f16vec4(0));
            }
        } else if (PlaneCutType == GRADIENTS) {
            if (svo.angular_features.features_grads[FeatureBand].ptr != 0) {
                data = ArrayLoad(f16vec4, svo.angular_features.features_grads[FeatureBand], sh_coeff_idx, f16vec4(0));
            }
        } else {
            if (svo.angular_features.features_adam_g1[FeatureBand].ptr != 0 &&
                svo.angular_features.features_adam_g2[FeatureBand].ptr != 0) {
                const vec4 g1 = ArrayLoad(vec4, svo.angular_features.features_adam_g1[FeatureBand], sh_coeff_idx,
                                          vec4(0));
                const vec4 g2 = ArrayLoad(vec4, svo.angular_features.features_adam_g2[FeatureBand], sh_coeff_idx,
                                          vec4(0));

                if (PlaneCutType == ADAM) {
//                    data = g1 * inversesqrt(g2 * g2 + adam_epsilon);
                    const float lr = sceneUniforms.hyperparameters.LearningRate;
                    vec2 beta = sceneUniforms.hyperparameters.BiasCorrections;
                    data = beta.x * g1 * inversesqrt(beta.y * g2 * g2 + adam_epsilon);
                } else if (PlaneCutType == ADAM_G2) {
                    data = g2;
                } else {
                    data = g1;
                }
            }
        }

        if(mousePos == ivec2(gl_FragCoord)){
            mouseData = data;
        }
        out_Color = abs(data);
    }

	if(any(isnan(out_Color)) || any(isinf(out_Color))){
		out_Color = vec4(0, 1, 1, 1);
	}

//	out_Color = abs(out_Color);

}



