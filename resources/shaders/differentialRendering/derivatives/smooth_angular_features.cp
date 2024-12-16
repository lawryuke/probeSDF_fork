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
//-- #extension GL_KHR_shader_subgroup_arithmetic : enable
//-- #extension GL_KHR_shader_subgroup_vote : enable
//-- #extension GL_KHR_shader_subgroup_ballot : enable
//-- #extension GL_KHR_shader_subgroup_clustered : enable
//-- #extension GL_NV_gpu_shader_fp64 : 				enable
//-- #extension GL_NV_shader_atomic_float64 : 		enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../../common/GPUCommonTypes.h"
#include "../../common/SceneUniforms.h"
#include "../../common/SparseGridCommon.h"

//-- layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

uniform int Band;

void main(){
    const int AngularFeaturesSHCoeffs = svo.AngularFeaturesSHCoeffs;

    const int index = int(gl_GlobalInvocationID.x);
    const int num_blocks = svo.blockDescriptorLevel[1].capacity;
    const int block_id = index / (AngularFeaturesSHCoeffs*8);
    const int local_index = index % (AngularFeaturesSHCoeffs*8);

    if(block_id >= num_blocks){
        return;
    }

    BlockDescriptor desc = fetchBlockDescriptor(1, block_id);
    if(desc.allocated == NOT_ALLOCATED){
        return;
    }

    const vec4 data = ArrayLoad(f16vec4, svo.angular_features.features16f[Band], index, f16vec4(0.0f));
    const vec4 centerValue = subgroupClusteredAdd(data, 8) / 8.0f;

    isampler3D coarseOccupancy = isampler3D(svo.blockDescriptorLevel[0].occupancy.tex);

    const ivec3 offsets[6] = {
            ivec3(+1, 0, 0),
            ivec3(-1, 0, 0),
            ivec3( 0, +1, 0),
            ivec3( 0, -1, 0),
            ivec3( 0, 0, +1),
            ivec3( 0, 0, -1)
    };

    float count = 1.0f;
    vec4 avgData = data;
    for(int i=0; i<6; i++){
        bool ok = isWithinVolumeBounds(desc.globalCoords + offsets[i], divUp(svo.voxels_per_side, 16));
        if(!ok)continue;

        const int atlasCoords = texelFetch(coarseOccupancy, desc.globalCoords + offsets[i], 0).x;
        if(atlasCoords < 0)continue;

        const int neighbor_block_id = wind3D(unpackivec3(atlasCoords), svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);
        const int neighbor_index = neighbor_block_id * (AngularFeaturesSHCoeffs*8) + local_index;
        avgData += ArrayLoad(f16vec4, svo.angular_features.features16f[Band], neighbor_index, f16vec4(0.0f));
        count += 1.0f;
    }
    avgData /= count;

    const float wAvg = 1.0f;
    const float wCenter = 1.0f;
    avgData = (wAvg * avgData + wCenter * centerValue) / float(wAvg + wCenter);

    vec4 grad = ArrayLoad(f16vec4, svo.angular_features.features_grads[Band], index, f16vec4(0.0f));
    grad += (data - avgData) * 2.0f * sceneUniforms.hyperparameters.AngularFeaturesSpatialSmoothness / sceneUniforms.hyperparameters.InvCamsInBatch;
    ArrayStore(f16vec4, svo.angular_features.features_grads[Band], index, f16vec4(grad));

}
