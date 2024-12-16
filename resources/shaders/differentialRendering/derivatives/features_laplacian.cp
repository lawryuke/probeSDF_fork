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
//-- #extension GL_NV_shader_atomic_fp16_vector : enable

#include "../../common/GPUCommonTypes.h"
#include "../../common/SparseGridCommon.h"
#include "../../common/SceneUniforms.h"

//-- layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

uniform int Band;


int getBlockIndex(const ivec3 globalCoords){
    if(all(greaterThanEqual(globalCoords, ivec3(0))) && all(lessThan(globalCoords, divUp(svo.voxels_per_side, 16)))){
        const int coarseAtlasCoords = texelFetch(isampler3D(svo.blockDescriptorLevel[0].occupancy.tex), globalCoords, 0).x;
        if(coarseAtlasCoords >= 0){
            return wind3D(unpackivec3(coarseAtlasCoords), svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);
        }
    }
    return -1;
}

shared int sharedBlockIndices[4];

// x (y, z) | y (z, x) | z (x,y)

const ivec3 offsets[3][4] = {
{
        ivec3(0, +1, 0),
        ivec3(0, -1, 0),
        ivec3(0, 0, +1),
        ivec3(0, 0, -1)
},
{
        ivec3(0, 0, +1),
        ivec3(0, 0, -1),
        ivec3(+1, 0, 0),
        ivec3(-1, 0, 0)
},
{
        ivec3(+1, 0, 0),
        ivec3(-1, 0, 0),
        ivec3(0, +1, 0),
        ivec3(0, -1, 0)
}
};

vec4 readFeature(const int num_blocks, const int axis, const int block_id, const ivec2 local_coords){
    const int index = (num_blocks * axis + block_id) * 256 + wind2D(local_coords / 4, 4) * 16 + wind2D(local_coords % 4, 4);
    return ArrayLoad(vec4, svo.features.features[Band], index, vec4(0.0f));
}

vec4 rel_diff(const vec4 a, const vec4 b){
    return (a - b) / (max(abs(a), abs(b)) + 0.001f);
}

void main(void){
    const int num_blocks = svo.blockDescriptorLevel[1].capacity;
    const int block_id = int(gl_WorkGroupID.x) % num_blocks;
    const int axis = int(gl_WorkGroupID.x) / num_blocks;

    const BlockDescriptor blockDescriptor = fetchBlockDescriptor(1, block_id);
    if(blockDescriptor.allocated != ALLOCATED){
        return;
    }

    if(gl_LocalInvocationIndex < 4){
        sharedBlockIndices[gl_LocalInvocationIndex] = getBlockIndex(blockDescriptor.globalCoords + offsets[axis][gl_LocalInvocationIndex]);
    }

    barrier();

    const int neighbor_block_ids[4] = {
            gl_LocalInvocationID.x == 15 ? sharedBlockIndices[0] : block_id,
            gl_LocalInvocationID.x ==  0 ? sharedBlockIndices[1] : block_id,
            gl_LocalInvocationID.y == 15 ? sharedBlockIndices[2] : block_id,
            gl_LocalInvocationID.y ==  0 ? sharedBlockIndices[3] : block_id,
    };

    const ivec2 center = ivec2(gl_LocalInvocationID);
    const ivec2 center_p = ivec2((gl_LocalInvocationID + 1u) & 15u);
    const ivec2 center_n = ivec2((gl_LocalInvocationID - 1u) & 15u);

    const vec4 f_c = readFeature(num_blocks, axis, block_id, center);



    vec4 average = vec4(0.0f);
    int count = 0;

    if(neighbor_block_ids[0] >= 0){
        const vec4 f_px = readFeature(num_blocks, axis, neighbor_block_ids[0], ivec2(center_p.x, center.y));
        average += f_px;
        count++;
    }
    if(neighbor_block_ids[1] >= 0){
        const vec4 f_nx = readFeature(num_blocks, axis, neighbor_block_ids[1], ivec2(center_n.x, center.y));
        average += f_nx;
        count++;
    }
    if(neighbor_block_ids[2] >= 0){
        const vec4 f_py = readFeature(num_blocks, axis, neighbor_block_ids[2], ivec2(center.x, center_p.y));
        average += f_py;
        count++;
    }
    if(neighbor_block_ids[3] >= 0){
        const vec4 f_ny = readFeature(num_blocks, axis, neighbor_block_ids[3], ivec2(center.x, center_n.y));
        average += f_ny;
        count++;
    }

    vec4 grad = vec4(0.0f);
    if(count > 0){
        grad = rel_diff(f_c, average / float(count));
        grad *= sceneUniforms.hyperparameters.FeaturesLaplacianReg / sceneUniforms.hyperparameters.InvCamsInBatch;
    }

    const int index = wind2D(center / 4, 4) * 16 + wind2D(center % 4, 4);

    ((f16vec4*)svo.features.features_grads[Band].ptr)[(num_blocks * axis + block_id) * 256 + index] += f16vec4(grad);

}