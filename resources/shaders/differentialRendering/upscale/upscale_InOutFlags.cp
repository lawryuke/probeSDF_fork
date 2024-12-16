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
//-- #extension GL_KHR_shader_subgroup_shuffle : enable
//-- #extension GL_NV_shader_atomic_int64 : enable


#include "../../common/SparseGridCommon.h"
#include "../../common/PrevLOD.h"

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

shared uvec2 shared_inout_mask;

uniform int UpscaleCoarseOccupancy;

void main(void){

    vec3 worldPos = vec3(0.0f);
    if(UpscaleCoarseOccupancy > 0){

        worldPos = toWorldCoord(vec3(ivec3(gl_WorkGroupID) * 64 + ivec3(gl_LocalInvocationID) * 16) + 8.0f);

    }else{
        const int block_id = int(gl_WorkGroupID.x);
        const ivec3 atlasCoords = unwind3D(block_id, svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);
        const ivec3 leafAtlasCoords = (atlasCoords << 2) | ivec3(gl_LocalInvocationID);

        const BlockDescriptor descriptor = fetchBlockDescriptor(1, block_id);
        if(descriptor.allocated == NOT_ALLOCATED){
            return;
        }
        worldPos = toWorldCoord(vec3(descriptor.globalCoords * 16 + ivec3(gl_LocalInvocationID) * 4) + 2.0f);
    }

    bool inoutFlag;
    isInsideGridPrev(worldPos, inoutFlag);

    const uint32_t subgroup_inout_mask = subgroupBallot(inoutFlag).x;

	if(gl_SubgroupInvocationID == 0){
        shared_inout_mask[gl_SubgroupID] = subgroup_inout_mask;
	}

	barrier();

	if(gl_LocalInvocationIndex == 0){
        if(UpscaleCoarseOccupancy > 0){
            const int k = wind3D(ivec3(gl_WorkGroupID), svo.blockDescriptorLevel[0].compressedOccupancyTextureSide);
            ArrayStore(uint64_t, svo.blockDescriptorLevel[0].inoutFlags, k, packUint2x32(shared_inout_mask));
        }else{
            ArrayStore(uint64_t, svo.blockDescriptorLevel[1].inoutFlags, int(gl_WorkGroupID.x), packUint2x32(shared_inout_mask));
        }
	}

}

