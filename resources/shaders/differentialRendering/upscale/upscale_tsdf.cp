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


#include "../../common/projection.h"
#include "../../common/sampling3D.h"
#include "../../common/PrevLOD.h"

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

shared uvec2 shared_mask;
shared uvec2 shared_inout_mask;

void main(void){
	const int block_id = int(gl_WorkGroupID.x);

	const BlockDescriptor descriptor = fetchBlockDescriptor(2, block_id);
	if(descriptor.allocated == NOT_ALLOCATED){
        return;
	}

	const vec3 voxelCenter = toWorldCoord(descriptor.globalCoords * 4 + ivec3(gl_LocalInvocationID) + 0.5f);

    float tsdf = 0.0f;
    float roughness = 0.0f;
    float kernel_size = 0.0f;
    bool ok_lerp = false;
    bool ok_nearest = false;
    {
        int atlasCoords[8];
        vec3 fract_p;
        ok_lerp = getPrevAtlasCoords(voxelCenter, atlasCoords, fract_p);
        sampler3D tex_tsdf = sampler3D(previousLOD.convolved_tsdf.tex);
        if(ok_lerp){
            float weights[8];
            buildLerpWeights(fract_p, weights);
            for(int i=0; i<8; i++){
                tsdf += texelFetch(tex_tsdf, unpackivec3(atlasCoords[i]), 0).x * weights[i];
            }
        }else{
            ivec3 c = getPrevNearestAtlasCoord(voxelCenter);
            ok_nearest = c.x >= 0;
            if(ok_nearest){
                tsdf = texelFetch(tex_tsdf, c, 0).x;
            }
        }
    }

    bool inoutFlag;
    isInsideGridPrev(voxelCenter, inoutFlag);

    const bool ok = ok_lerp || ok_nearest;

    tsdf *= 2.0f;

    const ivec3 atlasCoords = unwind3D(block_id, svo.blockDescriptorLevel[2].compressedOccupancyTextureSide);
    const ivec3 leafAtlasCoords = (atlasCoords << 2) | ivec3(gl_LocalInvocationID);
    imageStore(image3D(svo.tsdf.img), leafAtlasCoords, vec4(tsdf, 0, 0, 0));

    const uint32_t subgroup_mask = subgroupBallot(ok).x;
    const uint32_t subgroup_inout_mask = subgroupBallot(inoutFlag).x;

	if(gl_SubgroupInvocationID == 0){
		shared_mask[gl_SubgroupID] = subgroup_mask;
        shared_inout_mask[gl_SubgroupID] = subgroup_inout_mask;
	}

	barrier();

	if(gl_LocalInvocationIndex == 0){
        ArrayStore(uint64_t, svo.blockDescriptorLevel[2].compressedOccupancy, int(gl_WorkGroupID.x), packUint2x32(shared_mask));
        ArrayStore(uint64_t, svo.blockDescriptorLevel[2].inoutFlags, int(gl_WorkGroupID.x), packUint2x32(shared_inout_mask));
	}

}

