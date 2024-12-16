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
//-- #extension GL_NV_shader_subgroup_partitioned : enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/GPUCommonTypes.h"
#include "../common/projection.h"
#include "../common/sampling3D.h"
#include "../common/SparseGridCommon.h"
#include "../common/Exposure.h"

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

void main(void){
	const int block_id = int(gl_WorkGroupID.x);

	const ivec3 atlasCoords = unwind3D(block_id, svo.blockDescriptorLevel[2].compressedOccupancyTextureSide);
	const ivec3 leafAtlasCoords = (atlasCoords << 2) | ivec3(gl_LocalInvocationID);

	const BlockDescriptor descriptor = fetchBlockDescriptor(2, block_id);
	if(descriptor.allocated == NOT_ALLOCATED){
		return;
	}

	const vec3 voxelCenter = toWorldCoord(descriptor.globalCoords * 4 + ivec3(gl_LocalInvocationID) + 0.5f);

    const vec3 volumeCenter = svo.minCorner + svo.volumeExtents * 0.5f;
    vec3 r = (voxelCenter - volumeCenter) / svo.volumeExtents * 2.0f;
    float l = length(r) - 0.5f;
    l *= float(min3(svo.voxels_per_side)) / sceneUniforms.hyperparameters.TSDFInverseSlope / 4.0f;

    const vec4 v = vec4(l, 0, 0, 0);

    restrict writeonly image3D voxels = restrict writeonly image3D(svo.tsdf.img);
    imageStore(voxels, leafAtlasCoords, v);


}
