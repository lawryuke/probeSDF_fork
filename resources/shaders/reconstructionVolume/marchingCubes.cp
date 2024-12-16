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
//-- #extension GL_NV_shader_subgroup_partitioned : enable
//-- #extension GL_KHR_shader_subgroup_ballot : enable
//-- #extension GL_KHR_shader_subgroup_vote : enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable


#include "../common/GPUCommonTypes.h"

#include "../common/SceneUniforms.h"
#include "../common/sampling3D.h"
#include "../common/Exposure.h"

//-- layout(local_size_x = 4, local_size_y = 4, local_size_z = 4) in;

//-- layout(std430, binding = 2) restrict readonly buffer LUT
//-- {
	//At most 5 faces having 3 vertices each, 256 possibilities + the number of triangles generated for each case
	int facesLUT[256*5*3+256];
//--};

/*-- layout(binding = 0) --*/ uniform atomic_uint GlobalVertexCounter;

uniform float SDF_OFFSET;
uniform mat4 transform;
uniform int RemoveGround;
uniform float GroundHeight;

float progression(float tsdf1, float tsdf2){// returns value in [-1, 1]
	float d = (tsdf1 + tsdf2) / (tsdf1 - tsdf2);
	return d;
}

vec3 makeVertex(int edge, ___in float tsdf[8], float half_voxel_size) {
	switch(edge){
		case 0:
		{
			float d = progression(tsdf[0], tsdf[1]);
			return vec3(-1, +d, -1) * half_voxel_size;
		}
		case 1:
		{
			float d = progression(tsdf[1], tsdf[2]);
			return vec3(+d, +1, -1) * half_voxel_size;
		}
		case 2:
		{
			float d = progression(tsdf[3], tsdf[2]);
			return vec3(+1, +d, -1) * half_voxel_size; 
		}
		case 3:
		{
			float d = progression(tsdf[0], tsdf[3]);
			return vec3(+d, -1, -1) * half_voxel_size;
		}
		case 4:
		{
			float d = progression(tsdf[4], tsdf[5]);
			return vec3(-1, +d, +1) * half_voxel_size;
		}
		case 5:
		{
			float d = progression(tsdf[5], tsdf[6]);
			return vec3(+d, +1, +1) * half_voxel_size;
		}
		case 6:
		{
			float d = progression(tsdf[7], tsdf[6]);
			return vec3(+1, +d, +1) * half_voxel_size;
		}
		case 7:
		{
			float d = progression(tsdf[4], tsdf[7]);
			return vec3(+d, -1, +1) * half_voxel_size;
		}
		case 8:
		{
			float d = progression(tsdf[0], tsdf[4]);
			return vec3(-1, -1, +d) * half_voxel_size;
		}
		case 9:
		{
			float d = progression(tsdf[1], tsdf[5]);
			return vec3(-1, +1, +d) * half_voxel_size;
		}
		case 10:
		{
			float d = progression(tsdf[2], tsdf[6]);
			return vec3(+1, +1, +d) * half_voxel_size;
		}
		case 11:
		{
			float d = progression(tsdf[3], tsdf[7]);
			return vec3(+1, -1, +d) * half_voxel_size;
		}
	}
	return vec3(0.0f);
}

shared int GroupVertexCount;
shared int GlobalVertexOffset;
shared int partial_sums_int[gl_NumSubgroups];

int groupExclusiveAdd(int v){

	int w = subgroupExclusiveAdd(v);
	if(gl_SubgroupInvocationID == gl_SubgroupSize-1){
		partial_sums_int[gl_SubgroupID] = w + v; //write the subgroup total
	}

	memoryBarrierShared();
	barrier();

	if(gl_SubgroupID == 0){
		int v2 = gl_SubgroupInvocationID < gl_NumSubgroups ? partial_sums_int[gl_SubgroupInvocationID] : int(0);
		int w2 = subgroupExclusiveAdd(v2);

		///////////////////////////  Custom behavior for the overall sums
		if(gl_SubgroupInvocationID == gl_SubgroupSize-1){
			int total = w2 + v2;
			if(total > 0){
				GlobalVertexOffset = int(atomicCounterAdd(GlobalVertexCounter, total));
			}else{
				GlobalVertexOffset = 0;
			}
			GroupVertexCount = total;
		}
		/////////////////////////////

		partial_sums_int[gl_SubgroupInvocationID] = w2;
	}

	memoryBarrierShared();
	barrier();

	return w + partial_sums_int[gl_SubgroupID];
}

shared float workVolume[5*5*5];

void main(void){
	const int block_id = int(gl_WorkGroupID.x);

	const BlockDescriptor descriptor = fetchBlockDescriptor(2, block_id);
	if(descriptor.allocated == NOT_ALLOCATED){
		return;
	}

	for(int k=int(gl_LocalInvocationIndex); k<5*5*5; k+=64){
		const ivec3 local = unwind3D(k, 5);

		const ivec3 voxel_p = descriptor.globalCoords * 4 + local;
		
		const ivec3 atlasCoords = getNearestAtlasCoord(voxel_p);

		float value = float(+1.0f/0.0f);
		if(atlasCoords.x >= 0){
			const uint64_t mask = fetchCompressedOccupancy(2, atlasCoords >> 2);
			const bool insideGrid = checkMask(mask, atlasCoords & 3);
			if(insideGrid){
//                float tsdf = texelFetch(sampler3D(svo.tsdf.tex), atlasCoords, 0).x;
                float tsdf = texelFetch(sampler3D(svo.convolved_tsdf.tex), atlasCoords, 0).x;
//                float tsdf = texelFetch(sampler3D(svo.convolved_tsdf2.tex), atlasCoords, 0).x;

                if(RemoveGround > 0){
                    const float y = toWorldCoord(vec3(voxel_p) + 0.5f).y;
                    tsdf = max(tsdf, (GroundHeight - y) / svo.voxel_size);
                }

				value = tsdf - SDF_OFFSET;
			}
		}
		workVolume[k] = value;
		
	}
    memoryBarrierShared();
    barrier();

	float tsdfValues[8];
	const ivec3 cornerLocs[8] = {
		ivec3(0,0,0),
		ivec3(0,1,0),
		ivec3(1,1,0),
		ivec3(1,0,0),
		ivec3(0,0,1),
		ivec3(0,1,1),
		ivec3(1,1,1),
		ivec3(1,0,1)
	};
	
	const ivec3 corner = ivec3(gl_LocalInvocationID);
	int voxelCase = 0;
	bool undefinedValues = false;
	for(int i=0; i<8; i++){
		const ivec3 spatial_offset = cornerLocs[i];
		
		const ivec3 c = ivec3(corner + spatial_offset);

		tsdfValues[i] = workVolume[wind3D(c, 5)];
		float tsdf = tsdfValues[i];
				
		voxelCase |= (tsdf > 0.0f ? 1<<i : 0);
		undefinedValues = undefinedValues || isinf(tsdf) || isnan(tsdf);
	}

	int triangles = undefinedValues ? 0 : facesLUT[voxelCase * 16 + 0];// # of triangles to generate
	
	
	int offset = groupExclusiveAdd(triangles*3);

	if(GroupVertexCount != 0){
	
		for(int k=0; k<triangles; k++){
			const float s = 0.5f;
			const vec3 p0 = makeVertex(facesLUT[voxelCase * 16 + k*3 + 1], tsdfValues, s);
			const vec3 p1 = makeVertex(facesLUT[voxelCase * 16 + k*3 + 2], tsdfValues, s);
			const vec3 p2 = makeVertex(facesLUT[voxelCase * 16 + k*3 + 3], tsdfValues, s);

			vec3 N = vec3(transform * vec4(cross(vec3(p1)-vec3(p0), vec3(p2)-vec3(p0)), 0.0));
			N = -normalize(N);

			const float voxel_size = svo.voxel_size;
			const vec3 voxelCenter = vec3(descriptor.globalCoords * 4 + corner) + 1.0f;

			const vec4 ws_p2 = transform * vec4((p2 + voxelCenter) * voxel_size + svo.minCorner, 1.0f);
			const vec4 ws_p1 = transform * vec4((p1 + voxelCenter) * voxel_size + svo.minCorner, 1.0f);
			const vec4 ws_p0 = transform * vec4((p0 + voxelCenter) * voxel_size + svo.minCorner, 1.0f);

			if(GlobalVertexOffset + offset + k*3 + 2 < svo.vertices.size){
				ArrayStore(Vertex, svo.vertices, GlobalVertexOffset + offset + k*3 + 0, Vertex(ws_p2, vec4(N, uintBitsToFloat(0xFFFF00FF))));
				ArrayStore(Vertex, svo.vertices, GlobalVertexOffset + offset + k*3 + 1, Vertex(ws_p1, vec4(N, uintBitsToFloat(0xFFFF00FF))));
				ArrayStore(Vertex, svo.vertices, GlobalVertexOffset + offset + k*3 + 2, Vertex(ws_p0, vec4(N, uintBitsToFloat(0xFFFF00FF))));
			}

		}
	
	}
	
}
