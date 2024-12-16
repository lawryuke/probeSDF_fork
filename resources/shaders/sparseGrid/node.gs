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

//-- layout(points) in;

#define TRIANGLES 1

#if TRIANGLES
//-- layout(triangle_strip, max_vertices=6*4) out;
#else
//-- layout(line_strip, max_vertices=24) out;
#endif


#include "../common/GPUCommonTypes.h"
#include "../common/SparseGridCommon.h"

___out vec4 color_fs;

___in uint vertexID_gs[];

uniform mat4 projectionView;
uniform mat4 transform;
uniform int level;
uniform vec4 color;


uniform int PROJECTION_TYPE;
uniform mat4 canvas_transform;
uniform int selectedCamIndex;
uniform int RemoveDistortion;

const int PROJECT_ON_2D_CANVAS = 0;
const int PROJECT_ON_3D_CANVAS = 1;

#include "../common/projection.h"

vec4 project2D3D(vec4 ws_pos){

	if(PROJECTION_TYPE == PROJECT_ON_2D_CANVAS) {
		float depth;
		vec2 uv = project_distort(vec3(ws_pos), selectedCamIndex, sceneUniforms.CURRENT_LOD, depth, RemoveDistortion==0);
		uv = vec2(2.0*uv.x-1.0, 1.0-2.0*uv.y);
		return canvas_transform * vec4(uv, 0, 1);
	} else {//PROJECTION_TYPE == PROJECT_ON_3D_CANVAS
		return projectionView * transform * ws_pos;
	}
}

void buildEdges(vec4 corners[8]){
    const int indices[24] = {
            0,1,	2,3,	4,5,	6,7,
            0,2,	1,3,	4,6,	5,7,
            0,4,	1,5,	3,7,	2,6
    };

	for(int i=0; i<12; i++){
		gl_Position = corners[indices[2*i+0]];
		EmitVertex();
		gl_Position = corners[indices[2*i+1]];
		EmitVertex();
		EndPrimitive();
	}
}

void buildTriangles(vec4 corners[8], bool adjacentBlocks[6]){
    const int indices[4*6] = {
            1, 3, 5, 7,
            0, 4, 2, 6,
            2, 6, 3, 7,
            0, 1, 4, 5,
            4, 5, 6, 7,
            0,2,	1,3,
    };
    const vec3 colors[6] = {
            vec3(1, 0.5f, 0.5f),
            vec3(0, 0.5f, 0.5f),
            vec3(0.5f, 1, 0.5f),
            vec3(.5f, 0, 0.5f),
            vec3(0.5f, 0.5f, 1),
            vec3(0.5f, 0.5f, 0)
    };

    for(int i=0; i<6; i++){
        if(adjacentBlocks[i])continue;
        color_fs = vec4(colors[i], 1);
        gl_Position = corners[indices[4*i+0]];
        EmitVertex();
        gl_Position = corners[indices[4*i+1]];
        EmitVertex();
        gl_Position = corners[indices[4*i+2]];
        EmitVertex();
        gl_Position = corners[indices[4*i+3]];
        EmitVertex();
        EndPrimitive();
    }

}

void main(void){
	vec3 minCorner = vec3(0.0f / 0.0f);
	vec3 maxCorner = vec3(0.0f / 0.0f);

    bool adjacentBlocks[6] = {false, false, false, false, false, false};

    const ivec3 offsets[6] = {
            ivec3(1,0,0),
            ivec3(-1,0,0),
            ivec3(0,1,0),
            ivec3(0,-1,0),
            ivec3(0,0,1),
            ivec3(0,0,-1),
    };

	color_fs = vec4(0, 1, 0, 1);

	if(level == 0){
		const int block_id = int(vertexID_gs[0]);
		const BlockDescriptor descriptor = fetchBlockDescriptor(1, block_id);
		if(descriptor.allocated == NOT_ALLOCATED){
			color_fs = vec4(1, 0, 0, 1);
			return;
		}

		// 16^3 voxels
		minCorner = toWorldCoord(descriptor.globalCoords * 16.0f);
		maxCorner = toWorldCoord(descriptor.globalCoords * 16.0f + 16.0f);

        for(int i=0; i<6; i++){
            const ivec3 cell = descriptor.globalCoords + offsets[i];
            if(isWithinVolumeBounds(cell, (svo.voxels_per_side+15)/16)) {
                adjacentBlocks[i] = imageLoad(/*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img), cell).x != -1;
            }
        }

	}else if(level == 1){
		const int block_id = int(vertexID_gs[0]);
		const BlockDescriptor descriptor = fetchBlockDescriptor(2, block_id);
		if(descriptor.allocated == NOT_ALLOCATED){
			return;
		}

//        uint32_t vis = ArrayLoad(uint32_t, svo.frustumTileVisibility, block_id / 32, 0);
//        bool visible = ((vis >> (block_id % 32)) & 1) != 0;
//        if(!visible){
//            color_fs = vec4(0, 1, 1, 1);
//        }

        for(int i=0; i<6; i++){
            const ivec3 cell = descriptor.globalCoords + offsets[i];
            if(isWithinVolumeBounds(cell, (svo.voxels_per_side+3)/4)){
                int ptr = imageLoad(/*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img), cell / 4).x;
                if(ptr != -1){
                    ptr = imageLoad(/*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[1].occupancy.img), unpackivec3(ptr) << 2 | (cell%4)).x;
                    adjacentBlocks[i] = ptr != -1;
                }
            }
        }



        // 4^3 voxels
		minCorner = toWorldCoord(descriptor.globalCoords * 4.0f);
		maxCorner = toWorldCoord(descriptor.globalCoords * 4.0f + 4.0f);

	}else if(level == 2){
		const int block_id = int(vertexID_gs[0]) / 64;

		const BlockDescriptor descriptor = fetchBlockDescriptor(2, block_id);
		if(descriptor.allocated == NOT_ALLOCATED){
			return;
		}

		const uint64_t mask = fetchCompressedOccupancy(2, block_id);
		const ivec3 subcoords = unwind3D(int(vertexID_gs[0]) % 64, 4);
		if(!checkMask(mask, subcoords)){
			return;
		}

        const ivec3 offsets[6] = {
                ivec3(1,0,0),
                ivec3(-1,0,0),
                ivec3(0,1,0),
                ivec3(0,-1,0),
                ivec3(0,0,1),
                ivec3(0,0,-1),
        };

        for(int i=0; i<6; i++){
            const ivec3 cell = descriptor.globalCoords * 4 + subcoords + offsets[i];
            if(isWithinVolumeBounds(cell, svo.voxels_per_side)){
                int ptr = imageLoad(/*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img), cell / 16).x;
                if(ptr != -1){
                    ptr = imageLoad(/*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[1].occupancy.img), unpackivec3(ptr) << 2 | ((cell/4)%4)).x;
                    if(ptr != -1){
                        const int N = wind3D(unpackivec3(ptr), svo.blockDescriptorLevel[2].compressedOccupancyTextureSide);
                        const uint64_t mask = ArrayLoad(uint64_t, svo.blockDescriptorLevel[2].compressedOccupancy, N, 0UL);
                        adjacentBlocks[i] = checkMask(mask, cell % 4);
                    }
                }
            }
        }

		minCorner = toWorldCoord(descriptor.globalCoords * 4 + subcoords);
		maxCorner = toWorldCoord(descriptor.globalCoords * 4 + subcoords + 1);
	}


	const vec3 center = (minCorner + maxCorner) * 0.5f;


    vec4 corners[8];
    corners[0] = project2D3D(vec4(minCorner.x, minCorner.y, minCorner.z, 1.0f));
    corners[1] = project2D3D(vec4(maxCorner.x, minCorner.y, minCorner.z, 1.0f));
    corners[2] = project2D3D(vec4(minCorner.x, maxCorner.y, minCorner.z, 1.0f));
    corners[3] = project2D3D(vec4(maxCorner.x, maxCorner.y, minCorner.z, 1.0f));
    corners[4] = project2D3D(vec4(minCorner.x, minCorner.y, maxCorner.z, 1.0f));
    corners[5] = project2D3D(vec4(maxCorner.x, minCorner.y, maxCorner.z, 1.0f));
    corners[6] = project2D3D(vec4(minCorner.x, maxCorner.y, maxCorner.z, 1.0f));
    corners[7] = project2D3D(vec4(maxCorner.x, maxCorner.y, maxCorner.z, 1.0f));

#if TRIANGLES
    buildTriangles(corners, adjacentBlocks);
#else
	buildEdges(corners);
#endif

}
