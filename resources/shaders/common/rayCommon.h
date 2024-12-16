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

/*
 *  Created on: 29 mars 2023
 *      Author: Briac
 */

#ifndef COMMON_RAYCOMMON_H_
#define COMMON_RAYCOMMON_H_

#include "./sampling3D.h"
#include "./Exposure.h"
#include "rayVSBox.h"
#include "SDF.h"

vec2 normalToViewSpace(vec3 normalWS, const int camIndex){
	return vec2(transpose(getCamRotation(camIndex)) * normalWS);
}

vec3 normalToWorldSpace(vec2 normalVS, const int camIndex){
	return getCamRotation(camIndex) * vec3(normalVS, sqrt(1.0f - dot(normalVS, normalVS)));
}

struct RayData{
	int16_t camIndex;
	i16vec2 pixelCoords;
	vec3 ray;
	vec3 camCenter;
};


struct Traversal{
	u16vec3 cell_coord;
	u16vec3 previous_cell_coord;
	uvec2 compressedOccupancy[3];
	int atlasCoords[2];
};

float ___nextGridIntersection(
		const vec3 start,
		const vec3 ray,
		___inout Traversal traversal,
		const int level)
{
    const float eps = 0.001f + 0.5f;
//    const float eps = 0.001f;
	vec3 next_boundary;
	if(level == -1){
		next_boundary = vec3((traversal.cell_coord >> 6u) << 6u) + mix(vec3(-eps), vec3(64.0f + eps), greaterThanEqual(ray, vec3(0.0f)));
	}else if(level == 0){
		next_boundary = vec3((traversal.cell_coord >> 4u) << 4u) + mix(vec3(-eps), vec3(16.0f + eps), greaterThanEqual(ray, vec3(0.0f)));
	}else if(level == 1){
		next_boundary = vec3((traversal.cell_coord >> 2u) << 2u) + mix(vec3(-eps), vec3( 4.0f + eps), greaterThanEqual(ray, vec3(0.0f)));
	}else{
		next_boundary = vec3((traversal.cell_coord >> 0u) << 0u) + mix(vec3(-eps), vec3( 1.0f + eps), greaterThanEqual(ray, vec3(0.0f)));
	}

	const vec3 next_intersections = (next_boundary - start) / ray;
	const float t_next = min3(next_intersections);
	return t_next;
}

bool testOccupancy(
		const vec3 start,
		const vec3 ray,
		___inout Traversal traversal,
		___inout float t_next)
{

	if(any(greaterThanEqual(traversal.cell_coord/uint16_t(64),
			u16vec3(svo.blockDescriptorLevel[0].compressedOccupancyTextureSide)))){
		t_next = ___nextGridIntersection(start, ray, traversal, -1);
		return false;
	}

	const u16vec3 cell_coord_s0 = traversal.cell_coord >> 0u;
	const u16vec3 cell_coord_s2 = traversal.cell_coord >> 2u;
	const bool difference_s2 = (traversal.previous_cell_coord >> 2u) != cell_coord_s2;

	if(difference_s2){
		const u16vec3 cell_coord_s4 = traversal.cell_coord >> 4u;
		const bool difference_s4 = (traversal.previous_cell_coord >> 4u) != cell_coord_s4;
		if(difference_s4){
			const u16vec3 cell_coord_s6 = traversal.cell_coord >> 6u;
			const bool difference_s6 = (traversal.previous_cell_coord >> 6u) != cell_coord_s6;
			if(difference_s6){
				traversal.compressedOccupancy[0] = unpackUint2x32(fetchCompressedOccupancy(0, ivec3(cell_coord_s6)));
				if(traversal.compressedOccupancy[0] == uvec2(0)){
					t_next = ___nextGridIntersection(start, ray, traversal, -1);
					return false;
				}
			}

			if(!checkMask(traversal.compressedOccupancy[0], cell_coord_s4 & uint16_t(3))){
				t_next = ___nextGridIntersection(start, ray, traversal, 0);
				return false;
			}

			traversal.atlasCoords[0] = texelFetch(isampler3D(svo.blockDescriptorLevel[0].occupancy.tex), ivec3(cell_coord_s4), 0).x;
			traversal.compressedOccupancy[1] = unpackUint2x32(fetchCompressedOccupancy(1, unpackivec3(traversal.atlasCoords[0])));
		}

		if(!checkMask(traversal.compressedOccupancy[1], cell_coord_s2 & uint16_t(3))){
			t_next = ___nextGridIntersection(start, ray, traversal, 1);
			return false;
		}

		traversal.atlasCoords[1] = texelFetch(isampler3D(svo.blockDescriptorLevel[1].occupancy.tex), unpackivec3(traversal.atlasCoords[0]) << 2 | ivec3(cell_coord_s2 & uint16_t(3)), 0).x;
		traversal.compressedOccupancy[2] = unpackUint2x32(fetchCompressedOccupancy(2, unpackivec3(traversal.atlasCoords[1])));
	}

	if(!checkMask(traversal.compressedOccupancy[2], cell_coord_s0 & uint16_t(3))){
		t_next = ___nextGridIntersection(start, ray, traversal, 2);
		return false;
	}

	return true;
}

RayData computeRayDataSparse(const int tile_descriptor_offset, const int tile_id, const ivec2 localID) {
	RayData rayData;

	const int descriptor_id = tile_descriptor_offset + tile_id;

	const TileDescriptor2D tileDescriptor = ArrayLoad(
            TileDescriptor2D,
            sceneUniforms.lods[sceneUniforms.CURRENT_LOD].tileDescriptors2D,
            descriptor_id,
            default_TileDescriptor2D()
	);
	const i16vec2 pixelCoords = i16vec2(tileDescriptor.tileCoords) * int16_t(DEPTHMAP_TILE_WIDTH) + i16vec2(localID);

	rayData.pixelCoords = pixelCoords;
	const int camIndex = rayData.camIndex = tileDescriptor.camIndex;

	const vec2 uv = (vec2(pixelCoords) + vec2(0.5f)) * float(1 << sceneUniforms.CURRENT_LOD);
	const vec2 ndcCoords = toNDC(uv, camIndex, true);
	rayData.ray = unproject(ndcCoords, camIndex);
	rayData.camCenter = getCamCenter(camIndex);

	return rayData;
}

RayData computeRayDataDense(const int camIndex,
		const int ImageLOD, const bool undistort, const ivec2 pixelCoords) {
	RayData rayData;

	rayData.camIndex = int16_t(camIndex);
	rayData.pixelCoords = i16vec2(pixelCoords);
    const vec2 uv = (vec2(pixelCoords) + vec2(0.5f)) * float(1 << ImageLOD);
    const vec2 ndcCoords = toNDC(uv, camIndex, undistort);
	rayData.ray = unproject(ndcCoords, camIndex);
	rayData.camCenter = getCamCenter(camIndex);

	return rayData;
}

#ifdef DDA_PATH
//-- layout(binding = 0, std430) restrict writeonly buffer Block{
	vec4 dda_data[];
//-- };
uniform ivec2 mousePos;
#endif

void traceFirstVoxel(const vec3 camCenter, const vec3 ray, float tmin, float tmax, ___inout float t_voxel, ___inout int iterations){
	tmin = max(tmin, 0.0f);


	const float voxel_size = svo.voxel_size;
	const vec3 start = toGridCoord(camCenter);
	float t = tmin / voxel_size + 0.0001f;

	Traversal traversal;
	traversal.previous_cell_coord = u16vec3(-1);
	traversal.cell_coord = u16vec3(-1);

	iterations = 0;
	t_voxel = +1.0f / 0.0f; // +inf
	while(t < (tmax / voxel_size)){

		const vec3 grid_pos = start + ray * t;
		traversal.previous_cell_coord = traversal.cell_coord;
		traversal.cell_coord = u16vec3(grid_pos);
		const bool should_sample = testOccupancy(start, ray, traversal, t);

#ifdef DDA_PATH
		if(ivec2(gl_GlobalInvocationID) == mousePos){
			const uint color = packUnorm4x8(vec4(1, 0, 0, 1));
			dda_data[3*iterations+0] = vec4((start + ray * t) * voxel_size + svo.minCorner, uintBitsToFloat(color));
			dda_data[3*iterations+1] = vec4(traversal.cell_coord, 0);
			dda_data[3*iterations+2] = vec4(0);
		}
#endif


		iterations++;

		if(should_sample){
			t_voxel = t * voxel_size;
			break;
		}
	}

#ifdef DDA_PATH
	if(ivec2(gl_GlobalInvocationID) == mousePos){
        dda_data[3*iterations+0] = vec4(0);
        dda_data[3*iterations+1] = vec4(0);
        dda_data[3*iterations+2] = vec4(0);
	}
#endif

}

bool traceFirstVoxel(const RayData rayData, ___inout float t_voxel, ___inout int iterations){
	float tmin = 0.0f;
	float tmax = +1.0f / 0.0f; // +inf
	const vec3 inverse_ray = 1.0f / rayData.ray;

	bool ok = rayVSbox(rayData.camCenter, inverse_ray, svo.minCorner, svo.minCorner + svo.volumeExtents, tmin, tmax);
	tmin = max(tmin, 0.0f);
	iterations = 0;

	t_voxel = +1.0f / 0.0f; // +inf
	if(ok){
		traceFirstVoxel(rayData.camCenter, rayData.ray, tmin, tmax, t_voxel, iterations);
	}

    return ok;
}

void traceLastVoxel(const RayData rayData, ___inout float t_voxel, ___inout int iterations){
	float tmin = 0.0f;
	float tmax = +1.0f / 0.0f; // +inf
	const vec3 inverse_ray = 1.0f / rayData.ray;

	iterations = 0;
	bool ok = rayVSbox(rayData.camCenter, inverse_ray, svo.minCorner, svo.minCorner + svo.volumeExtents, tmin, tmax);
	tmin = max(tmin, 0.0f);

	t_voxel = tmax - tmin;

	iterations = 0;
	t_voxel = +1.0f / 0.0f; // +inf
	if(ok){
		const vec3 start = rayData.camCenter + rayData.ray * (tmax - 1.0E-3f);
		traceFirstVoxel(start, -rayData.ray, 0, tmax-tmin, t_voxel, iterations);

		if(!isinf(t_voxel)){
			t_voxel = tmax - t_voxel;
		}
	}

}


#endif /* COMMON_RAYCOMMON_H_ */
