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

#ifndef SAMPLING3D_H
#define SAMPLING3D_H

#include "./GLSLDefines.h"

#include "GPUCommonTypes.h"
#include "projection.h"
#include "constants.h"
#include "SparseGridCommon.h"


void buildLerpWeights2D(vec2 f0, ___out float weights[4]){
	vec2 f1 = 1.0f - f0;

	weights[0] = f1.x * f1.y;
	weights[1] = f0.x * f1.y;

	weights[2] = f1.x * f0.y;
	weights[3] = f0.x * f0.y;
}

void buildLerpWeights(vec3 f0, ___out float weights[8]){
	vec3 f1 = 1.0f - f0;

	weights[0] = f1.x * f1.y * f1.z;
	weights[1] = f0.x * f1.y * f1.z;

	weights[2] = f1.x * f0.y * f1.z;
	weights[3] = f0.x * f0.y * f1.z;

	weights[4] = f1.x * f1.y * f0.z;
	weights[5] = f0.x * f1.y * f0.z;

	weights[6] = f1.x * f0.y * f0.z;
	weights[7] = f0.x * f0.y * f0.z;
}

float lerpWeight(const vec3 f0, const int k){
	vec3 f1 = vec3(1.0f) - f0;

	switch(k){
	case 0:
		return f1.x * f1.y * f1.z;
	case 1:
		return f0.x * f1.y * f1.z;
	case 2:
		return f1.x * f0.y * f1.z;
	case 3:
		return f0.x * f0.y * f1.z;
	case 4:
		return f1.x * f1.y * f0.z;
	case 5:
		return f0.x * f1.y * f0.z;
	case 6:
		return f1.x * f0.y * f0.z;
	case 7:
		return f0.x * f0.y * f0.z;
	}

	return 0.0f;
}

float16_t lerpWeight16f(const f16vec3 f0, const int k){
	f16vec3 f1 = f16vec3(1.0f) - f0;

	switch(k){
	case 0:
		return f1.x * f1.y * f1.z;
	case 1:
		return f0.x * f1.y * f1.z;
	case 2:
		return f1.x * f0.y * f1.z;
	case 3:
		return f0.x * f0.y * f1.z;
	case 4:
		return f1.x * f1.y * f0.z;
	case 5:
		return f0.x * f1.y * f0.z;
	case 6:
		return f1.x * f0.y * f0.z;
	case 7:
		return f0.x * f0.y * f0.z;
	}

	return float16_t(0.0f);
}

void buildLerpWeights(vec3 f0, ___out float16_t weights[8]){
	vec3 f1 = 1.0f - f0;

	weights[0] = float16_t(f1.x * f1.y * f1.z);
	weights[1] = float16_t(f0.x * f1.y * f1.z);
	weights[2] = float16_t(f1.x * f0.y * f1.z);
	weights[3] = float16_t(f0.x * f0.y * f1.z);
	weights[4] = float16_t(f1.x * f1.y * f0.z);
	weights[5] = float16_t(f0.x * f1.y * f0.z);
	weights[6] = float16_t(f1.x * f0.y * f0.z);
	weights[7] = float16_t(f0.x * f0.y * f0.z);
}

ivec3 getNearestAtlasCoord(ivec3 voxel_p){

	if(any(lessThan(voxel_p, ivec3(0))) || any(
			greaterThanEqual(voxel_p, svo.voxels_per_side))){
		return ivec3(-1, 0, 0);
	}

	isampler3D coarseOccupancy = isampler3D(svo.blockDescriptorLevel[0].occupancy.tex);
	isampler3D fineOccupancy = isampler3D(svo.blockDescriptorLevel[1].occupancy.tex);

	const ivec3 node_p = voxel_p >> 2;

	const ivec3 coarseAncestry = node_p >> 2;
	const ivec3 fineAncestry = node_p & 3;

	bool insideGrid = false;
	ivec3 fineCoords;
	int atlasCoords = texelFetch(coarseOccupancy, coarseAncestry, 0).x;
	if(atlasCoords >= 0){
		atlasCoords = texelFetch(fineOccupancy, (unpackivec3(atlasCoords) << 2) | fineAncestry, 0).x;

		if(atlasCoords >= 0){
			fineCoords = (unpackivec3(atlasCoords) << 2) | (voxel_p & 3);
			const uint64_t mask = fetchCompressedOccupancy(2, fineCoords >> 2);
			insideGrid = checkMask(mask, voxel_p & 3);
		}
	}

	return !insideGrid ? ivec3(-1, 0, 0) : fineCoords;
}


int getNearestCoarseBlockIndex(ivec3 voxel_p){

    if(any(lessThan(voxel_p, ivec3(0))) || any(
            greaterThanEqual(voxel_p, svo.voxels_per_side))){
        return -1;
    }

    isampler3D coarseOccupancy = isampler3D(svo.blockDescriptorLevel[0].occupancy.tex);

    const ivec3 node_p = voxel_p >> 2;
    const ivec3 coarseAncestry = node_p >> 2;

    int atlasCoords = texelFetch(coarseOccupancy, coarseAncestry, 0).x;
    if(atlasCoords >= 0){
        return wind3D(unpackivec3(atlasCoords), svo.blockDescriptorLevel[1].compressedOccupancyTextureSide);
    }

    return -1;
}

int getNearestCoarseBlockIndex(vec3 world_pos){
    // the size of a voxel is 1
    vec3 p = toGridCoord(world_pos) - vec3(0.5f);
    const ivec3 voxel_p = ivec3(round(p));
    return getNearestCoarseBlockIndex(voxel_p);
}

ivec3 getNearestAtlasCoord(vec3 world_pos){
	// the size of a voxel is 1
	vec3 p = toGridCoord(world_pos) - vec3(0.5f);
	const ivec3 voxel_p = ivec3(round(p));
	return getNearestAtlasCoord(voxel_p);
}

bool getAtlasCoords(vec3 grid_pos,___out int atlasCoords[8], ___out vec3 fract_p, const bool isGridCoord){
	// the size of a voxel is 1
	vec3 p = (isGridCoord ? grid_pos : toGridCoord(grid_pos)) - vec3(0.5f);
	const vec3 floor_p = floor(p);
	fract_p = vec3(p - floor_p);
	const ivec3 int_p = ivec3(floor_p);

	if(any(lessThan(int_p, ivec3(0))) || any(greaterThanEqual(int_p+1, svo.voxels_per_side))){
		return false;
	}

	bool ok = true;
	isampler3D coarseOccupancy = isampler3D(svo.blockDescriptorLevel[0].occupancy.tex);
	for(int i=0; i<8; i++){
		const ivec3 voxel_p = int_p + ivec3((i>>0)&1, (i>>1)&1, (i>>2)&1);
		const ivec3 coarseAncestry = voxel_p >> 4;
		atlasCoords[i] = texelFetch(coarseOccupancy, coarseAncestry, 0).x;
		ok = ok && (atlasCoords[i] >= 0);
	}

	if(ok){
		isampler3D fineOccupancy = isampler3D(svo.blockDescriptorLevel[1].occupancy.tex);
		for(int i=0; i<8; i++){
			const ivec3 voxel_p = int_p + ivec3((i>>0)&1, (i>>1)&1, (i>>2)&1);
			const ivec3 node_p = voxel_p >> 2;
			const ivec3 fineAncestry = node_p & 3;

			if(atlasCoords[i] >= 0){
				atlasCoords[i] = texelFetch(fineOccupancy, (unpackivec3(atlasCoords[i]) << 2) | fineAncestry, 0).x;
				if(atlasCoords[i] >= 0){
					atlasCoords[i] = (atlasCoords[i] * 4) + packivec3(voxel_p & 3);
				}else{
					ok = false;
				}
			}
		}
	}

	if(ok){
		const int block_id = wind3D(unpackivec3(atlasCoords[0])>>2, svo.blockDescriptorLevel[2].compressedOccupancyTextureSide);
		const uint64_t mask = ArrayLoad(uint64_t, svo.compressedOccupancyInterpolation, block_id, 0UL);
		ok = ok && checkMask(mask, int_p & 3);
	}

	return ok;
}

bool getConvolvedTSDFAtLocation(vec3 world_pos, ___inout float tsdf) {
    int atlasCoords[8];
    vec3 fract_p;
    bool ok = getAtlasCoords(world_pos, atlasCoords, fract_p, false);
    tsdf = 0.0f;
    if(ok){
        float weights[8];
        buildLerpWeights(fract_p, weights);
        sampler3D convolved_tsdf = sampler3D(svo.convolved_tsdf.tex);
        for(int i=0; i<8; i++){
            tsdf += texelFetch(convolved_tsdf, unpackivec3(atlasCoords[i]), 0).x * weights[i];
        }
    }
    return ok;
}

float cubicLerp(float f[4], float t){
	return dot(vec4(1, t, t*t, t*t*t),
			mat4(
					vec4(0, -0.5f,     1, -0.5f),
					vec4(1,     0, -2.5f,  1.5f),
					vec4(0,  0.5f,  2.0f, -1.5f),
					vec4(0,     0, -0.5f, 0.5f))
			* vec4(f[0], f[1], f[2], f[3]));
}

float DcubicLerpDt(float f[4], float t){
	return dot(vec3(1, 2*t, 3*t*t),
			mat4x3(
					vec3(-0.5f,     1, -0.5f),
					vec3(    0, -2.5f,  1.5f),
					vec3(+0.5f,  2.0f, -1.5f),
					vec3(    0, -0.5f, 0.5f))
			* vec4(f[0], f[1], f[2], f[3]));
}


float getCubicLerpTSDF(vec3 world_pos) {
	vec3 p = toGridCoord(world_pos) - vec3(0.5f);
	const vec3 floor_p = floor(p);
	vec3 fract_p = p - floor_p;
	const ivec3 int_p = ivec3(floor_p);
	sampler3D tex = sampler3D(svo.convolved_tsdf.tex);

	float tsdf_z[4];
	for(int k=0; k<=3; k++){
		float tsdf_y[4];
		for(int j=0; j<=3; j++){
			float tsdf_x[4];
			for(int i=0; i<=3; i++){
				ivec3 atlasCoords = getNearestAtlasCoord(int_p + ivec3(i-1, j-1, k-1));
				tsdf_x[i] = atlasCoords.x >= 0 ? texelFetch(tex, atlasCoords, 0).x : (atlasCoords.x == -1 ? +1.0f : -1.0f);
			}
			tsdf_y[j] = cubicLerp(tsdf_x, fract_p.x);
		}
		tsdf_z[k] = cubicLerp(tsdf_y, fract_p.y);
	}
	float tsdf = cubicLerp(tsdf_z, fract_p.z);
	return tsdf;
}

vec3 getCubicLerpNormal(vec3 world_pos) {
	vec3 p = toGridCoord(world_pos) - vec3(0.5f);
	const vec3 floor_p = floor(p);
	vec3 fract_p = p - floor_p;
	const ivec3 int_p = ivec3(floor_p);
    sampler3D tex = sampler3D(svo.convolved_tsdf.tex);

	float tsdf_z[4];
	float Dx_tsdf_z[4];
	float Dy_tsdf_z[4];
	for(int k=0; k<=3; k++){
		float tsdf_y[4];
		float Dx_tsdf_y[4];
		for(int j=0; j<=3; j++){
			float tsdf_x[4];
			for(int i=0; i<=3; i++){
				ivec3 atlasCoords = getNearestAtlasCoord(int_p + ivec3(i-1, j-1, k-1));
				if(atlasCoords.x < 0) return vec3(0, 0, 0);

				tsdf_x[i] = texelFetch(tex, atlasCoords, 0).x;
			}

			tsdf_y[j] = cubicLerp(tsdf_x, fract_p.x);
			Dx_tsdf_y[j] = DcubicLerpDt(tsdf_x, fract_p.x);
		}
		tsdf_z[k] = cubicLerp(tsdf_y, fract_p.y);
		Dx_tsdf_z[k] = cubicLerp(Dx_tsdf_y, fract_p.y);
		Dy_tsdf_z[k] = DcubicLerpDt(tsdf_y, fract_p.y);
	}
	float tsdf = cubicLerp(tsdf_z, fract_p.z);
	float Dx_tsdf = cubicLerp(Dx_tsdf_z, fract_p.z);
	float Dy_tsdf = cubicLerp(Dy_tsdf_z, fract_p.z);
	float Dz_tsdf = DcubicLerpDt(tsdf_z, fract_p.z);

	return vec3(Dx_tsdf, Dy_tsdf, Dz_tsdf);
}

float getNearestConvolvedTSDF(vec3 world_pos) {
    const ivec3 atlasCoords = getNearestAtlasCoord(world_pos);
    if(atlasCoords.x >= 0){
        sampler3D convolved_tsdf = sampler3D(svo.convolved_tsdf.tex);
        return texelFetch(convolved_tsdf, atlasCoords, 0).x;
    }else{
        return 0.0f;
    }
}

#endif /* SAMPLING3D_H */



