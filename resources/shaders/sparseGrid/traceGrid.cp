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
//-- #extension GL_NV_gpu_shader_fp64 : enable
//-- #extension GL_NV_shader_atomic_float64 : 		enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_NV_shader_atomic_fp16_vector : enable
//-- #extension GL_KHR_shader_subgroup_shuffle_relative : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/projection.h"
#include "../common/SparseGridCommon.h"
#include "../common/sampling3D.h"

#define DDA_PATH
#include "../common/rayCommon.h"

//-- layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;


////-- layout(binding = 0, std430) restrict writeonly buffer Block{
//	vec4 data[];
////-- };
//uniform ivec2 mousePos;

//-- layout(binding = 1, std430) restrict writeonly buffer StepsCounterBlock{
ivec4 steps_counter;
//-- };

uniform int camIndex;
uniform int RemoveDistortion;
uniform int ImageLOD;
uniform uint64_t handle;
uniform int maxLevel;

void main(void){
	//One thread per ray

    const ivec2 pixelCoords = ivec2(gl_GlobalInvocationID);
	const RayData rayData = computeRayDataDense(camIndex, ImageLOD, RemoveDistortion==0, pixelCoords);
	
	float t_voxel = 0;
	int iterations = 0;
	const bool hitBox = traceFirstVoxel(rayData, t_voxel, iterations);

	vec4 c = vec4(vec3((log(1+iterations)/log(2)-1) * 0.15f), 1);

//	vec4 c = vec4(vec3(1.0f / (1.0f+t_voxel * 0.25f)), 1);
//	vec4 c = vec4(vec3(t_voxel * 0.25f), 1);

	/*--layout(rgba32f) --*/ restrict writeonly image2D finalImage = /*--layout(rgba32f) --*/ restrict writeonly image2D(handle);
	
	ivec2 imgSize = imageSize(finalImage);

	if(pixelCoords.x < imgSize.x && pixelCoords.y < imgSize.y){
		imageStore(finalImage, pixelCoords, c);
	}

    const ivec4 counter = subgroupAdd(ivec4(
            iterations,
            0, int(hitBox), 1));

    if(subgroupElect()){
        atomicAdd(steps_counter.x, counter.x);
        atomicAdd(steps_counter.y, counter.y);
        atomicAdd(steps_counter.z, counter.z);
        atomicAdd(steps_counter.w, counter.w);
    }
	
}
