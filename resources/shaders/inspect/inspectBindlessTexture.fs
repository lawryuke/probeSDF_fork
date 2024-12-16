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
//-- #extension GL_NV_shader_atomic_fp16_vector : enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_arithmetic : enable
//-- #extension GL_KHR_shader_subgroup_vote : enable
//-- #extension GL_KHR_shader_subgroup_clustered : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable
//-- #extension GL_NV_shader_subgroup_partitioned : enable
//-- #extension GL_KHR_shader_subgroup_ballot : enable
//-- #extension GL_NV_shader_atomic_float : 		enable

#include "../common/SparseGridCommon.h"
#include "../common/GPUCommonTypes.h"
#include "../common/projection.h"
#include "../common/SparseGridCommon.h"

___out vec4 out_Color;

___in vec2 texCoords;

/*-- layout(origin_upper_left, pixel_center_integer) in --*/ vec4 gl_FragCoord;

uniform int layer;
uniform int dataBand;
uniform uint64_t handle;
uniform int type;
uniform int squaredGrads;

uniform float multiplier;
uniform ivec2 mousePos;
uniform mat4 ViewMatrix;
uniform int selectedCam;


//-- layout(binding = 0, std430) restrict writeonly buffer Block{
	vec4 mouseData;
//-- };

const int NONE = 0;
const int VISUAL_HULL_OCCUPANCY_2D = 1;
const int VISUAL_HULL_COMPRESSED_OCCUPANCY_2D = 2;
const int TILE_OCCUPANCY_2D = 3;


const int VOXELS_TSDF = 4;
const int VOXELS_CURRENT_COLOR = 5;
const int OCTREE_COARSE_OCCUPANCY = 6;
const int OCTREE_FINE_OCCUPANCY = 7;
const int OCTREE_COARSE_AND_FINE_OCCUPANCY = 8;
const int MLP_A = 9;
const int MLP_B = 10;
const int MLP_C = 11;

struct CameraLatentCode{
    float code[64];
    float code_adam_g1[64];
    float code_adam_g2[64];
    float code_grads[64];
};

void main(void){


	switch(type){
	case NONE:
		break;
	case VISUAL_HULL_OCCUPANCY_2D:
		{
			/*-- layout(r32i) --*/ iimage2D img = /*-- layout(r32i) --*/ iimage2D(handle);
			ivec2 size = imageSize(img);
			ivec4 r = imageLoad(img, ivec2(texCoords * size));
			out_Color = vec4(r.x, 0, 0, 1);
			if(mousePos == ivec2(gl_FragCoord)) mouseData = r;
		}
		break;
	case VISUAL_HULL_COMPRESSED_OCCUPANCY_2D:
		{
			/*-- layout(rg32ui) --*/ uimage2D img = /*-- layout(rg32ui) --*/ uimage2D(handle);
			ivec2 size = imageSize(img);
			uvec4 r = imageLoad(img, ivec2(texCoords * size));
			out_Color = vec4(r.x, r.y, 0, 1);
			if(mousePos == ivec2(gl_FragCoord)) mouseData = r;
		}
		break;
	case TILE_OCCUPANCY_2D:
		{
			/*-- layout(r32i) --*/ iimage2D img = /*-- layout(r32i) --*/ iimage2D(handle);
			ivec2 size = imageSize(img);
			ivec4 r = imageLoad(img, ivec2(texCoords * size));
			out_Color = vec4(r.x, 0, 0, 1);
			if(mousePos == ivec2(gl_FragCoord)) mouseData = r;
		}
		break;
	case VOXELS_TSDF:
		{

            sampler3D tex = sampler3D(svo.tsdf.tex);
            ivec3 atlasCoords = ivec3(ivec2(textureSize(tex, 0)) * texCoords, layer);
            const vec4 v = texelFetch(tex, atlasCoords, 0);

            out_Color = vec4(v.x, 0, 0,  1);
			if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;

			out_Color *= multiplier;

		}
		break;
    case VOXELS_CURRENT_COLOR:
        {
            sampler3D voxelsTex = sampler3D(svo.voxels_colors.tex);
            ivec3 atlasCoords = ivec3(ivec2(textureSize(voxelsTex, 0)) * texCoords, layer);
            const vec4 v = texelFetch(voxelsTex, atlasCoords, 0);

            out_Color = vec4(vec3(v.y, v.z, v.w),  1);
            vec4 r = vec4(v.y, v.z, v.w, 1);

            if(mousePos == ivec2(gl_FragCoord)) mouseData = r;

            out_Color *= multiplier;

        }
        break;
	case OCTREE_COARSE_OCCUPANCY:
		{
			/*-- layout(r32i) --*/ iimage3D img = /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img);
			const ivec3 size = imageSize(img);
			const int k = imageLoad(img, ivec3(texCoords * ivec2(size), layer)).x;
			const ivec3 c = unpackivec3(k);

			if(k == -1){
				out_Color = vec4(0, 0, 0, 1);
			}else{
				out_Color = vec4(c / (float)svo.blockDescriptorLevel[1].compressedOccupancyTextureSide, 1);
			}
			if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(c, k);

		}
		break;
	case OCTREE_FINE_OCCUPANCY:
		{
			/*-- layout(r32i) --*/ iimage3D img = /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[1].occupancy.img);
			const ivec3 size = imageSize(img);
			const int k = imageLoad(img, ivec3(texCoords * ivec2(size), layer)).x;

			const ivec3 c = unpackivec3(k);

			if(k == -1){
				out_Color = vec4(0, 0, 0, 1);
			}else{
				out_Color = vec4(c / (float)svo.blockDescriptorLevel[2].compressedOccupancyTextureSide, 1);
			}
			if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(c, k);
		}
		break;
	case OCTREE_COARSE_AND_FINE_OCCUPANCY:
		{
			/*-- layout(r32i) --*/ iimage3D coarseImg = /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[0].occupancy.img);
			/*-- layout(r32i) --*/ iimage3D fineImg = /*-- layout(r32i) --*/ iimage3D(svo.blockDescriptorLevel[1].occupancy.img);

			const ivec3 size = imageSize(coarseImg);

			const ivec3 texel = ivec3(texCoords * ivec2(size) * 4, layer);
			const int k = imageLoad(coarseImg, texel / 4).x;

			if(k < 0){
				out_Color = k==-1?vec4(0, 0, 0, 1) : vec4(0, 1, 0, 1);
				if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(-1, 0, 0, 0);
			}else{
				const ivec3 c = unpackivec3(k);
				const int p = imageLoad(fineImg, (c << 2) | ivec3(texel % 4)).x;
				out_Color = p >= 0 ? vec4(unpackivec3(p) / (float)svo.blockDescriptorLevel[2].compressedOccupancyTextureSide, 1) : vec4(0, 0, int(p==-1), 1);
				const ivec3 c2 = unpackivec3(p);
				if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(c2,
						wind3D(c2, svo.blockDescriptorLevel[2].compressedOccupancyTextureSide));
			}
		}
		break;
	case MLP_A:
	case MLP_B:
	case MLP_C:
    {
        const ivec2 sizeA = ivec2(MLP_Input_size, NEURONS);
        const ivec2 sizeB = ivec2(NEURONS, NEURONS);
        const ivec2 sizeC = ivec2(NEURONS, MLP_Output_size);
        ivec2 texel = ivec2(0);
        const vec2 flip_texCoords = vec2(texCoords.x, 1.0f-texCoords.y);
        if(type == MLP_A){
            texel = clamp(ivec2(flip_texCoords * sizeA), ivec2(0), sizeA-1);
        }else if(type == MLP_B){
            texel = clamp(ivec2(flip_texCoords * sizeB), ivec2(0), sizeB-1);
        }else if(type == MLP_C){
            texel = clamp(ivec2(flip_texCoords * sizeC), ivec2(0), sizeC-1);
        }

        if(svo.mlp.ptr == 0UL){
            return;
        }
        MLP_Data* mlp = ((MLP_Data*)svo.mlp.ptr);
        CameraLatentCode* latentCode = (CameraLatentCode*)svo.perCamLatentCode.ptr + selectedCam;

        float f = 0.0f;
        if(layer == 0){ // value
            if(type == MLP_A){
                f = mlp->A[texel.y][texel.x];
                if(sceneUniforms.UsePerCamLatentCode>0 && texel.x==31) f = latentCode->code[texel.y];
            }else if(type == MLP_B){
                f = mlp->B[texel.y][texel.x];
                if(sceneUniforms.UsePerCamLatentCode>0 && texel.x==31) f = latentCode->code[texel.y + 32];
            }else if(type == MLP_C){
                f = mlp->C[texel.y][texel.x];
            }
        }else if(layer == 1 || layer == 2){ // adam 1 or 2
            uint64_t u64 = 0UL;
            if(type == MLP_A){
                u64 = mlp->adam_A[texel.y][texel.x];
            }else if(type == MLP_B){
                u64 = mlp->adam_B[texel.y][texel.x];
            }else if(type == MLP_C){
                u64 = mlp->adam_C[texel.y][texel.x];
            }
            f = layer == 1 ? uintBitsToFloat(unpackUint2x32(u64).x) : uintBitsToFloat(unpackUint2x32(u64).y);

            if(sceneUniforms.UsePerCamLatentCode>0 && texel.x==31 && layer == 1 && type == MLP_A) f = latentCode->code_adam_g1[texel.y];
            if(sceneUniforms.UsePerCamLatentCode>0 && texel.x==31 && layer == 2 && type == MLP_A) f = latentCode->code_adam_g2[texel.y];
            if(sceneUniforms.UsePerCamLatentCode>0 && texel.x==31 && layer == 1 && type == MLP_B) f = latentCode->code_adam_g1[texel.y + 32];
            if(sceneUniforms.UsePerCamLatentCode>0 && texel.x==31 && layer == 2 && type == MLP_B) f = latentCode->code_adam_g2[texel.y + 32];


        }else if(layer == 3){ // grads
            if(type == MLP_A){
                f = mlp->dLoss_dA[texel.y][texel.x];
                if(sceneUniforms.UsePerCamLatentCode>0 && texel.x==31) f = latentCode->code_grads[texel.y];
            }else if(type == MLP_B){
                f = mlp->dLoss_dB[texel.y][texel.x];
                if(sceneUniforms.UsePerCamLatentCode>0 && texel.x==31) f = latentCode->code_grads[texel.y + 32];
            }else if(type == MLP_C){
                f = mlp->dLoss_dC[texel.y][texel.x];
            }
        }
        const float value = f;

        if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(value, 0, 0, 0);

        if(isnan(value) || isinf(value)){
            out_Color = vec4(1, 0, 1, 1);
        }else{
            out_Color = vec4(value, 0, -value, 1) * multiplier;
        }

    }
		break;
	default:
		out_Color = vec4(0, 0, 0, 1);
		mouseData = out_Color;
		break;
	}
	
	if(mousePos == ivec2(gl_FragCoord)){
		out_Color = vec4(1, 0, 1, 1);
	}
}
