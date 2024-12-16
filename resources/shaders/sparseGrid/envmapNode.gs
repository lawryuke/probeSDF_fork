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

//-- layout(std140, binding = 2) uniform CommonUniformsBlock2
//-- {
EnvmapGPU envmap;
//-- };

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

void buildTriangles(vec4 corners[8], bool adjacentBlocks[6], int face){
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

    const int face_rotations[36] = {
            4, 5, 2, 3, 0, 1,
            4, 5, 2, 3, 1, 0,
            4, 5, 0, 1, 2, 3,
            4, 5, 0, 1, 3, 2,
            0, 1, 2, 3, 4, 5,
            0, 1, 2, 3, 5, 4,
    };

    for(int i=0; i<6; i++){
        if(adjacentBlocks[i])continue;
        color_fs = vec4(colors[face_rotations[face*6+i]], 1);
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

const int PX = 0;
const int NX = 1;
const int PY = 2;
const int NY = 3;
const int PZ = 4;
const int NZ = 5;

// in [0, N]^3, endpoints included
vec4 unproject2world(const vec3 frustum_coords, const int face){
    const ivec4 res = envmap.frustum_voxel_res[face];
    const vec4 proj = envmap.frustum_proj[face];

    // in [-1, 1]^3, endpoints included
    const vec3 normalized_coords = 2.0f * (frustum_coords - 0.5f) /
                                           (vec3(res.x, res.y, res.z)-1.0f) - 1.0f;


    const float fx = proj.x;
    const float fy = proj.y;
    const float k1 = proj.z;
    const float k2 = proj.w;

    const float z = -k2 / (normalized_coords.z + k1);
    const float x = -normalized_coords.x * z / fx;
    const float y = -normalized_coords.y * z / fy;

    vec3 scene_coords = envmap.center;
    switch(face){
        case PX: // positive X
            scene_coords += vec3(-z, y, x);
            break;
        case NX: // negative X
            scene_coords += vec3(z, y, x);
            break;
        case PY: // positive Y
            scene_coords += vec3(y, -z, x);
            break;
        case NY: // negative Y
            scene_coords += vec3(y, z, x);
            break;
        case PZ: // positive Z
            scene_coords += vec3(x, y, -z);
            break;
        case NZ: // negative Z
            scene_coords += vec3(x, y, z);
            break;
        default:
            break;
    }
    return vec4(scene_coords, 1.0f);
}

bool isWithinVolumeBounds(const ivec3 gridCoord, const ivec3 voxels_per_side){
    return  gridCoord.x >= 0 && gridCoord.x < voxels_per_side.x &&
            gridCoord.y >= 0 && gridCoord.y < voxels_per_side.y &&
            gridCoord.z >= 0 && gridCoord.z < voxels_per_side.z;
}

void main(void){
	vec4 corners[8];

	color_fs = vec4(0, 1, 0, 1);

    bool adjacentBlocks[6] = {false, false, false, false, false, false};
    int face = 0;

    const ivec3 offsets[6] = {
            ivec3(1,0,0),
            ivec3(-1,0,0),
            ivec3(0,1,0),
            ivec3(0,-1,0),
            ivec3(0,0,1),
            ivec3(0,0,-1),
    };

	if(level == 0){
		const int block_id = int(vertexID_gs[0]);

        const ivec4 descriptor = ArrayLoad(i16vec4, envmap.occupancy_tiles, block_id, i16vec4(-1));
        face = descriptor.w;
		if(descriptor.w == -1){
			return;
		}

        for(int i=0; i<6; i++){
            const ivec3 c4 = ivec3(descriptor) + offsets[i];
            if(isWithinVolumeBounds(c4, ivec3(envmap.frustum_coarse_res[face]))) {
                const ivec3 c6 = c4 >> 2;
                const int s4 = wind3D(c4 & 3, 4);
                const int idx_s6 = c6.x +
                                   c6.y * envmap.frustum_coarser_res[face].x +
                                   c6.z * envmap.frustum_coarser_res[face].x * envmap.frustum_coarser_res[face].y;

                const int idx_s4 = ArrayLoad(int, envmap.coarse_occupancy[face], (idx_s6 << 6 | s4), -1);
                adjacentBlocks[i] = idx_s4 != -1;
            }
        }

        corners[0] = unproject2world(vec3(descriptor.x+0, descriptor.y+0, descriptor.z+0) * 16.0f, face);
        corners[1] = unproject2world(vec3(descriptor.x+1, descriptor.y+0, descriptor.z+0) * 16.0f, face);
        corners[2] = unproject2world(vec3(descriptor.x+0, descriptor.y+1, descriptor.z+0) * 16.0f, face);
        corners[3] = unproject2world(vec3(descriptor.x+1, descriptor.y+1, descriptor.z+0) * 16.0f, face);
        corners[4] = unproject2world(vec3(descriptor.x+0, descriptor.y+0, descriptor.z+1) * 16.0f, face);
        corners[5] = unproject2world(vec3(descriptor.x+1, descriptor.y+0, descriptor.z+1) * 16.0f, face);
        corners[6] = unproject2world(vec3(descriptor.x+0, descriptor.y+1, descriptor.z+1) * 16.0f, face);
        corners[7] = unproject2world(vec3(descriptor.x+1, descriptor.y+1, descriptor.z+1) * 16.0f, face);

	}else if(level == 1){
        const int block_id = int(vertexID_gs[0]);

        const ivec4 descriptor = ArrayLoad(i16vec4, envmap.voxel_tiles, block_id, i16vec4(-1));
        face = descriptor.w;
        if(descriptor.w == -1){
            color_fs = vec4(1, 0, 0, 1);
            return;
        }

        for(int i=0; i<6; i++){
            const ivec3 c2 = ivec3(descriptor) + offsets[i];
            if(isWithinVolumeBounds(c2, ivec3(envmap.frustum_fine_res[face]))) {
                const ivec3 c4 = c2 >> 2;
                const ivec3 c6 = c2 >> 4;
                const int s4 = wind3D(c4 & 3, 4);
                const int s2 = wind3D(c2 & 3, 4);
                const int idx_s6 = c6.x +
                                   c6.y * envmap.frustum_coarser_res[face].x +
                                   c6.z * envmap.frustum_coarser_res[face].x * envmap.frustum_coarser_res[face].y;

                const int idx_s4 = ArrayLoad(int, envmap.coarse_occupancy[face], (idx_s6 << 6 | s4), -1);
                if(idx_s4 != -1){
                    const int idx_s2 = ArrayLoad(int, envmap.fine_occupancy, (idx_s4 << 6 | s2), -1);
                    adjacentBlocks[i] = idx_s2 != -1;
                }
            }
        }

        corners[0] = unproject2world(vec3(descriptor.x+0, descriptor.y+0, descriptor.z+0) * 4.0f, face);
        corners[1] = unproject2world(vec3(descriptor.x+1, descriptor.y+0, descriptor.z+0) * 4.0f, face);
        corners[2] = unproject2world(vec3(descriptor.x+0, descriptor.y+1, descriptor.z+0) * 4.0f, face);
        corners[3] = unproject2world(vec3(descriptor.x+1, descriptor.y+1, descriptor.z+0) * 4.0f, face);
        corners[4] = unproject2world(vec3(descriptor.x+0, descriptor.y+0, descriptor.z+1) * 4.0f, face);
        corners[5] = unproject2world(vec3(descriptor.x+1, descriptor.y+0, descriptor.z+1) * 4.0f, face);
        corners[6] = unproject2world(vec3(descriptor.x+0, descriptor.y+1, descriptor.z+1) * 4.0f, face);
        corners[7] = unproject2world(vec3(descriptor.x+1, descriptor.y+1, descriptor.z+1) * 4.0f, face);

	}else if(level == 2){
        const int block_id = int(vertexID_gs[0]) / 64;

        const ivec4 descriptor = ArrayLoad(i16vec4, envmap.voxel_tiles, block_id, i16vec4(-1));
        face = descriptor.w;
        if(descriptor.w == -1){
            color_fs = vec4(1, 0, 0, 1);
            return;
        }

        const ivec3 subcoords = unwind3D(int(vertexID_gs[0]) % 64, 4);
        const uint64_t mask = ArrayLoad(uint64_t, envmap.voxel_masks, block_id, uint64_t(0));
        if(!checkMask(mask, int(vertexID_gs[0]) % 64)){
			return;
		}

        const ivec3 base = ivec3(descriptor.x, descriptor.y, descriptor.z) * 4 + subcoords;

        for(int i=0; i<6; i++){
            const ivec3 c0 = base + offsets[i];
            if(isWithinVolumeBounds(c0, ivec3(envmap.frustum_voxel_res[face]))) {
                const ivec3 c2 = c0 >> 2;
                const ivec3 c4 = c0 >> 4;
                const ivec3 c6 = c0 >> 6;
                const int s4 = wind3D(c4 & 3, 4);
                const int s2 = wind3D(c2 & 3, 4);
                const int s0 = wind3D(c0 & 3, 4);
                const int idx_s6 = c6.x +
                                   c6.y * envmap.frustum_coarser_res[face].x +
                                   c6.z * envmap.frustum_coarser_res[face].x * envmap.frustum_coarser_res[face].y;
                const int idx_s4 = ArrayLoad(int, envmap.coarse_occupancy[face], (idx_s6 << 6 | s4), -1);
                if(idx_s4 != -1){
                    const int idx_s2 = ArrayLoad(int, envmap.fine_occupancy, (idx_s4 << 6 | s2), -1);
                    if(idx_s2 != -1){
                        const uint64_t mask = ArrayLoad(uint64_t, envmap.voxel_masks, idx_s2, 0);
                        adjacentBlocks[i] = checkMask(mask, s0);
                    }
                }
            }
        }

        corners[0] = unproject2world(base + ivec3(0, 0, 0), face);
        corners[1] = unproject2world(base + ivec3(1, 0, 0), face);
        corners[2] = unproject2world(base + ivec3(0, 1, 0), face);
        corners[3] = unproject2world(base + ivec3(1, 1, 0), face);
        corners[4] = unproject2world(base + ivec3(0, 0, 1), face);
        corners[5] = unproject2world(base + ivec3(1, 0, 1), face);
        corners[6] = unproject2world(base + ivec3(0, 1, 1), face);
        corners[7] = unproject2world(base + ivec3(1, 1, 1), face);

	}else{
        return;
    }

	corners[0] = project2D3D(corners[0]);
	corners[1] = project2D3D(corners[1]);
	corners[2] = project2D3D(corners[2]);
	corners[3] = project2D3D(corners[3]);
	corners[4] = project2D3D(corners[4]);
	corners[5] = project2D3D(corners[5]);
	corners[6] = project2D3D(corners[6]);
	corners[7] = project2D3D(corners[7]);

#if TRIANGLES
    buildTriangles(corners, adjacentBlocks, face);
#else
    buildEdges(corners);
#endif

}
