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


//-- layout(points) in;
//-- layout(line_strip, max_vertices=24) out;

#include </common/projection.h>
#include </common/structsDefs.h>
#include </common/sparseGridUniforms.h>


in ivec4 depthTileDescriptor_gs[];
out vec4 color_fs;

uniform mat4 projectionView;
uniform float depth;
uniform int PROJECTION_TYPE;

uniform ivec2 selectedTile;

uniform mat4 canvas_transform;
uniform int selectedCamIndex;
uniform int RemoveDistortion;

const int PROJECT_ON_2D_CANVAS = 0;
const int PROJECT_ON_3D_CANVAS = 1;

vec4 project2D3D(vec4 ws_pos){
	
	if(PROJECTION_TYPE == PROJECT_ON_2D_CANVAS) {
		float dummy;
		vec2 uv = project_distort(ws_pos.xyz, selectedCamIndex, dummy, RemoveDistortion==0);
		uv = vec2(2.0*uv.x-1.0, 1.0-2.0*uv.y);
		return canvas_transform * vec4(uv, 0, 1);
	} else {//PROJECTION_TYPE == PROJECT_ON_3D_CANVAS
		return projectionView * ws_pos;
	}
}


void buildEdges(vec4 corners[8], int indices[24]){
	for(int i=0; i<12; i++){
		gl_Position = corners[indices[2*i+0]];
		EmitVertex();
		gl_Position = corners[indices[2*i+1]];
		EmitVertex();
		EndPrimitive();
	}
}

vec3 hsv2rgb(vec3 c) {
	vec4 K = vec4(1.0, 2.0 / 3.0, 1.0 / 3.0, 3.0);
	vec3 p = abs(fract(c.xxx + K.xyz) * 6.0f - K.www);
	return c.z * mix(K.xxx, clamp(p - K.xxx, 0.0f, 1.0f), c.y);
}

void main(void){
	ivec4 desc = depthTileDescriptor_gs[0];
	
	ivec2 tileCoords = desc.xy;
	int camIndex = desc.w;
	
	//mat3 J = unprojectJacobian(ndcCoords, z, camIndex);
	//vec3 center = unproject(ndcCoords, z, camIndex);
	
	float eps = 0.025f;
	
	vec2 ndcCenter = toNDC((tileCoords+vec2(0.5f)) * DEPTHMAP_TILE_WIDTH, camIndex);
	
	vec2 ndcCorners[4] = vec2[4](
		toNDC((tileCoords+vec2(eps, eps))     * DEPTHMAP_TILE_WIDTH, camIndex),
		toNDC((tileCoords+vec2(1-eps, eps))   * DEPTHMAP_TILE_WIDTH, camIndex),
		toNDC((tileCoords+vec2(eps, 1-eps))   * DEPTHMAP_TILE_WIDTH, camIndex),
		toNDC((tileCoords+vec2(1-eps, 1-eps)) * DEPTHMAP_TILE_WIDTH, camIndex)
	);
	
	float depths[4] = float[4](
		depth * inversesqrt(dot(ndcCorners[0], ndcCorners[0]) + 1.0f),
		depth * inversesqrt(dot(ndcCorners[1], ndcCorners[1]) + 1.0f),
		depth * inversesqrt(dot(ndcCorners[2], ndcCorners[2]) + 1.0f),
		depth * inversesqrt(dot(ndcCorners[3], ndcCorners[3]) + 1.0f)
	);
	
	float Z = depth * inversesqrt(dot(ndcCenter, ndcCenter) + 1.0f);
	const float fx = cameraData[camIndex].K[0];
	float deltaZ = 1.0f/fx * DEPTHMAP_TILE_WIDTH;
	
	vec3 wsCorners[8] = vec3[8](
		unproject(ndcCorners[0], depths[0], camIndex),
		unproject(ndcCorners[1], depths[1], camIndex),
		unproject(ndcCorners[2], depths[2], camIndex),
		unproject(ndcCorners[3], depths[3], camIndex),
		unproject(ndcCorners[0], depths[0] * (1.0f + deltaZ), camIndex),
		unproject(ndcCorners[1], depths[1] * (1.0f + deltaZ), camIndex),
		unproject(ndcCorners[2], depths[2] * (1.0f + deltaZ), camIndex),
		unproject(ndcCorners[3], depths[3] * (1.0f + deltaZ), camIndex)
	);
	
	float dX = distance(wsCorners[0], wsCorners[1]);
	float dY = distance(wsCorners[0], wsCorners[2]);
	float dZ = Z * deltaZ;
	
	float S1 = dX * dY;
	float S2 = S1 * (1.0f + deltaZ) * (1.0f + deltaZ);
	
	//float V = dZ * (S1 + S2 + sqrt(S1*S2)) / 3.0f; //volume of the frustum
	
	//float V = determinant(mat3(wsCorners[1] - wsCorners[0], 
	//                  wsCorners[2] - wsCorners[0], wsCorners[4] - wsCorners[0]));
	
	//float u = pow(V, 1.0f/3.0f) / (sparseGridUniforms.tile_size * 2.0f);
	float u = dX / (sparseGridUniforms.tile_size * 2.0f);
	
	float lod = clamp(log2(u), 0, 6);
	
	
	const vec4 COLORS[7] = vec4[7](
		vec4(0, 1, 0, 1),
		vec4(1, 0, 0, 1),
		vec4(0, 0, 1, 1),
		vec4(1, 1, 0, 1),
		vec4(1, 0, 1, 1),
		vec4(0, 1, 1, 1),
		vec4(1, 1, 1, 1)
	);
	
	
	color_fs = mix(COLORS[int(floor(lod))], COLORS[int(floor(lod))+1], lod - floor(lod));
	
	if(selectedTile == tileCoords){
		color_fs = vec4(1);
	}
	
	vec4 corners[8] = vec4[8](
		project2D3D(vec4(wsCorners[0], 1.0f)),
		project2D3D(vec4(wsCorners[1], 1.0f)),
		project2D3D(vec4(wsCorners[2], 1.0f)),
		project2D3D(vec4(wsCorners[3], 1.0f)),
		project2D3D(vec4(wsCorners[4], 1.0f)),
		project2D3D(vec4(wsCorners[5], 1.0f)),
		project2D3D(vec4(wsCorners[6], 1.0f)),
		project2D3D(vec4(wsCorners[7], 1.0f))
	);
	
	int indices[24] = int[24](
		0,1,	2,3,	4,5,	6,7,
		0,2,	1,3,	4,6,	5,7,
		0,4,	1,5,	3,7,	2,6
	);
	
	buildEdges(corners, indices);
}
