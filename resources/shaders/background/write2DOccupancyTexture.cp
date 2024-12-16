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
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

//-- layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;

#include "../common/projection.h"

uniform int NumTiles;

void main(void){

	const int tile_index = int(gl_GlobalInvocationID.x);
	if(tile_index < NumTiles && tile_index < sceneUniforms.visualHullData.tileDescriptors2D.size){
		TileDescriptor2D tile = ArrayLoad(TileDescriptor2D, sceneUniforms.visualHullData.tileDescriptors2D, tile_index, default_TileDescriptor2D());

		restrict writeonly iimage2D TileOccupancy = iimage2D(sceneUniforms.visualHullData.handles[tile.camIndex].occupancy.img);

		imageStore(TileOccupancy, tile.tileCoords, ivec4(tile_index, 0, 0, 0));

	}
	
}
