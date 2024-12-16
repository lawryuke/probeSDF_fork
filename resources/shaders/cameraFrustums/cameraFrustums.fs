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
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/GPUCommonTypes.h"

___out vec4 out_Color;

___flat ___in int camID;
___in float visibility;

uniform int selectedCamera;
uniform int SelectedDepthMap;
uniform ivec4 activeCameras0;
uniform ivec4 activeCameras1;
uniform ivec4 activeCameras2;
uniform ivec4 activeCameras3;

void main(void){

	if(visibility < 0.95f){
		___discard;
	}

    const ivec4 activeCams[4] = {activeCameras0, activeCameras1, activeCameras2, activeCameras3};
    const bool camActive = isCameraActive(activeCams[camID / 128], camID % 128);

	
	float intensity = 1.0f;
	if(!camActive){
		intensity = 0.5f;
	}
	
	if(camID == selectedCamera){
		out_Color = vec4(0, intensity, 0, 1);
	}else if(camID == SelectedDepthMap){
		out_Color = vec4(0, 0, 1, 1);
	}else{
		out_Color = vec4(intensity, 0, 0, 1);
	}

//    out_Color = vec4(0, 0, 0, 1);
}
