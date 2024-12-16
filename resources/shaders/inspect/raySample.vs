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

#version 460 core

layout(location = 0) in ivec4 depthTileDescriptor;

out ivec4 depthTileDescriptor_gs;

void main(void){

	depthTileDescriptor_gs = depthTileDescriptor;
	gl_Position = vec4(0.0f, 0.0f, 0.0f, 1.0f);	
	
}