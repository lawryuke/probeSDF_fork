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

layout(location = 0) in vec2 position;
out vec2 texCoords;

uniform mat4 transform;

void main(void) {
	texCoords = vec2(position.x*0.5+0.5, position.y*0.5+0.5);
	gl_Position = transform * vec4(position, 0.0, 1.0);
}


