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
//-- #extension GL_ARB_bindless_texture : enable

#include "../common/GLSLDefines.h"
#include "../common/HandleTypes.h"

//-- layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

/*-- layout(binding=0) uniform --*/ sampler2DMS fbo;
uniform uint64_t dstIMG;
uniform int samples;

void main(){

    vec4 color = vec4(0);
    for(int i=0; i<samples; i++){
        color += texelFetch(fbo, ivec2(gl_GlobalInvocationID), i);
    }

    color /= samples;

    imageStore(image2D(dstIMG), ivec2(gl_GlobalInvocationID), color);
}