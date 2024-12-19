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

uniform uint64_t srcIMG;
uniform uint64_t dstIMG;
uniform int samples;

void main(){

    /*-- layout(rgba16f) --*/ restrict image2D src = /*-- layout(rgba16f) --*/ image2D(srcIMG);

    ivec2 offsets[4] = {ivec2(+1, 0),
                        ivec2(-1, 0),
                        ivec2(0, +1),
                        ivec2(0, -1)};


    vec4 C0 = imageLoad(src, ivec2(gl_GlobalInvocationID));

    if(C0.w == 0.0f){
        float weights = 0.0f;
        vec4 c = vec4(0.0f);

        int n=0;
        const int L = 3;
        for(int i=-L; i<=L; i++){
            for(int j=-L; j<=L; j++){
                vec4 color = imageLoad(src, ivec2(gl_GlobalInvocationID) + ivec2(i, j));
                float weight = exp(-(i*i+j*j) * 0.2f);
                c += color * weight;
                n++;
            }
        }

        if(c.w > 0){
            C0 = c / c.w;
        }
    }else{
        C0 /= C0.w;
    }

    imageStore(image2D(dstIMG), ivec2(gl_GlobalInvocationID), C0);
}