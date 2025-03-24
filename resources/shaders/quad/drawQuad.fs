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
//-- #extension GL_KHR_shader_subgroup_clustered : enable
//-- #extension GL_NV_gpu_shader_fp64 : 				enable
//-- #extension GL_NV_shader_atomic_float64 : 		enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "../common/GPUCommonTypes.h"

___in vec2 tex_coords;

uniform int viewpoint;
uniform int displayMode;
uniform vec2 CursorNDCPos;
uniform float BrushRadius;
uniform int RemoveDistortion;
uniform int doNotUseOriginalImage;
uniform ivec2 mousePos;

uniform int SparseMode;
uniform int tile_descriptor_offset;
uniform int tile_buffer_offset;

uniform uint64_t handle_I0; // Cinf_Tinf
uniform uint64_t handle_I1; // Lo_Tinf
uniform uint64_t handle_I2; // dLoss_dCinf_Tinf
uniform uint64_t handle_I3; // envmap_Cinf_Tinf
uniform uint64_t handle_I4; // envmap_dLoss_dCinf_Tinf
uniform uint64_t handle_I5; // envmap_distortion

uniform uint64_t handle_bg_shadowmap;

/*-- layout(origin_upper_left, pixel_center_integer) in --*/ vec4 gl_FragCoord;
//-- layout(binding = 0, std430) restrict writeonly buffer Block{
	vec4 mouseData;
//-- };

___out vec4 out_Color;

#include "../common/Exposure.h"
#include "../common/projection.h"
#include "../common/SparseGridCommon.h"

const int ORIGINAL_IMAGE = 0;
const int BACKGROUND = 1;
const int SEGMENTED_IMAGE = 2;
const int DONT_CARE_MASK_EDITION = 3;
const int FINAL_COLOR = 4;
const int CINF = 5;
const int TINF = 6;
const int DLoss_DCinf = 7;
const int DLoss_DTinf = 8;
const int ENVMAP_CINF = 9;
const int ENVMAP_TINF = 10;
const int ENVMAP_DLoss_DCinf = 11;
const int ENVMAP_DLoss_DTinf = 12;
const int Envmap_TotalWeight = 13;
const int Envmap_AverageDepth = 14;
const int Envmap_DepthVariance = 15;
const int Envmap_NormalMap = 16;
const int GEOMETRY = 17;
const int BACKGROUND_SHADOWMAP = 18;
const int BACKGROUND_SHADOWMAP_GRADS = 19;

vec3 colorMapping(vec3 C){
    return C;

    C = C.bgr * 255.0f; // rgba order, range [0, 1] to [0, 255]
    // mat4 constructor is column by column so we transpose to have it row by row
    mat4 M = transpose(mat4(vec4(1.85286, -0.694529, 0.0671286, -7.79755),
                            vec4(0.0329143, 1.09671, -0.232854, -6.29148),
                            vec4(-0.536437, 0.0557462, 1.54791, -6.39602),
                            vec4(0, 0, 0, 1)));
    C = vec3(M * vec4(C, 1));
    C = 255.0f * pow(C / 255.0f, vec3(1/1.75f));
    return C.bgr / 255.0f;
}

void main(void){

	isampler2D occupancyImage = isampler2D(sceneUniforms.lods[sceneUniforms.SELECTED_LOD].imageData[viewpoint].occupancy.tex);
	sampler2D originalImage = sampler2D(sceneUniforms.lods[sceneUniforms.SELECTED_LOD].imageData[viewpoint].texture.tex);
	sampler2D backgroundImage = sampler2D(sceneUniforms.lods[sceneUniforms.SELECTED_LOD].imageData[viewpoint].background.tex);

    const ivec2 pixelCoords = distort_tex_coords(tex_coords,
										viewpoint, 
										sceneUniforms.SELECTED_LOD,
										RemoveDistortion!=0
									);

    const ivec2 tileCoords = pixelCoords / DEPTHMAP_TILE_WIDTH;
    const ivec2 localTileCoords = pixelCoords % DEPTHMAP_TILE_WIDTH;

	if(displayMode == ORIGINAL_IMAGE){
	
		if(doNotUseOriginalImage > 0 && SparseMode > 0){
			const int depthTileIndex = texelFetch(occupancyImage, tileCoords, 0).x;
			if(depthTileIndex != -1){
				int N = depthTileIndex * DEPTHMAP_TILE_SIZE + localTileCoords.y * DEPTHMAP_TILE_WIDTH + localTileCoords.x;
				
				if(N >= sceneUniforms.lods[sceneUniforms.SELECTED_LOD].tiles2D.size){
					out_Color = vec4(1, 0, 1, 1);
				}else{
					vec3 C = vec3(vec4(ArrayLoad(f16vec4, sceneUniforms.lods[sceneUniforms.SELECTED_LOD].tiles2D, N, f16vec4(0))));
					out_Color = vec4(C, 1.0f);
				}
				
			}else{
				___discard;
			}
		}else{
			vec4 Crgba = f16vec4(texelFetch(originalImage, pixelCoords, 0));
//            if(Crgba.w == 0.0f){
//                ___discard;
//            }

//            out_Color = vec4(Crgba.w, 0, 0, 1);

            out_Color = Crgba;

//            out_Color.r += 4 * Crgba.w * (1.0f - Crgba.w);
//            out_Color.r = float(Crgba.w > 0.99f);

//            if(Crgba.a == 0.0){
//                out_Color = vec4(1,1,1,1);
//            }
		}

        out_Color = vec4(colorMapping(vec3(out_Color)), 1.0f);

    }else if(displayMode == BACKGROUND){
        vec3 C = vec3(texelFetch(backgroundImage, pixelCoords, 0));

//        out_Color = vec4(C, 1.0f);
        out_Color = vec4(colorMapping(C), 1.0f);

	}else if(displayMode == SEGMENTED_IMAGE && SparseMode > 0){
		const int depthTileIndex = texelFetch(occupancyImage, tileCoords, 0).x;
		if(depthTileIndex != -1){
			int N = depthTileIndex * DEPTHMAP_TILE_SIZE + localTileCoords.y * DEPTHMAP_TILE_WIDTH + localTileCoords.x;

			if(N >= sceneUniforms.lods[sceneUniforms.SELECTED_LOD].tiles2D.size){
				out_Color = vec4(1, 0, 1, 1);
			}else{
				vec4 C = vec4(ArrayLoad(f16vec4, sceneUniforms.lods[sceneUniforms.SELECTED_LOD].tiles2D, N, f16vec4(0)));

				out_Color = vec4(C.rgb, 1.0f);
//                out_Color = vec4(C.a, 0, 0, 1.0f);
			}

        }else{
            out_Color = vec4(depthTileIndex, tileCoords, 1);
			___discard;
		}

        out_Color = vec4(colorMapping(vec3(out_Color)), 1.0f);
		
	}else if(displayMode == DONT_CARE_MASK_EDITION){

		vec4 c0 = texture(originalImage, tex_coords);
		vec4 c1 = texture(backgroundImage, tex_coords);
		
		
		float d = distance(vec2(tex_coords.x*2.0-1.0, 1.0-tex_coords.y*2.0), CursorNDCPos);
		
		if(abs(d - BrushRadius) < 0.01*BrushRadius){
			out_Color = vec4(1) - c0;
		}else if(c1.a == 0){
			out_Color = mix(c0, vec4(1, 0, 0, 1), 0.25);
		}else{
			out_Color = c0;
		}
		
		
	} else if(displayMode >= FINAL_COLOR && displayMode <= Envmap_NormalMap) { // Integral
        const int depthTileIndex = SparseMode > 0 ? texelFetch(occupancyImage, tileCoords, 0).x : 0;
        if (depthTileIndex == -1) {
            ___discard;
        }

        int N = 0;
        if (SparseMode > 0) {
            N = (tile_buffer_offset + (depthTileIndex - tile_descriptor_offset)) * DEPTHMAP_TILE_SIZE +
                wind2D(localTileCoords, 8);
            if (N >= sceneUniforms.lods[sceneUniforms.SELECTED_LOD].rendered_color_transmittance.size || N < 0) {
                out_Color = vec4(1, 0, 0, 1);
                return;
            }
        }

        if (displayMode == FINAL_COLOR) {

            if (SparseMode > 0) {
                out_Color = vec4(
                        ArrayLoad(f16vec4, sceneUniforms.lods[sceneUniforms.SELECTED_LOD].rendered_color_transmittance,
                                  N, f16vec4(0.0f)));
            } else {
                out_Color = imageLoad(/*-- layout(rgba16f) --*/ restrict readonly image2D(handle_I1), pixelCoords);
            }
            out_Color.w = 1.0f;

        } else if (displayMode == CINF || displayMode == TINF) {

            vec4 cinf_transmittance;
            if (SparseMode > 0) {
                cinf_transmittance = ArrayLoad(f16vec4,
                                               sceneUniforms.lods[sceneUniforms.SELECTED_LOD].cinf_transmittance, N,
                                               f16vec4(0.0f));
            } else {
                cinf_transmittance = imageLoad(/*-- layout(rgba16f) --*/ restrict readonly image2D(handle_I0),
                                                                         pixelCoords);
            }

            const float transmittance = cinf_transmittance.w;

            if (displayMode == TINF) {//Transmittance
                out_Color = vec4(vec3(transmittance), 1.0);
            } else if (displayMode == CINF) {//Color
                out_Color = vec4(vec3(cinf_transmittance), 1.0f);
            }

        } else if (displayMode == DLoss_DCinf || displayMode == DLoss_DTinf) {

            vec4 dLoss_dLo;
            if (SparseMode > 0) {
                dLoss_dLo = ArrayLoad(f16vec4, sceneUniforms.lods[sceneUniforms.SELECTED_LOD].dLoss_dCinf_transmittance,
                                      N, f16vec4(0.0f));
            } else {
                dLoss_dLo = imageLoad(/*-- layout(rgba16f) --*/ restrict readonly image2D(handle_I2), pixelCoords);
            }

            if (displayMode == DLoss_DCinf) {
                out_Color = vec4(vec3(dLoss_dLo) * 0.4f, 1.0);

//                if(gt.a < 0.99){
//                    out_Color = vec4(sceneUniforms.hyperparameters.OutsideMaskLossWeight,0,0,1);
//                }
            } else {
                out_Color = vec4(max(dLoss_dLo.w, 0.0f), 0, max(-dLoss_dLo.w, 0.0f), 1.0);
            }

        } else if (displayMode == ENVMAP_CINF || displayMode == ENVMAP_TINF) {

            vec4 cinf_transmittance = imageLoad(/*-- layout(rgba16f) --*/ restrict readonly image2D(handle_I3),
                                                                          pixelCoords);
            const float transmittance = cinf_transmittance.w;

            if (displayMode == ENVMAP_TINF) {//Transmittance
                out_Color = vec4(vec3(transmittance), 1.0);
            } else if (displayMode == ENVMAP_CINF) {//Color
                out_Color = vec4(vec3(cinf_transmittance), 1.0f);
            }
        } else if (displayMode == ENVMAP_DLoss_DCinf || displayMode == ENVMAP_DLoss_DTinf) {

            vec4 cinf_transmittance = imageLoad(/*-- layout(rgba16f) --*/ restrict readonly image2D(handle_I4),
                                                                          pixelCoords);
            const float transmittance = cinf_transmittance.w;

            if (displayMode == ENVMAP_DLoss_DTinf) {//Transmittance
                out_Color = vec4(vec3(transmittance), 1.0);
            } else if (displayMode == ENVMAP_DLoss_DCinf) {//Color
                out_Color = vec4(vec3(cinf_transmittance), 1.0f);
            }
        } else if (displayMode >= Envmap_TotalWeight && displayMode <= Envmap_NormalMap) {
            /*-- layout(rgba32f) --*/ restrict image2D hdle = /*-- layout(rgba32f) --*/ restrict image2D(handle_I5);

            vec4 distortion = imageLoad(hdle, pixelCoords);
            const float far = 30;

            if (displayMode == Envmap_TotalWeight) {
                out_Color = vec4(vec3(distortion.x), 1.0);
            } else if (displayMode == Envmap_AverageDepth) {
                out_Color = vec4(vec3(distortion.y / distortion.x / far), 1.0f);
            } else if (displayMode == Envmap_DepthVariance) {
                out_Color = vec4(vec3(sqrt(distortion.z - distortion.y * distortion.y) / distortion.x / far), 1.0f);
            } else if (displayMode == Envmap_NormalMap) {
                const int x = pixelCoords.x, y = pixelCoords.y;
                const ivec2 image_size = getImageSize(viewpoint, sceneUniforms.CURRENT_LOD);
                const vec4 K = sceneUniforms.cameraData[viewpoint].K;
                const float s = 1 << sceneUniforms.CURRENT_LOD;
                const mat3 Kinv = transpose(mat3(
                        vec3(s / K.x, 0.0f, -K.z / K.x),
                        vec3(0.0f, s / K.y, -K.w / K.y),
                        vec3(0.0f, 0.0f, 1.0f)));

                const float depth = distortion.y / distortion.x;
                const vec3 p = Kinv * vec3(x + 0.5f, y + 0.5f, 1.0f) * depth;

                vec3 px = p, nx = p, py = p, ny = p;
                if (pixelCoords.x > 0) {
                    const vec4 v = imageLoad(hdle, ivec2(x - 1, y));
                    const float d = v.y / v.x;
                    nx = Kinv * vec3(x - 0.5f, y + 0.5f, 1.0f) * d;
                }
                if (pixelCoords.x < image_size.x - 1) {
                    const vec4 v = imageLoad(hdle, ivec2(x + 1, y));
                    const float d = v.y / v.x;
                    px = Kinv * vec3(x + 1.5f, y + 0.5f, 1.0f) * d;
                }
                if (pixelCoords.y > 0) {
                    const vec4 v = imageLoad(hdle, ivec2(x, y - 1));
                    const float d = v.y / v.x;
                    ny = Kinv * vec3(x + 0.5f, y - 0.5f, 1.0f) * d;
                }
                if (pixelCoords.y < image_size.y - 1) {
                    const vec4 v = imageLoad(hdle, ivec2(x, y + 1));
                    const float d = v.y / v.x;
                    py = Kinv * vec3(x + 0.5f, y + 1.5f, 1.0f) * d;
                }

                const mat3 Rinv = mat3(sceneUniforms.cameraData[viewpoint].cameraTransform);
                const vec3 N = -Rinv * normalize(cross((px - nx), (py - ny)));

                out_Color = vec4(0.5f * N + 0.5f, 1.0f);

            }
        }
    } else if(displayMode == BACKGROUND_SHADOWMAP){
        /*-- layout(r32f) --*/ restrict image2D hdle = /*-- layout(r32f) --*/ restrict image2D(handle_bg_shadowmap);

        const float x = (float(pixelCoords.x % 8) + 0.5f) / 8.0f;
        const float y = (float(pixelCoords.y % 8) + 0.5f) / 8.0f;
        float bg_shadow = 0.0f;
        bg_shadow += (1.0f-x) * (1.0f-y) * imageLoad(hdle, pixelCoords/8 + ivec2(0,0)).x;
        bg_shadow +=        x * (1.0f-y) * imageLoad(hdle, pixelCoords/8 + ivec2(1,0)).x;
        bg_shadow += (1.0f-x) *        y * imageLoad(hdle, pixelCoords/8 + ivec2(0,1)).x;
        bg_shadow +=        x *        y * imageLoad(hdle, pixelCoords/8 + ivec2(1,1)).x;

        out_Color = vec4(bg_shadow, bg_shadow, bg_shadow, 1.0f);
	} else if(displayMode == BACKGROUND_SHADOWMAP_GRADS){
        const ivec2 image_size = getImageSize(viewpoint, sceneUniforms.CURRENT_LOD);
        const int k = wind2D((pixelCoords + 4) / 8, (image_size.x + 7) / 8 + 1);
        restrict float* ptr = (restrict float*)handle_bg_shadowmap;
        const float g = ptr[k];
        out_Color = vec4(max(g, 0.0f), 0, max(-g, 0.0f), 1.0f);
    }else{
		out_Color = vec4(1, 0, 1, 1);
	}


    if(mousePos == ivec2(gl_FragCoord)) mouseData = out_Color;
//    if(mousePos == ivec2(gl_FragCoord)) mouseData = vec4(pixelCoords, 0, 1);
	out_Color = abs(out_Color);

    if(isInsideSpot(pixelCoords + vec2(0.5f), viewpoint,
                    sceneUniforms.SELECTED_LOD)){
        out_Color.x += 0.2f;
    }

//    out_Color.w = 1.0f;


}
