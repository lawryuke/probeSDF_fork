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

#ifndef COMMON_EXPOSURE_H_
#define COMMON_EXPOSURE_H_

#include "SceneUniforms.h"

vec3 gammaCorrection(vec3 C, ___out vec3 derivative){
//	derivative = vec3(1.0f);
//	return C;

	const float gamma = 2.2f;
	const float gammaInv = 1.0f / gamma;

	C = clamp(C, vec3(0), vec3(1));
	vec3 C2 = pow(C, vec3(gammaInv));

	derivative = gammaInv * C2 / (C + vec3(1.0E-8f));

	return C2;// gamma correct
}

/* https://seblagarde.files.wordpress.com/2015/07/course_notes_moving_frostbite_to_pbr_v32.pdf */
vec3 accurateSRGBToLinear(const vec3 sRGBCol) {
	vec3 linearRGBLo = sRGBCol / 12.92f;
	vec3 linearRGBHi = pow((sRGBCol + 0.055f) / 1.055f, vec3(2.4f));
//	vec3 linearRGB = ( sRGBCol <= 0.04045) ? linearRGBLo : linearRGBHi;
	vec3 linearRGB = mix(linearRGBHi, linearRGBLo, lessThanEqual(sRGBCol, vec3(0.04045f)));
	return linearRGB;
}

vec3 accurateLinearToSRGB(const vec3 linearCol) {
	vec3 sRGBLo = linearCol * 12.92f;
	vec3 sRGBHi = pow( abs(linearCol), vec3(1.0f/2.4f)) * 1.055f - 0.055f;
//	vec3 sRGB = (linearCol <= 0.0031308f) ? sRGBLo : sRGBHi;
	vec3 sRGB = mix(sRGBHi, sRGBLo, lessThanEqual(linearCol, vec3(0.0031308f)));
	return sRGB;
}

vec3 gammaCorrection(vec3 C){
	vec3 d;
	return gammaCorrection(C, d);
}

vec3 xyz2rgb(vec3 xyz){

//	float r =  3.2404542*xyz.x - 1.5371385*xyz.y - 0.4985314*xyz.z;
//	float g = -0.9692660*xyz.x + 1.8760108*xyz.y + 0.0415560*xyz.z;
//	float b =  0.0556434*xyz.x - 0.2040259*xyz.y + 1.0572252*xyz.z;
//
//	vec3 rgb = vec3(r, g, b);
//
//	vec3 C = mix(1.055f * pow(rgb, vec3(0.41666f)) - 0.055f, 12.92f * rgb, lessThan(abs(rgb), vec3(0.0031308f)));

	vec3 C = pow(xyz, vec3(1.0f / 2.2f));

//	C = C * transpose(mat3(
//				vec3( 1.8401307f,  -0.721906f,  -1.2373873f),
//				vec3(-1.5926915f, 0.96111846f, -0.35716128f),
//				vec3( 0.7797866f, 0.55253637f,   2.500485f)
//			));

//	C = C * transpose(mat3(
//				vec3( 1.3f,  0.0f,  0.0f),
//				vec3( 0.0f, 1.1f, 0.0f),
//				vec3( 0.0f, 0.0f, 1.1f)
//			));


	return C;
}

bvec3 isSaturated(vec3 C){
	return lessThan(C, vec3(1.0f / 255.0f)) || greaterThan(C, vec3(254.0f / 255.0f));
}

const float softplus_beta = 2.0f;
vec3 softplus(const vec3 value){
	const vec3 e = exp(value * softplus_beta);
	const bvec3 big = greaterThan(value * softplus_beta, vec3(20.0f));
	return mix((1.0f / softplus_beta) * log(1.0f + e), value, big);
}
vec3 softplus(const vec3 value, ___out vec3 dsoftplus){
	const vec3 e = exp(value * softplus_beta);
	const bvec3 big = greaterThan(value * softplus_beta, vec3(20.0f));
	dsoftplus = mix(e / (1.0f + e), vec3(1.0f), big);
	return mix((1.0f / softplus_beta) * log(1.0f + e), value, big);
}
vec3 inverse_softplus(const vec3 value){
	return (1.0f / softplus_beta) * log(exp(value * softplus_beta) - 1.0f);
}


#endif /* COMMON_EXPOSURE_H_ */
