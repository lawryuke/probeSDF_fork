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

/*
 * SDF.h
 *
 *  Created on: 6 févr. 2023
 *      Author: Briac
 */

#ifndef COMMON_SDF_H_
#define COMMON_SDF_H_

#include "./GPUCommonTypes.h"
#include "SceneUniforms.h"
#include "SparseGridCommon.h"

float Dtsdf2Alpha(float next_tsdf, float previous_tsdf, float density,
		___out float Dnext_tsdf, ___out float Dprevious_tsdf, ___out float Ddensity){
	const float s = density;
	const float a = exp(-s * next_tsdf);
	const float b = exp(-s * previous_tsdf);

	float alpha;
	if(previous_tsdf > next_tsdf){
		const float inv = 1.0f / (1.0f + a);
		alpha = (1.0f + b) * inv;

		const float k1 = a * alpha * inv;
		const float k2 = b * inv;

		Dnext_tsdf = s * k1;
		Dprevious_tsdf = -s * k2;
		Ddensity = next_tsdf * k1 - previous_tsdf * k2;
	}else{
		alpha = 1.0f;

		Dnext_tsdf = 0.0f;
		Dprevious_tsdf = 0.0f;
		Ddensity = 0.0f;
	}

	return alpha;
}


#endif /* COMMON_SDF_H_ */
