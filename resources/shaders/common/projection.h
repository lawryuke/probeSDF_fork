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

#ifndef PROJECTION_H
#define PROJECTION_H

#include "./GLSLDefines.h"

#include "SceneUniforms.h"

const int UNKNOWN_PROJECTION = 0;
const int PROJECTION_OPENCV = 1;
const int PROJECTION_FOURDVIEW = 2;

ivec2 getImageSize(int camIndex, int LOD){
    ivec4 distortion2 = sceneUniforms.cameraData[camIndex].distortion2;
    ivec2 image_size = ivec2(distortion2.z, distortion2.w);
    return image_size >> LOD;
}

bool isInsideSpot(vec2 pixelCoords, int camIndex, int LOD){
    const ivec4 distortion2 = sceneUniforms.cameraData[camIndex].distortion2;

    const int numSpots = distortion2.x;
    const int firstSpot = distortion2.y;

    for(int i=0; i<numSpots; i++){
        vec4 spot = ((vec4*)sceneUniforms.spotsBuffer.ptr)[firstSpot + i];

        float dx = pixelCoords.x * (1<<LOD) - spot.x;
        float dy = pixelCoords.y * (1<<LOD) - spot.y;
        float r2 = dx*dx+dy*dy;

        if(r2 < spot.z*spot.z){
            return true;
        }
    }

    return false;
}

vec2 toPixels(vec2 NDCPixel, int camIndex, int LOD, bool distort) {
	vec4 K = sceneUniforms.cameraData[camIndex].K;
	vec4 distortion1 = sceneUniforms.cameraData[camIndex].distortion1;
    ivec4 distortion2 = sceneUniforms.cameraData[camIndex].distortion2;
	
	switch(sceneUniforms.PROJECTION_MODEL){
		case PROJECTION_FOURDVIEW:
		{
			float fx = K.x;
			float fy = K.y;
			float cx = K.z;
			float cy = K.w;
			float k1 = distortion1.x;
			float k2 = distortion1.y;
			float cx_dist = distortion1.z;
			float cy_dist = distortion1.w;
			
			NDCPixel = vec2(fx * NDCPixel.x + cx, fy * NDCPixel.y + cy);
			
			if(distort){
				float dx = (NDCPixel.x - cx_dist) / 1000.0f;
				float dy = (NDCPixel.y - cy_dist) / 1000.0f;
			
				float r2 = dx*dx + dy*dy;
				float l = 1.0 + r2 * (k1 + r2 * k2);
			
				//Distorted coordinates
				float x_predicted = cx_dist + dx * l * 1000.0f;
				float y_predicted = cy_dist + dy * l * 1000.0f;
				
				NDCPixel = vec2(x_predicted, y_predicted);
			}
				break;
		}
		case PROJECTION_OPENCV: {
			float fx = K.x;
			float fy = K.y;
			float cx = K.z;
			float cy = K.w;
			float k1 = distortion1.x;
			float k2 = distortion1.y;
			
			if(distort){
				float r2 = NDCPixel.x * NDCPixel.x + NDCPixel.y * NDCPixel.y;
				float l = 1.0 + r2 * (k1 + r2 * k2);
				NDCPixel *= l;
			}
			
			NDCPixel = vec2(fx * NDCPixel.x + cx, fy * NDCPixel.y + cy);
			break;
		}
	}

    const vec2 true_img_size = vec2(distortion2.z, distortion2.w);
    const vec2 img_size = getImageSize(camIndex, LOD);

	return NDCPixel * img_size / true_img_size;
}

vec2 toNDC(vec2 Pixel, int camIndex, bool undistort) {//coords in [0, image_size] returns in [-1, 1]
	vec4 K = sceneUniforms.cameraData[camIndex].K;
    vec4 distortion1 = sceneUniforms.cameraData[camIndex].distortion1;
    ivec4 distortion2 = sceneUniforms.cameraData[camIndex].distortion2;

	switch(sceneUniforms.PROJECTION_MODEL){
		case PROJECTION_FOURDVIEW:
		{
			float fx = K.x;
			float fy = K.y;
			float cx = K.z;
			float cy = K.w;
			float k1 = distortion1.x;
			float k2 = distortion1.y;
			float cx_dist = distortion1.z;
			float cy_dist = distortion1.w;
			
			if(undistort){
				float dxl = Pixel.x - cx_dist;
				float dyl = Pixel.y - cy_dist;
				// rd = ru * (1 + k1 * ru2 + k2 * ru4)
				float rd = sqrt(dxl*dxl + dyl*dyl) / 1000.0;
				float ru = rd;
				for(int i=0; i<5; i++){//Newton's method
					float ru2 = ru*ru;
					float ru3 = ru*ru2;
					float ru4 = ru2*ru2;
					float f = ru * (1.0 + k1*ru2 + k2*ru4) - rd;
					float fprime = 1.0 + 3.0*k1*ru2 + 4*k2*ru3;
					ru -= f / fprime;
				}
				
				Pixel = vec2(cx_dist, cy_dist) + vec2(dxl, dyl) * ru / max(rd, 1.0E-6f);//Avoid division by zero
			}

			return vec2(Pixel.x - cx, Pixel.y - cy) / vec2(fx, fy);
		}
		case PROJECTION_OPENCV: {
			float fx = K.x;
			float fy = K.y;
			float cx = K.z;
			float cy = K.w;
			float k1 = distortion1.x;
			float k2 = distortion1.y;
		
			float x_distorted = (Pixel.x - cx) / fx;
			float y_distorted = (Pixel.y - cy) / fy;
			vec2 coordsNDC = vec2(x_distorted, y_distorted);
		
			if(undistort){
				float rDist = sqrt(x_distorted*x_distorted + y_distorted*y_distorted);
				float r = rDist;
				for(int i=0; i<5; i++){//Newton's method
					float r2 = r*r;
					float f = r * ( 1.0 + r2 * (k1 + r2 * k2)  ) - rDist;
					float fprime = 1.0 + r2 * (3.0 * k1 + r2 * 5.0 * k2);
					r -= f / fprime;
				}
				float s = r / max(rDist, 1.0E-6f);
				coordsNDC *= s;
			}
		
			return coordsNDC;
		}
		default:
		{
		
			return vec2(0);
		}
	}
	
	
};


vec3 project(vec3 position, int camIndex){
	vec3 p = vec4(position, 1.0) * sceneUniforms.cameraData[camIndex].cameraTransform;
	return p;
}

mat3 getCamRotation(int camIndex){
	return transpose(mat3(sceneUniforms.cameraData[camIndex].cameraTransform));
}

vec3 unproject(vec2 coords, float depth, int camIndex){
	mat3x4 M = sceneUniforms.cameraData[camIndex].cameraTransform;
	mat4x3 Minv = mat4x3(mat3(M));
	vec3 T = vec3(M[0][3], M[1][3], M[2][3]);
	Minv[3] = - mat3(Minv) * T;
	vec3 p = Minv * vec4(coords * depth, depth, 1.0f);
	return p;
}

vec3 unproject(vec2 coords, int camIndex){
	mat3x4 M = sceneUniforms.cameraData[camIndex].cameraTransform;
	mat4x3 Minv = mat4x3(mat3(M));
	vec3 p = Minv * vec4(coords, 1.0f, 0.0f);
	return normalize(p);
}

vec3 getCamCenter(int camIndex){
	mat3x4 M = sceneUniforms.cameraData[camIndex].cameraTransform;
	vec3 T = vec3(M[0][3], M[1][3], M[2][3]);
	return -mat3(M) * T;
}

vec3 getForwardVec(int camIndex){
	return vec3(sceneUniforms.cameraData[camIndex].cameraTransform[2]);
}

vec2 toPixels(vec2 NDCPixel, int camIndex, int LOD) {
	return toPixels(NDCPixel, camIndex, LOD, true);
}

bool isInsideImageRange(vec2 pixelUV, vec2 image_size) {
	return pixelUV.x > 0.0f && pixelUV.x < image_size.x-1.0f && pixelUV.y > 0.0f && pixelUV.y < image_size.y-1.0f;
}
bool isInsideImageRange(vec2 pixelUV, vec2 image_size, float margin) {
	return pixelUV.x > margin && pixelUV.x < image_size.x-margin && pixelUV.y > margin && pixelUV.y < image_size.y - margin;
}

vec2 project_distort(vec3 position, int camIndex, int LOD, ___out float depth, bool distort){//returns the coords in the [0, 1] reference frame
	vec3 p = project(position, camIndex);
	depth = p[2];
	p /= depth;
	vec2 image_size = getImageSize(camIndex, LOD);
	return toPixels(vec2(p), camIndex, LOD, distort) / image_size;
}

ivec2 distort_tex_coords(vec2 coords,
	int camIndex, 
	int LOD,
	bool distort) {//coords in [0, 1] returns in [0, 1]
	
	vec2 image_size = getImageSize(camIndex, 0);
	
	coords = toPixels(toNDC(coords * image_size, camIndex, false), camIndex, 0, distort);
	coords = clamp(coords, vec2(0.5f), image_size - 0.5f);
	return ivec2(coords) >> LOD;
}

mat2 distortionJacobian(vec2 ab, int camIndex){
	// derivatives of the distortion function with respect to is argument
	float x = ab.x;
	float y = ab.y;

	vec4 distortion1 = sceneUniforms.cameraData[camIndex].distortion1;
	float k1 = distortion1.x;
	float k2 = distortion1.y;

	float dx, dy;

	switch(sceneUniforms.PROJECTION_MODEL){
		case PROJECTION_FOURDVIEW:
		{
			float cx_dist = distortion1.z;
			float cy_dist = distortion1.w;

			dx = (x - cx_dist) / 1000.0f;
			dy = (y - cy_dist) / 1000.0f;
			break;
		}
		case PROJECTION_OPENCV: {
			dx = x;
			dy = y;
			break;
		}
		default:
			break;
	}

	float dx2 = dx*dx;
	float dy2 = dy*dy;
	float dxy = dx*dy;
	float r2 = dx2 + dy2;
	float l = 1.0f + r2 * (k1 + r2 * k2);
	float two_dl = 2.0f * (k1 + 2.0f*r2*k2);

	float a = l + dx2*two_dl;
	float b = l + dy2*two_dl;
	float c = dxy*two_dl;

	mat2 DistMat = mat2(a, c, c, b);

	return DistMat;
}


mat2 KMatJacobian(int camIndex){
	vec4 K = sceneUniforms.cameraData[camIndex].K;
	float fx = K.x;
	float fy = K.y;
	mat2 KMat = mat2(fx, 0, 0, fy);
	return KMat;
}

mat2 toPixelJacobian(vec2 ndc, int camIndex){
	// ( dU / dndc.x dU / dndc.y )
	// ( dV / dndc.x dV / dndc.y )
	mat2 J;

	vec4 K = sceneUniforms.cameraData[camIndex].K;
	mat2 KMat = KMatJacobian(camIndex);

	switch(sceneUniforms.PROJECTION_MODEL){
		case PROJECTION_FOURDVIEW:
		{
			float fx = K.x;
			float fy = K.y;
			float cx = K.z;
			float cy = K.w;
			mat2 DistMat = distortionJacobian(ndc * vec2(fx, fy) + vec2(cx, cy), camIndex);
			J = DistMat * KMat;
			break;
		}
		case PROJECTION_OPENCV: {
			mat2 DistMat = distortionJacobian(ndc, camIndex);
			J = KMat * DistMat;
			break;
		}
		default:
			break;
	}

	return J;
}


mat4x2 KMatJacobianParams(vec2 ab){
	// Derivatives of the K matrix multiplication K * vec3(ab, 1) with respect to fx, fy, cx, cy
	return mat4x2(vec2(ab.x, 0), vec2(0, ab.y), vec2(1, 0), vec2(0, 1));
}

mat2 distortionJacobianParams(vec2 ab, int camIndex){
	// Derivatives of the distortion function with respect to k1 and k2

	switch(sceneUniforms.PROJECTION_MODEL){
		case PROJECTION_FOURDVIEW:
		{
			vec4 distortion1 = sceneUniforms.cameraData[camIndex].distortion1;
			float cx_dist = distortion1.z;
			float cy_dist = distortion1.w;
			ab = (ab - vec2(cx_dist, cy_dist)) / 1000.0f;
			float r2 = dot(ab, ab);
			return mat2(ab, ab*r2) * r2 * 1000.0f;
		}
		case PROJECTION_OPENCV: {
			float r2 = dot(ab, ab);
			return mat2(ab, ab*r2) * r2;
		}
	}
	return mat2(0);
}

mat3 unprojectJacobian(vec2 ndc, float depth, int camIndex, int LOD) {
	mat3 J;

	float x = ndc.x;
	float y = ndc.y;
	float z = depth;

	mat3 DivMatInv = mat3(
			z,   0,   0,
			0,   z,   0,
			x,   y,   1
		);

	vec4 K = sceneUniforms.cameraData[camIndex].K;
	vec4 distortion1 = sceneUniforms.cameraData[camIndex].distortion1;
	ivec4 distortion2 = sceneUniforms.cameraData[camIndex].distortion2;

	switch(sceneUniforms.PROJECTION_MODEL){
		case PROJECTION_FOURDVIEW:
		{
			float fx = K.x;
			float fy = K.y;
			float cx = K.z;
			float cy = K.w;
			float k1 = distortion1.x;
			float k2 = distortion1.y;
			float cx_dist = distortion1.z;
			float cy_dist = distortion1.w;


			mat3 KMatInv = mat3(
						1.0f/fx, 0,       0,
						0,       1.0f/fy, 0,
						0,       0,       1
					);

			x = fx * x + cx;
			y = fy * y + cy;

			float dx = (x - cx_dist) / 1000.0f;
			float dy = (y - cy_dist) / 1000.0f;

			float dx2 = dx*dx;
			float dy2 = dy*dy;
			float dxy = dx*dy;
			float r2 = dx2 + dy2;
			float l = 1.0f + r2 * (k1 + r2 * k2);
			float two_dl = 2.0f * (k1 + 2.0f*r2*k2);

			float a = l + dx2*two_dl;
			float b = l + dy2*two_dl;
			float c = dxy*two_dl;
			float invD = 1.0f / (a*b-c*c);

			mat3 DistMatInv = mat3(
					b*invD,  -c*invD, 0,
					-c*invD, a*invD,  0,
					0,       0,       1
			);

			J = DivMatInv * KMatInv * DistMatInv;
			break;
		}
		case PROJECTION_OPENCV: {
			float fx = K.x;
			float fy = K.y;
			float k1 = distortion1.x;
			float k2 = distortion1.y;

			float x2 = x*x;
			float y2 = y*y;
			float xy = x*y;
			float r2 = x2 + y2;
			float l = 1.0f + r2 * (k1 + r2 * k2);
			float two_dl = 2.0f * (k1 + 2.0f*r2*k2);

			float a = l + x2*two_dl;
			float b = l + y2*two_dl;
			float c = xy*two_dl;
			float invD = 1.0f / (a*b-c*c);

			mat3 DistMatInv = mat3(
					b*invD,  -c*invD, 0,
					-c*invD, a*invD,  0,
					0,       0,       1
			);

			mat3 KMatInv = mat3(
						1.0f/fx, 0,       0,
						0,       1.0f/fy, 0,
						0,       0,       1
					);

			J = DivMatInv * DistMatInv * KMatInv;
			break;
		}
		default:
			break;
	}

	return J; // glm::transpose(R) * J;
}

#endif /* PROJECTION_H */
