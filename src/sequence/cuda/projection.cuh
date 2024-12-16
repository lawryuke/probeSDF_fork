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

#ifndef MYPROJECT_PROJECTION_CUH
#define MYPROJECT_PROJECTION_CUH

__device__ inline bool rayVSbox(float3 base, float3 ray_inv, float3 minCorner, float3 maxCorner, float& tmin, float& tmax) {
    float tx1 = (minCorner.x - base.x) * ray_inv.x;
    float tx2 = (maxCorner.x - base.x) * ray_inv.x;

    tmin = min(tx1, tx2);
    tmax = max(tx1, tx2);

    float ty1 = (minCorner.y - base.y) * ray_inv.y;
    float ty2 = (maxCorner.y - base.y) * ray_inv.y;

    tmin = max(tmin, min(ty1, ty2));
    tmax = min(tmax, max(ty1, ty2));

    float tz1 = (minCorner.z - base.z) * ray_inv.z;
    float tz2 = (maxCorner.z - base.z) * ray_inv.z;

    tmin = max(tmin, min(tz1, tz2));
    tmax = min(tmax, max(tz1, tz2));

    return tmax >= max(0.0f, tmin);
}

const int PROJECTION_OPENCV = 1;
const int PROJECTION_FOURDVIEW = 2;

__device__ inline float2 toNDC(
        const Cuda_PerCamInputData& perCamData,
        float2 Pixel, const bool undistort) {//coords in [0, image_size] returns in [-1, 1]

    switch(perCamData.PROJECTION_MODEL){
        case PROJECTION_FOURDVIEW:
        {
            float fx = perCamData.K.x;
            float fy = perCamData.K.y;
            float cx = perCamData.K.z;
            float cy = perCamData.K.w;
            float k1 = perCamData.distortion1.x;
            float k2 = perCamData.distortion1.y;
            float cx_dist = perCamData.distortion1.z;
            float cy_dist = perCamData.distortion1.w;

            if(undistort){
                float dxl = Pixel.x - cx_dist;
                float dyl = Pixel.y - cy_dist;
                // rd = ru * (1 + k1 * ru2 + k2 * ru4)
                float rd = sqrt(dxl*dxl + dyl*dyl) / 1000.0f;
                float ru = rd;
                for(int i=0; i<10; i++){//Newton's method
                    float ru2 = ru*ru;
                    float ru3 = ru*ru2;
                    float ru4 = ru2*ru2;
                    float f = ru * (1.0f + k1*ru2 + k2*ru4) - rd;
                    float fprime = 1.0f + 3.0f*k1*ru2 + 4.0f*k2*ru3;
                    ru -= f / fprime;
                }

                Pixel = make_float2(cx_dist, cy_dist) + make_float2(dxl, dyl) * ru / fmaxf(rd, 1.0E-6f);//Avoid division by zero
            }

            return make_float2(Pixel.x - cx, Pixel.y - cy) / make_float2(fx, fy);
        }
        case PROJECTION_OPENCV: {
            float fx = perCamData.K.x;
            float fy = perCamData.K.y;
            float cx = perCamData.K.z;
            float cy = perCamData.K.w;
            float k1 = perCamData.distortion1.x;
            float k2 = perCamData.distortion1.y;

            float x_distorted = (Pixel.x - cx) / fx;
            float y_distorted = (Pixel.y - cy) / fy;
            float2 coordsNDC = make_float2(x_distorted, y_distorted);

            if(undistort){
                float rDist = sqrt(x_distorted*x_distorted + y_distorted*y_distorted);
                float r = rDist;
                for(int i=0; i<10; i++){//Newton's method
                    float r2 = r*r;
                    float f = r * ( 1.0f + r2 * (k1 + r2 * k2)  ) - rDist;
                    float fprime = 1.0f + r2 * (3.0f * k1 + r2 * 5.0f * k2);
                    r -= f / fprime;
                }
                float s = r / fmaxf(rDist, 1.0E-6f);
                coordsNDC *= s;
            }

            return coordsNDC;
        }
        default:
        {
            return make_float2(0.0f);
        }
    }

};

__device__ inline float3 unproject(
        const Cuda_PerCamInputData& perCamData,
        float2 coords){
    float3 r = make_float3(coords, 1);
    // compute R.T @ r
    float3 p = make_float3(
            dot(perCamData.R0, r),
            dot(perCamData.R1, r),
            dot(perCamData.R2, r));
    return normalize(p);
}

__device__ inline float2 project(
        const Cuda_PerBatchInputData& perBatchData,
        const Cuda_PerCamInputData& perCamData, float3 wsCoords, float& depth){
    float fx = perCamData.K.x;
    float fy = perCamData.K.y;
    float cx = perCamData.K.z;
    float cy = perCamData.K.w;
    float k1 = perCamData.distortion1.x;
    float k2 = perCamData.distortion1.y;
    float cx_dist = perCamData.distortion1.z;
    float cy_dist = perCamData.distortion1.w;

    float3 toPoint = wsCoords - perCamData.camCenter;
    float3 p = perCamData.R0 * toPoint.x + perCamData.R1 * toPoint.y + perCamData.R2 * toPoint.z;
    float2 NDCPixel = make_float2(p.x, p.y) / p.z;
    depth = p.z;

    const bool distort = !perCamData.RemoveDistortion;

    switch(perCamData.PROJECTION_MODEL){
        case PROJECTION_FOURDVIEW:
        {
            NDCPixel = make_float2(fx * NDCPixel.x + cx, fy * NDCPixel.y + cy);

            if(distort){
                float dx = (NDCPixel.x - cx_dist) / 1000.0f;
                float dy = (NDCPixel.y - cy_dist) / 1000.0f;

                float r2 = dx*dx + dy*dy;
                float l = 1.0 + r2 * (k1 + r2 * k2);

                //Distorted coordinates
                float x_predicted = cx_dist + dx * l * 1000.0f;
                float y_predicted = cy_dist + dy * l * 1000.0f;

                NDCPixel = make_float2(x_predicted, y_predicted);
            }
            break;
        }
        case PROJECTION_OPENCV: {
            if(distort){
                float r2 = NDCPixel.x * NDCPixel.x + NDCPixel.y * NDCPixel.y;
                float l = 1.0f + r2 * (k1 + r2 * k2);
                NDCPixel *= l;
            }
            NDCPixel = make_float2(fx * NDCPixel.x + cx, fy * NDCPixel.y + cy);
            break;
        }
    }

    return NDCPixel / float(1 << perCamData.ImageLOD);
};

struct RayData{
    short2 pixelCoords;
    float3 ray;
    float3 camCenter;
};

struct TileDescriptor2D{
    short2 tileCoords;//coordinates of the tile in the image
    int16_t foregroundPixelCount;//number of actual foreground pixels in the tile
    int16_t camIndex;//index of the camera
};

__inline__ __device__ RayData computeRayDataSparse(
        const Cuda_PerCamInputData& perCamData,
        const int tile_id, const int2 localID) {
    RayData rayData;

    const int descriptor_id = perCamData.tile_descriptor_offset + tile_id;
    const TileDescriptor2D tileDescriptor = ((TileDescriptor2D*)perCamData.tileDescriptors2D)[descriptor_id];

    const int2 pixelCoords = make_int2(tileDescriptor.tileCoords.x, tileDescriptor.tileCoords.y) * 8 + localID;
    rayData.pixelCoords = make_short2(pixelCoords.x, pixelCoords.y);

    const float2 uv = (make_float2(pixelCoords) + 0.5f) * float(1 << perCamData.ImageLOD);
    const float2 ndcCoords = toNDC(perCamData, uv, true);
    rayData.ray = unproject(perCamData, ndcCoords);
    rayData.camCenter = perCamData.camCenter;

    return rayData;
}

__inline__ __device__ RayData computeRayDataDense(
        const Cuda_PerCamInputData& perCamData,
        const int2 pixelCoords) {

    RayData rayData;
    rayData.pixelCoords = make_short2(pixelCoords.x, pixelCoords.y);
    const float2 uv = (make_float2(pixelCoords) + 0.5f) * float(1 << perCamData.ImageLOD);
    const float2 ndcCoords = toNDC(perCamData, uv, perCamData.RemoveDistortion==0);
    rayData.ray = unproject(perCamData, ndcCoords);
    rayData.camCenter = perCamData.camCenter;
    return rayData;
}

#endif //MYPROJECT_PROJECTION_CUH
