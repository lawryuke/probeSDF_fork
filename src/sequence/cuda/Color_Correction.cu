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

#include "Color_Correction.cuh"

#include <cuda_fp16.h>
#include <mma.h>
#include "Common.cuh"
#include <exception>

using namespace nvcuda;

const int MAX_CAMS = 512;

struct CamIndicesArray {
    int array[MAX_CAMS];
};

__constant__ Cuda_PerBatchInputData perBatchData;
__constant__ Cuda_PerCamInputData perCamData;

__device__ bool inline isInsideSpot(const float2 pixelCoords){

    for(int i=0; i<perCamData.numSpots; i++){
        float4 spot = perBatchData.spots[perCamData.firstSpot + i];

        float dx = pixelCoords.x * (1<<perCamData.ImageLOD) - spot.x;
        float dy = pixelCoords.y * (1<<perCamData.ImageLOD) - spot.y;
        float r2 = dx*dx+dy*dy;

        if(r2 < spot.z*spot.z){
            return true;
        }
    }

    return false;
}


__global__ void __launch_bounds__(CURVE_POINTS) clearGrads(
        const bool resetAdam,
        const CamIndicesArray array) {

    const int camIndex = array.array[blockIdx.x];
    ColorCorrectionData *d = perBatchData.colorCorrection + camIndex;

    float3 &grad = d->curve_grads[threadIdx.x];
    float3 &adam1 = d->curve_adam_g1[threadIdx.x];
    float3 &adam2 = d->curve_adam_g2[threadIdx.x];

    grad = make_float3(0.0f);
    if (resetAdam) {
        adam1 = adam2 = make_float3(0.0f);
    }

    if (threadIdx.x == 0) {
        perBatchData.camera_metrics[camIndex] = float4();
    }

    {
        auto& code = perBatchData.cameraLatentCodes[camIndex];
        code.code_grads[threadIdx.x] = 0.0f;
        code.code_grads[threadIdx.x + 32] = 0.0f;
        if (resetAdam) {
            code.code_adam_g1[threadIdx.x] = code.code_adam_g2[threadIdx.x] = 0.0f;
            code.code_adam_g1[threadIdx.x+32] = code.code_adam_g2[threadIdx.x+32] = 0.0f;
        }
    }

}

__device__ inline float convolve_curve(const float value){
    __shared__ float values[CURVE_POINTS];

    const int n = int(threadIdx.x);
    __syncthreads();
    values[n] = value;
    __syncthreads();

    float c = value;
    float weights = 1.0f;
    for(int i=0; i<4; i++){
        float w = exp(-i*i * 0.25f);
        if(n-i >= 0){
            c += values[max(n-i, 0)] * w;
            weights += w;
        }
        if(n+i < CURVE_POINTS){
            c += values[min(n+i, CURVE_POINTS-1)] * w;
            weights += w;
        }
    }
    c /= weights;

    return c;
}

__device__ inline float3 convolve_curve(const float3 value){
    return make_float3(
            convolve_curve(value.x),
            convolve_curve(value.y),
            convolve_curve(value.z));
}

__device__ inline float3 sqrtf(float3 f){
    return make_float3(sqrtf(f.x), sqrtf(f.y), sqrtf(f.z));
}

__device__ inline float3 abs(float3 f){
    return make_float3(abs(f.x), abs(f.y), abs(f.z));
}

__device__ inline float3 sign(float3 f){
    return make_float3(sign(f.x), sign(f.y), sign(f.z));
}
__device__ inline float3 square(float3 f){
    return f*f;
}

__global__ void upscaleBackgroundShadowMaps(Color_Correction::BackgroundShadowMapStruct bg_struct0, Color_Correction::BackgroundShadowMapStruct bg_struct1){

    const int2 pix = make_int2(threadIdx.x, threadIdx.y) + make_int2(blockIdx.x, blockIdx.y) * 8;
    if(pix.x >= bg_struct1.width || pix.y >= bg_struct1.height){
        return;
    }

    const int u = min(pix.x / 2, bg_struct0.width-1);
    const int v = min(pix.y / 2, bg_struct0.height-1);

    const float value = read_float_from_surface(bg_struct0.shadowmap, make_int2(u,v));
    write_float_to_surface(bg_struct1.shadowmap, pix, value);

}

__global__ void updateBackgroundShadowMaps(Color_Correction::BackgroundShadowMapStruct bg_struct) {

    const int2 pix = make_int2(threadIdx.x, threadIdx.y) + make_int2(blockIdx.x, blockIdx.y) * 8;
    if(pix.x >= bg_struct.width || pix.y >= bg_struct.height){
        return;
    }

    float v = read_float_from_surface(bg_struct.shadowmap, pix);
    float g = bg_struct.shadowmap_grad[wind2D(pix, bg_struct.width)];
    float2 adam12 = read_float2_from_surface(bg_struct.shadowmap_adam, pix);

    float adam1 = custom_math::lerp(g, adam12.x, perBatchData.MLPbeta.x);
    float adam2 = sqrtf(custom_math::lerp(g * g, adam12.y * adam12.y, perBatchData.MLPbeta.y));
    const float dv = perBatchData.MLPLearningRate * perBatchData.MLPBiasCorrections.x * adam1 /
                     sqrtf(perBatchData.MLPBiasCorrections.y * adam2 * adam2 + 1.0E-7f);
    const float clip = 0.005f;
    v = v - clamp(dv, -clip, +clip);
    v = clamp(v, 0.25f, +1.0f);

    write_float2_to_surface(bg_struct.shadowmap_adam, pix, make_float2(adam1, adam2));
     write_float_to_surface(bg_struct.shadowmap, pix, v);
}


__global__ void clearBackgroundShadowMapsGrads(Color_Correction::BackgroundShadowMapStruct bg_struct) {
    const int2 pix = make_int2(threadIdx.x, threadIdx.y) + make_int2(blockIdx.x, blockIdx.y) * 8;
    if(pix.x >= bg_struct.width || pix.y >= bg_struct.height){
        return;
    }
    bg_struct.shadowmap_grad[wind2D(pix, bg_struct.width)] = 0;
}

__global__ void __launch_bounds__(CURVE_POINTS) update(
        const CamIndicesArray array, const bool firstLOD) {

    const float clip = 0.005f;
    const int camIndex = array.array[blockIdx.x];

    for(int i=0; i<2; i++){
        auto& code = perBatchData.cameraLatentCodes[camIndex];
        float& v = code.code[threadIdx.x + 32*i];
        float& g = code.code_grads[threadIdx.x + 32*i];
        float& adam1 = code.code_adam_g1[threadIdx.x + 32*i];
        float& adam2 = code.code_adam_g2[threadIdx.x + 32*i];

        adam1 = custom_math::lerp(g, adam1, perBatchData.MLPbeta.x);
        adam2 = sqrtf(custom_math::lerp(g * g, adam2 * adam2, perBatchData.MLPbeta.y));
        const float dv = perBatchData.MLPLearningRate * perBatchData.MLPBiasCorrections.x * adam1 /
             sqrtf(perBatchData.MLPBiasCorrections.y * adam2 * adam2 + 1.0E-7f);
        v = v - clamp(dv, -clip, +clip);
        v = clamp(v, -10.0f, +10.0f);
        if(!perBatchData.perCameraLatentCode){
            v = 0.0f;
        }
    }


    ColorCorrectionData *d = perBatchData.colorCorrection + camIndex;

    float3 &value = d->curve[threadIdx.x];
    float3 &convolved_value = d->convolved_curve[threadIdx.x];
    float3 &grad = d->curve_grads[threadIdx.x];
    float3 &convolved_grad = d->convolved_curve_grads[threadIdx.x];
    float3 &adam1 = d->curve_adam_g1[threadIdx.x];
    float3 &adam2 = d->curve_adam_g2[threadIdx.x];

    if(threadIdx.x == 0 || threadIdx.x == CURVE_POINTS-1){
        grad = make_float3(0.0f);
    }

    // Per-channel color correction
    if(!perBatchData.perChannelCorrection){
        grad = make_float3(grad.x + grad.y + grad.z) / 3.0f;
    }

    convolved_grad = convolve_curve(grad);
    float3 g = convolved_grad + 2.0 * (value - convolved_value) * perBatchData.ColorCorrectSmoothnessReg;

    float3 new_adam1 = custom_math::lerp(g, adam1, perBatchData.MLPbeta.x);
    float3 new_adam2 = sqrtf(custom_math::lerp(g * g, adam2 * adam2, perBatchData.MLPbeta.y));
    float3 dv = perBatchData.MLPLearningRate * perBatchData.MLPBiasCorrections.x * new_adam1 /
               sqrtf(perBatchData.MLPBiasCorrections.y * new_adam2 * new_adam2 + 1.0E-7f);

    if(firstLOD) dv = make_float3(0.0f);

    __syncthreads();

    float3 new_value = value - clamp(dv, -clip, +clip);

    adam1 = new_adam1;
    adam2 = new_adam2;

    value = new_value;
    if(threadIdx.x == 0){
        adam1 = adam2 = make_float3(0.0f);
        value = make_float3(0.0f);
    }
    if(threadIdx.x == CURVE_POINTS-1){
        adam1 = adam2 = make_float3(0.0f);
        value = make_float3(1.0f);
    }

    if(!perBatchData.perChannelCorrection){
        value = make_float3((value.x + value.y + value.z) / 3.0f);
    }

    value = clamp(value, 0.0f, 1.0f);
    convolved_value = convolve_curve(value);
    convolved_value = clamp(convolved_value, 0.0f, 1.0f);

    if(threadIdx.x == 0){
        convolved_value = make_float3(0.0f);
    }
    if(threadIdx.x == CURVE_POINTS-1){
        convolved_value = make_float3(1.0f);
    }

}

__device__ inline float4 fetchBackgroundColor(const int2 pixelCoords, const bool outside_image) {
    if (perCamData.UseBackgrounds && !outside_image) {
        if (perCamData.half_prec) {
            return read_half4_from_surface(perCamData.surf_bgPixels, pixelCoords).to_float4();
        } else {
            const uchar4 ret = read_uchar4_from_surface(perCamData.surf_bgPixels, pixelCoords);
            return make_float4(ret.x, ret.y, ret.z, ret.w) / 255.0f;
        }
    } else {
        return perCamData.BackgroundColor;
    }
}

__device__ inline float4 fetchGroundTruthColor(const int index, const int2 pixelCoords, const bool outside_image) {
    if (outside_image) {
        return make_float4(0, 0, 0, 1);
    }
    if (perCamData.SparseMode) {
        const int n = perCamData.tile_descriptor_offset * 64 + index;
        return ((Half4 *) perCamData.gtPixels)[n].to_float4();
    } else {
        if (perCamData.half_prec) {
            return read_half4_from_surface(perCamData.surf_gtPixels, pixelCoords).to_float4();
        } else {
            const uchar4 ret = read_uchar4_from_surface(perCamData.surf_gtPixels, pixelCoords);
            return make_float4(ret.x, ret.y, ret.z, ret.w) / 255.0f;
        }
    }
}

__device__ inline Half4 fetchCinf_Tinf(const int index, const int2 pixelCoords, const bool outside_image) {
    if (outside_image) {
        return Half4(0, 0, 0, 1);
    }
    if (perCamData.SparseMode) {
        const int n = perCamData.tile_buffer_offset * 64 + index;
        return (((Half4 *) perCamData.cinf_transmittance)[n]);
    } else {
        return read_half4_from_surface(perCamData.surf_Cinf_Tinf, pixelCoords);
    }
}

__device__ inline int2 getPixelCoords(const int index) {
    if (perCamData.SparseMode) {
        ushort4 tileDescriptor = ((ushort4*)perCamData.tileDescriptors2D)[perCamData.tile_descriptor_offset + index / 64];
        const int2 pixelCoords = make_int2(tileDescriptor.x, tileDescriptor.y) * 8 + unwind2D(index % 64, 8);
        return pixelCoords;
    } else {
        const int2 pixelCoords = unwind2D(index / 64, (perCamData.imageSizeAtLOD.x + 7) / 8) * 8 + unwind2D(index % 64, 8);
        return pixelCoords;
    }
}

__device__ inline int2 getCenterTileCoords(const int center_tile_index) {
    if (perCamData.SparseMode) {
        ushort4 tileDescriptor = ((ushort4*)perCamData.tileDescriptors2D)[perCamData.tile_descriptor_offset + center_tile_index];
        return make_int2(tileDescriptor.x, tileDescriptor.y);
    } else {
        return unwind2D(center_tile_index, (perCamData.imageSizeAtLOD.x + 7) / 8);
    }
}


__device__ inline void writeDerivative(float4 dLoss_dCinf_transmittance, const int index,
                const int2 pixelCoords,
                const bool outside_image) {

    if(outside_image){
        dLoss_dCinf_transmittance = make_float4(0.0f);
    }

    if (perCamData.SparseMode) {
        const int n = perCamData.tile_buffer_offset * 64 + index;
        ((Half4 *) perCamData.dLoss_dCinf_transmittance)[n] = Half4(dLoss_dCinf_transmittance);
    } else {
        write_half4_to_surface(perCamData.surf_dLoss_dCinf_Tinf, pixelCoords, Half4(dLoss_dCinf_transmittance));
    }
}

__device__ inline float4 computeDerivative(float4& pred,
                                           const float4 gt,
                                           const float4 bg,
                                           const bool valid,
                                           float& loss_color_diff,
                                           const float bg_shadow,
                                           float& bg_shadow_grad) {

    bool outside_mask = false;
    bool far_outside_mask = false;

    if(!perCamData.UseBackgrounds){
        // test for the presence of a mask
        outside_mask = gt.w < 0.99f;
//        outside_mask = gt.w < 0.5f;
        far_outside_mask = gt.w == 0.0f;
    }

    const float3 real_color = make_float3(gt);
    const float3 background_color = make_float3(bg);

    const float transmittance = pred.w;
    float3 Lo = make_float3(pred);
    Lo += transmittance * background_color * bg_shadow;

    pred = make_float4(Lo, transmittance);

    const float3 color_diff = (Lo - real_color) / (fmaxf(Lo, real_color) + perBatchData.PhotometricLossEpsilon);
    float3 dLoss_dLo = color_diff * perBatchData.PhotometricLossWeight;

//    if(gt.x == 1.0f || gt.y == 1.0f || gt.z == 1.0f){
//        dLoss_dLo *= make_float3(0.2f);
//    }

    float dLoss_dTransmittance = 0.0f;
    dLoss_dTransmittance -= perBatchData.MaskRegularization * (float(outside_mask) - transmittance);
    dLoss_dTransmittance -= perBatchData.BinarizationReg2D * (transmittance - 0.25f);
    dLoss_dTransmittance += dot(dLoss_dLo, background_color);

    dLoss_dLo = clamp(dLoss_dLo, make_float3(-10.0f), make_float3(+10.0f));
    dLoss_dTransmittance = clamp(dLoss_dTransmittance, -10.0f, +10.0f);

    if (!valid) {
        dLoss_dLo = make_float3(0.0f);
        dLoss_dTransmittance = 0.0f;
    }

    bg_shadow_grad = dot(dLoss_dLo, background_color) * transmittance;

    loss_color_diff = dot(Lo - real_color, Lo - real_color) / 3.0f; // l2 loss

    if (!valid || outside_mask) {
        loss_color_diff = 0.0f;
    }

    float weight = 1.0f;
    if(!perCamData.UseBackgrounds){
        if(perBatchData.OutsideMaskLossWeight == -1.0f){
            weight = 1.0f - 4.0f * gt.w * (1.0f - gt.w);
        }else if(outside_mask && !far_outside_mask){
            weight = perBatchData.OutsideMaskLossWeight;
        }
    }
    return make_float4(dLoss_dLo, dLoss_dTransmittance) * weight;
}

__device__ inline void writeConvertedColor(const float4 envmap_Cinf_Tinf,
                                           const float4 Cinf_Tinf, const float4 X, const float4 Y, const int index, const int2 pixelCoords,
                    const bool outside_image) {

    float transmittance = X.w;
    float3 C = make_float3(Y);
    float4 bg = make_float4(0.0f);

    if (perCamData.Visualization) {
        if (perCamData.renderMode == 0) {
            if (perCamData.UseBackgrounds) {
                bg = fetchBackgroundColor(pixelCoords, outside_image);
                C = C + make_float3(bg) * transmittance;
            } else {
                C = C + make_float3(perCamData.BackgroundColor) * transmittance;
            }
        } else if (perCamData.renderMode == 1) {
            C = make_float3(Cinf_Tinf);
        } else if (perCamData.renderMode == 2) {
            C = make_float3(Cinf_Tinf.w);
        } else if (perCamData.renderMode == 3) {
            C = make_float3(envmap_Cinf_Tinf);
        } else if (perCamData.renderMode == 4) {
            C = make_float3(envmap_Cinf_Tinf.w);
        }
    } else {
        if (perCamData.UseBackgrounds) {
            bg = fetchBackgroundColor(pixelCoords, outside_image);
        }else{
            bg = perCamData.BackgroundColor;
        }
        C = C + make_float3(bg) * transmittance;
    }

    if (outside_image) {
        C = make_float3(0.0f);
        transmittance = 0.0f;
    }

    if (perCamData.SparseMode) {
        const int n_batch = perCamData.tile_buffer_offset * 64 + index;
        ((Half4 *) perCamData.rendered_color_transmittance)[n_batch] = Half4(C, transmittance);
    } else {
        const bool outside_surface =
                pixelCoords.x >= perCamData.surfSizes.x ||
                pixelCoords.y >= perCamData.surfSizes.y;
        if(!outside_surface){
            write_half4_to_surface(perCamData.surf_Lo_Tinf, pixelCoords, Half4(C, transmittance));
        }
    }
}


__device__ inline float apply_curve(const float X, float (&curve)[CURVE_POINTS]){
    const float p = clamp(X * (CURVE_POINTS-1), 0.0f, float(CURVE_POINTS-1)-0.001f);
    const int index = (int)p;
    const float f = p - float(index);

    const float Y = curve[index] * (1.0f - f) + curve[index+1] * f;

    return Y;
}
__device__ inline float apply_d_curve(const float X, const float dLoss_dY,
                                      float (&curve)[CURVE_POINTS],
                                      float (&d_curve)[CURVE_POINTS]){
    const float p = clamp(X * (CURVE_POINTS-1), 0.0f, float(CURVE_POINTS-1)-0.001f);
    const int index = (int)p;
    const float f = p - float(index);

    atomicAdd(&d_curve[index], dLoss_dY * (1.0f - f));
    atomicAdd(&d_curve[index+1], dLoss_dY * f);

    return dLoss_dY * (curve[index + 1] - curve[index]) * (CURVE_POINTS-1);

}

__device__ inline float4 apply_curve(const float4 X, float (&curve)[3][CURVE_POINTS]){
    const float4 Y = make_float4(apply_curve(X.x, curve[0]),
                                 apply_curve(X.y, curve[1]),
                                 apply_curve(X.z, curve[2]),
                                 X.w);
    return Y;
}
__device__ inline float4 apply_d_curve(const float4 X, const float4 dLoss_dY,
                                      float (&curve)[3][CURVE_POINTS],
                                      float (&d_curve)[3][CURVE_POINTS]){
    return make_float4(
            apply_d_curve(X.x, dLoss_dY.x, curve[0], d_curve[0]),
            apply_d_curve(X.y, dLoss_dY.y, curve[1], d_curve[1]),
            apply_d_curve(X.z, dLoss_dY.z, curve[2], d_curve[2]),
            dLoss_dY.w);
}

__device__ inline bool testOutsideImage(const int2 pixelCoords, const int2 img_size){
    const bool outside_image = pixelCoords.x < 0 || pixelCoords.y < 0 || pixelCoords.x >= img_size.x || pixelCoords.y >= img_size.y;
    return outside_image;
}


__global__ void __launch_bounds__(1024) forward_color_correct_pass() {

    ColorCorrectionData *d = perBatchData.colorCorrection + perCamData.camIndex;

    __shared__ float curve[3][CURVE_POINTS];

    if (threadIdx.x < CURVE_POINTS) {
        const int idx = threadIdx.x;
        curve[0][idx] = d->convolved_curve[idx].x;
        curve[1][idx] = d->convolved_curve[idx].y;
        curve[2][idx] = d->convolved_curve[idx].z;
    }
    __syncthreads();

    for (int index = blockDim.x * blockIdx.x + threadIdx.x;
         index < (perCamData.tiles_count * 64 + 31) / 32 * 32; index += blockDim.x * gridDim.x) {
        const int2 pixelCoords = getPixelCoords(index);
        const int2 img_size = perCamData.imageSizeAtLOD;
        const bool outside_image = testOutsideImage(pixelCoords, img_size);

        float4 Cinf_Tinf = fetchCinf_Tinf(index, pixelCoords, outside_image).to_float4();
        float4 envmap_Cinf_Tinf = make_float4(0,0,0,1);
        float4 X = Cinf_Tinf;

        if(!outside_image && perCamData.use_envmap){
            envmap_Cinf_Tinf = read_half4_from_surface(perCamData.envmap_surf_Cinf_Tinf, pixelCoords).to_float4();
            float transmittance = X.w;
            X += envmap_Cinf_Tinf * transmittance;
            X.w = transmittance * envmap_Cinf_Tinf.w;
        }

        const float4 Y = perCamData.applyColorCorrection ? apply_curve(X, curve) : X;
        writeConvertedColor(envmap_Cinf_Tinf, Cinf_Tinf, X, Y, index, pixelCoords, outside_image);
        __syncwarp();
    }
    return;
}

__device__ __forceinline__ void namedBarrierSync(int name, int numThreads) {
    asm volatile("barrier.cta.sync %0, %1;" : : "r"(name), "r"(numThreads) : "memory");
}

const uint tiles_per_group = 1024/64;
__global__ void __launch_bounds__(1024) forward_backward_color_correct_pass() {

    ColorCorrectionData *d = perBatchData.colorCorrection + perCamData.camIndex;

    __shared__ float curve[3][CURVE_POINTS];
    __shared__ float curve_grads[3][CURVE_POINTS];

    if(threadIdx.x < CURVE_POINTS){
        const int idx = threadIdx.x;
        curve[0][idx] = d->convolved_curve[idx].x;
        curve[1][idx] = d->convolved_curve[idx].y;
        curve[2][idx] = d->convolved_curve[idx].z;
        curve_grads[0][idx] = 0.0f;
        curve_grads[1][idx] = 0.0f;
        curve_grads[2][idx] = 0.0f;
    }
    __syncthreads();

    const int2 img_size = perCamData.imageSizeAtLOD;

    for (int index = blockDim.x * blockIdx.x + threadIdx.x;
         index < (perCamData.tiles_count * 64 + 31) / 32 * 32; index += blockDim.x * gridDim.x) {

        const int center_tile_index = index / 64;
        const int2 center_tile_uv = getCenterTileCoords(center_tile_index);

        const int2 local_uv = unwind2D(index % 64, 8);
        const int2 pix = center_tile_uv * 8 + local_uv;
        const bool outside_image = pix.x < 0 || pix.y < 0 || pix.x >= img_size.x || pix.y >= img_size.y;

        bool valid = false;
        Half4 bg = Half4(perCamData.BackgroundColor);
        Half4 gt = Half4(perCamData.BackgroundColor);
        Half4 Cinf_Tinf = Half4(0, 0, 0, 1);
        Half4 envmap_Cinf_Tinf = Half4(0, 0, 0, 1);
        if(!outside_image){
            if(perCamData.SparseMode){
                const int tile_index = read_int_from_surface(perCamData.surf_occupancy, pix / 8);
                const int local_index = wind2D(pix % 8, 8);
                if(tile_index >= 0){
                    const int n = (perCamData.tile_buffer_offset + tile_index - perCamData.tile_descriptor_offset) * 64 + local_index;
                    Cinf_Tinf = (((Half4 *) perCamData.cinf_transmittance)[n]);
                    gt = ((Half4 *) perCamData.gtPixels)[tile_index * 64 + local_index];
                    valid = true;
                }
            }else{
                Cinf_Tinf = read_half4_from_surface(perCamData.surf_Cinf_Tinf, pix);
                if(perCamData.use_envmap){
                    envmap_Cinf_Tinf = read_half4_from_surface(perCamData.envmap_surf_Cinf_Tinf, pix);
                }
                if (perCamData.half_prec) {
                    gt = read_half4_from_surface(perCamData.surf_gtPixels, pix);
                } else {
                    const uchar4 ret = read_uchar4_from_surface(perCamData.surf_gtPixels, pix);
                    gt = Half4(ret.x / 255.0f, ret.y / 255.0f, ret.z / 255.0f, ret.w / 255.0f);
                }
                valid = true;
            }
        }

        float bg_shadow = 1.0f;
        if (perCamData.UseBackgrounds && !outside_image) {
            if (perCamData.half_prec) {
                bg = read_half4_from_surface(perCamData.surf_bgPixels, pix);
            } else {
                const uchar4 ret = read_uchar4_from_surface(perCamData.surf_bgPixels, pix);
                bg = Half4(ret.x / 255.0f, ret.y / 255.0f, ret.z / 255.0f, ret.w / 255.0f);
            }

            if(perCamData.train_background_shadowmaps){
                // Darken the background to account for shadows present in the foreground image
                const float x = (float(local_uv.x) + 0.5f) / 8.0f;
                const float y = (float(local_uv.y) + 0.5f) / 8.0f;
                bg_shadow = 0.0f;
                bg_shadow += (1.0f-x) * (1.0f-y) * read_float_from_surface(perCamData.background_shadowmap, center_tile_uv + make_int2(0,0));
                bg_shadow +=        x * (1.0f-y) * read_float_from_surface(perCamData.background_shadowmap, center_tile_uv + make_int2(1,0));
                bg_shadow += (1.0f-x) *        y * read_float_from_surface(perCamData.background_shadowmap, center_tile_uv + make_int2(0,1));
                bg_shadow +=        x *        y * read_float_from_surface(perCamData.background_shadowmap, center_tile_uv + make_int2(1,1));
            }
        }

        const bool inside_spot = !perBatchData.OptimizeWithinLightSpots && isInsideSpot(make_float2(pix) + 0.5f);
        valid = valid && !inside_spot;

        float4 pred = Cinf_Tinf.to_float4();
        if(perCamData.use_envmap){
            float transmittance = pred.w;
            pred += envmap_Cinf_Tinf.to_float4() * transmittance;
            pred.w = transmittance * envmap_Cinf_Tinf.wf();
        }

        float4 final_color = perCamData.applyColorCorrection ? apply_curve(pred, curve) : pred;
        float loss_color_diff;
        float bg_shadow_grad = 0.0f;
        float4 g = computeDerivative(final_color, gt.to_float4(), bg.to_float4(), valid, loss_color_diff, bg_shadow, bg_shadow_grad);
        if(!valid){
            final_color = make_float4(0.0f);
            g = make_float4(0.0f);
            loss_color_diff = 0.0f;
            bg_shadow_grad = 0.0f;
        }
        g = perCamData.applyColorCorrection ? apply_d_curve(pred, g, curve, curve_grads) : g;

        // accumulate l2 loss + visibility statistics to global memory
        const float warp_loss = warpReduce(loss_color_diff, uint(-1));
        // use transmittance to count rays intersecting the object
        const int intersecting_rays = warpReduce(valid && final_color.w < 1.0f, 0xFFFFFFFFu);
        if (threadIdx.x % 32 == 0) {
            atomicAdd(&perBatchData.camera_metrics[perCamData.camIndex].x, warp_loss);
            atomicAdd(&perBatchData.camera_metrics[perCamData.camIndex].y, float(intersecting_rays));
        }

        if(!valid){
            g = make_float4(0.0f);
            final_color = make_float4(0.0f);
        }

        float4 envmap_g = make_float4(0.0f);
        if(perCamData.use_envmap){
            envmap_g = g * Cinf_Tinf.wf();
            g.w = dot(g, envmap_Cinf_Tinf.to_float4());
        }

        // Step 6: Write the final color and the gradients
        {
            // write predicted color
            if (perCamData.SparseMode) {
                const int n_batch = perCamData.tile_buffer_offset * 64 + index;
                ((Half4 *) perCamData.dLoss_dCinf_transmittance)[n_batch] = Half4(g);
                ((Half4 *) perCamData.rendered_color_transmittance)[n_batch] = Half4(final_color);
            } else {
                const int2 pixelCoords = getCenterTileCoords(index / 64) * 8 + unwind2D(threadIdx.x % 64 , 8);
                const bool outside_surface = pixelCoords.x >= perCamData.surfSizes.x || pixelCoords.y >= perCamData.surfSizes.y;
                if(!outside_surface){
                    write_half4_to_surface(perCamData.surf_Lo_Tinf, pixelCoords, Half4(final_color));
                    write_half4_to_surface(perCamData.surf_dLoss_dCinf_Tinf, pixelCoords, Half4(g));
                    if(perCamData.use_envmap){
                        write_half4_to_surface(perCamData.envmap_surf_dLoss_dCinf_Tinf, pixelCoords, Half4(envmap_g));
                    }
                }
            }

            if(perCamData.UseBackgrounds && perCamData.train_background_shadowmaps){
                const float x = (float(local_uv.x) + 0.5f) / 8.0f;
                const float y = (float(local_uv.y) + 0.5f) / 8.0f;
                const int W = (perCamData.imageSizeAtLOD.x+7)/8+1;
                const auto get_offset = [&](int2 offset){
                    return perCamData.background_shadowmap_grad + wind2D(center_tile_uv + offset, W);
                };
                const auto reduceFloat = [&](float* __restrict__ ptr, float v){
                    v = warpReduce(v, -1);
                    if(index % 32 == 0){
                        atomicAdd(ptr, v);
                    }
                };

                reduceFloat(get_offset(make_int2(0,0)), (1.0f-x) * (1.0f-y) * bg_shadow_grad);
                reduceFloat(get_offset(make_int2(1,0)),        x * (1.0f-y) * bg_shadow_grad);
                reduceFloat(get_offset(make_int2(0,1)), (1.0f-x) *        y * bg_shadow_grad);
                reduceFloat(get_offset(make_int2(1,1)),        x *        y * bg_shadow_grad);

//                write_float_from_surface(perCamData.background_shadowmap, center_tile_uv);
            }
        }
    }

    __syncthreads();

    if(threadIdx.x < CURVE_POINTS){
        const int idx = threadIdx.x;
        float3 accumulated_grad = make_float3(0);
        accumulated_grad.x = curve_grads[0][idx];
        accumulated_grad.y = curve_grads[1][idx];
        accumulated_grad.z = curve_grads[2][idx];
        accumulated_grad /= (perCamData.tiles_count * 64 + 1);

        atomicAdd(&d->curve_grads[idx].x, accumulated_grad.x);
        atomicAdd(&d->curve_grads[idx].y, accumulated_grad.y);
        atomicAdd(&d->curve_grads[idx].z, accumulated_grad.z);
    }


}

void Color_Correction::call_update(const std::vector<int>& cam_indices, const bool firstLOD, const std::vector<BackgroundShadowMapStruct>& bg_structs) {

    const dim3 grid = dim3(cam_indices.size(), 1, 1);
    const dim3 block = dim3(CURVE_POINTS, 1, 1);

    if (cam_indices.size() == 0 || cam_indices.size() >= MAX_CAMS) {
        throw std::invalid_argument("Number of cameras is too big or zero: " +
                                    std::to_string(cam_indices.size()) +
                                    " / " +
                                    std::to_string(MAX_CAMS));
    }

    CamIndicesArray array = {};
    memcpy(&array, cam_indices.data(), cam_indices.size() * sizeof(int));
    checkCudaErrors(cudaMemcpyToSymbolAsync(perBatchData, &cudaUniforms.perBatchData, sizeof(Cuda_PerBatchInputData)));
    checkCudaErrors(cudaMemcpyToSymbolAsync(perCamData, &cudaUniforms.perCamData, sizeof(Cuda_PerCamInputData)));
    update<<<grid, block>>>(array, false);

    for(auto& bg_struct : bg_structs){
        const int2 blocks = make_int2((bg_struct.width + 7) / 8, (bg_struct.height + 7) / 8);
        updateBackgroundShadowMaps<<<dim3(blocks.x,blocks.y), dim3(8,8)>>>(bg_struct);
    }
}

void Color_Correction::call_upscale_bg_shadowmap(BackgroundShadowMapStruct bg_struct0, BackgroundShadowMapStruct bg_struct1){
    const dim3 blocks = dim3((bg_struct1.width + 7) / 8, (bg_struct1.height + 7) / 8);
    upscaleBackgroundShadowMaps<<<blocks, dim3(8,8)>>>(bg_struct0, bg_struct1);
}

void Color_Correction::call_clear_grads(const bool resetAdam, const std::vector<int> &cam_indices, const std::vector<BackgroundShadowMapStruct>& bg_structs) {
    const dim3 grid = dim3(cam_indices.size(), 1, 1);
    const dim3 block = dim3(CURVE_POINTS, 1, 1);

    if (cam_indices.size() == 0 || cam_indices.size() >= MAX_CAMS) {
        throw std::invalid_argument("Number of cameras is too big or zero: " +
                                    std::to_string(cam_indices.size()) +
                                    " / " +
                                    std::to_string(MAX_CAMS));
    }

    CamIndicesArray array = {};
    memcpy(&array, cam_indices.data(), cam_indices.size() * sizeof(int));
    checkCudaErrors(cudaMemcpyToSymbolAsync(perBatchData, &cudaUniforms.perBatchData, sizeof(Cuda_PerBatchInputData)));
    checkCudaErrors(cudaMemcpyToSymbolAsync(perCamData, &cudaUniforms.perCamData, sizeof(Cuda_PerCamInputData)));
    clearGrads<<<grid, block>>>(resetAdam, array);

    for(auto& bg_struct : bg_structs){
        const int2 blocks = make_int2((bg_struct.width + 7) / 8, (bg_struct.height + 7) / 8);
        clearBackgroundShadowMapsGrads<<<dim3(blocks.x,blocks.y), dim3(8,8)>>>(bg_struct);
    }
}

void Color_Correction::call_forward_backward(const int SMs, const bool training) {

    checkCudaErrors(cudaMemcpyToSymbolAsync(perBatchData, &cudaUniforms.perBatchData, sizeof(Cuda_PerBatchInputData)));
    checkCudaErrors(cudaMemcpyToSymbolAsync(perCamData, &cudaUniforms.perCamData, sizeof(Cuda_PerCamInputData)));
    if(!training){
        const dim3 grid = dim3(SMs, 1, 1);
        const dim3 block = dim3(1024, 1, 1);
        forward_color_correct_pass<<<grid, block>>>();
    }else{
        const int threads_per_group = tiles_per_group * 64;
        const dim3 grid = dim3(SMs * 1024 / threads_per_group, 1, 1);
        const dim3 block = dim3(threads_per_group, 1, 1);
        forward_backward_color_correct_pass<<<grid, block>>>();
    }

}

Color_Correction::Color_Correction(CudaUniforms& cudaUniforms) : cudaUniforms(cudaUniforms)
{

    checkCudaErrors(cudaFuncSetAttribute(forward_backward_color_correct_pass, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));

}

Color_Correction::~Color_Correction(){

}
