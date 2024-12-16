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

#include "VolumeRenderingCuda.cuh"
#include "helper_cuda.h"
#include "helper_math.h"
#include "Common.cuh"

#include "CudaUniforms.cuh"
#include "projection.cuh"

const bool USE_TEX = false;


struct Traversal{
    uint3 cell_coord;
    uint3 previous_cell_coord;
    uint64_t compressedOccupancy[3];
    int atlasCoords[2];
};

const int RENDER_DEFAULT = 0;
const int RENDER_NORMALS = 1;
const int RENDER_NDOTV = 2;

__constant__ Cuda_PerBatchInputData perBatchData;
__constant__ Cuda_PerCamInputData perCamData;

__device__ inline float3 toGridCoord(float3 worldCoord){
    return (worldCoord - perBatchData.minCorner) / perBatchData.voxel_size;
}

__device__ inline int3 greaterThanEqual(float3 a, float3 b){
    return make_int3(a.x >= b.x, a.y >= b.y, a.z >= b.z);
}

__device__ inline float3 mix(float3 a, float3 b, int3 pred){
    return make_float3(pred.x ? b.x : a.x, pred.y ? b.y : a.y, pred.z ? b.z : a.z);
}

__device__ inline uint64_t fetchCompressedOccupancy(const int level, const int block_id){
    return perBatchData.blockDescriptorLevel[level].compressedOccupancy[block_id];
}
__device__ inline uint64_t fetchCompressedOccupancy(const int level, const int3 coords){
    return fetchCompressedOccupancy( level, wind3D(coords, perBatchData.blockDescriptorLevel[level].compressedOccupancyTextureSide));
}
__device__ inline uint64_t fetchCompressedOccupancy(const int level, const uint3 coords){
    return fetchCompressedOccupancy( level, wind3D(coords, perBatchData.blockDescriptorLevel[level].compressedOccupancyTextureSide));
}
__device__ inline uint64_t fetchCompressedOccupancyInterpolation(const int3 coords){
    return perBatchData.compressedOccupancyInterpolation[wind3D(coords, perBatchData.blockDescriptorLevel[2].compressedOccupancyTextureSide)];
}

__device__ inline void nextGridIntersection(
        const float3 start,
        const float3 ray,
        const uint3 shift_c,
        const float scale,
        float& t_next)
{
    const float eps = 0.001f + 0.5f;
    float3 next_boundary = make_float3(shift_c) + mix(make_float3(-eps), make_float3( scale + eps), greaterThanEqual(ray, make_float3(0.0f)));
    const float3 next_intersections = (next_boundary - start) / ray;
    t_next = max(min(next_intersections.x, min(next_intersections.y, next_intersections.z)), t_next + perBatchData.MIN_STEP_SIZE);
}

__device__ inline bool testOccupancy(
        const float3 start,
        const float3 ray,
        uint3 cell_coord,
        float& t_next,
        uint3& fineAtlasCoords)
{

    const int S = perBatchData.blockDescriptorLevel[0].compressedOccupancyTextureSide;

    const uint3 cell_coord_s0 = cell_coord >> 0u;
    const uint3 cell_coord_s2 = cell_coord >> 2u;
    const uint3 cell_coord_s4 = cell_coord >> 4u;
    const uint3 cell_coord_s6 = cell_coord >> 6u;

    if(cell_coord_s6.x >= S || cell_coord_s6.y >= S || cell_coord_s6.z >= S){
        nextGridIntersection(start, ray, cell_coord_s6 << 6u, 64.0f, t_next);
        return false;
    }

    const uint64_t compressedOccupancy0 = fetchCompressedOccupancy(0, cell_coord_s6);
    if(compressedOccupancy0 == 0){
        nextGridIntersection(start, ray, cell_coord_s6 << 6u, 64.0f, t_next);
        return false;
    }

    if(!checkMask(compressedOccupancy0, cell_coord_s4 & 3u)){
        nextGridIntersection(start, ray, cell_coord_s4 << 4u, 16.0f, t_next);
        return false;
    }

    const int atlasCoords0 = read_int_from_surface(perBatchData.blockDescriptorLevel[0].occupancy_surf, cell_coord_s4);
    const uint64_t compressedOccupancy1 = fetchCompressedOccupancy(1, unpackivec3(atlasCoords0));

    if(!checkMask(compressedOccupancy1, cell_coord_s2 & 3u)){
        nextGridIntersection(start, ray, cell_coord_s2 << 2u, 4.0f, t_next);
        return false;
    }

    fineAtlasCoords = unpackivec3((uint)atlasCoords0) * 4 + (cell_coord_s2 & 3);
    const int atlasCoords1 = read_int_from_surface(perBatchData.blockDescriptorLevel[1].occupancy_surf, fineAtlasCoords);

    const uint64_t compressedOccupancy2 = fetchCompressedOccupancyInterpolation(unpackivec3(atlasCoords1));

    if(!checkMask(compressedOccupancy2, cell_coord_s0 & 3u)){
        nextGridIntersection(start, ray, cell_coord_s0 << 0u, 1.0f, t_next);
        return false;
    }

    return true;
}

__device__ inline float Dtsdf2Alpha(float next_tsdf, float previous_tsdf, float density,
                                    float& Dnext_tsdf, float& Dprevious_tsdf, float& Ddensity){
    const float s = density;
    const float a = __expf(-s * next_tsdf);
    const float b = __expf(-s * previous_tsdf);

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

__device__ inline void getAtlasCoords(int (&AtlasCoords)[8], const uint3 fineAtlasCoords, const int3 subcoords){

    int4 c0 = read_int4_from_surface(perBatchData.fineOccupancyNeighbors1, make_int3(fineAtlasCoords));
    int4 c1 = read_int4_from_surface(perBatchData.fineOccupancyNeighbors2, make_int3(fineAtlasCoords));

    const uint suffix = packivec3(subcoords);

    const bool fx = subcoords.x == 3;
    const bool fy = subcoords.y == 3;
    const bool fz = subcoords.z == 3;

    if(!fz) c1 = c0;

    AtlasCoords[0] =               (c0.x << 2) | ((suffix + 0x00000000) & 0x00300C03);
    AtlasCoords[1] = ((fx ? c0.y : c0.x) << 2) | ((suffix + 0x00000001) & 0x00300C03);
    if(fy) {c0.x = c0.z; c0.y = c0.w;}
    AtlasCoords[2] =               (c0.x << 2) | ((suffix + 0x00000400) & 0x00300C03);
    AtlasCoords[3] = ((fx ? c0.y : c0.x) << 2) | ((suffix + 0x00000401) & 0x00300C03);
    c0 = c1;
    AtlasCoords[4] =               (c0.x << 2) | ((suffix + 0x00100000) & 0x00300C03);
    AtlasCoords[5] = ((fx ? c0.y : c0.x) << 2) | ((suffix + 0x00100001) & 0x00300C03);
    if(fy) {c0.x = c0.z; c0.y = c0.w;}
    AtlasCoords[6] =               (c0.x << 2) | ((suffix + 0x00100400) & 0x00300C03);
    AtlasCoords[7] = ((fx ? c0.y : c0.x) << 2) | ((suffix + 0x00100401) & 0x00300C03);

}

#define lerp3D__0(f0) ( (1.0f-f0.x) * (1.0f-f0.y) * (1.0f-f0.z) )
#define lerp3D__1(f0) ( f0.x * (1.0f-f0.y) * (1.0f-f0.z) )
#define lerp3D__2(f0) ( (1.0f-f0.x) * f0.y * (1.0f-f0.z) )
#define lerp3D__3(f0) ( f0.x * f0.y * (1.0f-f0.z) )
#define lerp3D__4(f0) ( (1.0f-f0.x) * (1.0f-f0.y) * f0.z )
#define lerp3D__5(f0) ( f0.x * (1.0f-f0.y) * f0.z )
#define lerp3D__6(f0) ( (1.0f-f0.x) * f0.y * f0.z )
#define lerp3D__7(f0) ( f0.x * f0.y * f0.z )

#define lerp3D(f, k) lerp3D__##k(f)

__device__ inline float4 lerpTexture(const int (&voxel_coords)[8], const float3 fract,
                                     const cudaTextureObject_t tex,
                                     const cudaSurfaceObject_t surf) {
    if(USE_TEX){
        float4 value = make_float4(0.0f);
        value += read_float4_from_texture(tex, unpackivec3(voxel_coords[0])) * lerp3D(fract, 0);
        value += read_float4_from_texture(tex, unpackivec3(voxel_coords[1])) * lerp3D(fract, 1);
        value += read_float4_from_texture(tex, unpackivec3(voxel_coords[2])) * lerp3D(fract, 2);
        value += read_float4_from_texture(tex, unpackivec3(voxel_coords[3])) * lerp3D(fract, 3);
        value += read_float4_from_texture(tex, unpackivec3(voxel_coords[4])) * lerp3D(fract, 4);
        value += read_float4_from_texture(tex, unpackivec3(voxel_coords[5])) * lerp3D(fract, 5);
        value += read_float4_from_texture(tex, unpackivec3(voxel_coords[6])) * lerp3D(fract, 6);
        value += read_float4_from_texture(tex, unpackivec3(voxel_coords[7])) * lerp3D(fract, 7);
        return value;
    }else{
        Half4 value = Half4(0.0f);
        value += read_half4_from_surface(surf, unpackivec3(voxel_coords[0])) * lerp3D(fract, 0);
        value += read_half4_from_surface(surf, unpackivec3(voxel_coords[1])) * lerp3D(fract, 1);
        value += read_half4_from_surface(surf, unpackivec3(voxel_coords[2])) * lerp3D(fract, 2);
        value += read_half4_from_surface(surf, unpackivec3(voxel_coords[3])) * lerp3D(fract, 3);
        value += read_half4_from_surface(surf, unpackivec3(voxel_coords[4])) * lerp3D(fract, 4);
        value += read_half4_from_surface(surf, unpackivec3(voxel_coords[5])) * lerp3D(fract, 5);
        value += read_half4_from_surface(surf, unpackivec3(voxel_coords[6])) * lerp3D(fract, 6);
        value += read_half4_from_surface(surf, unpackivec3(voxel_coords[7])) * lerp3D(fract, 7);
        return value.to_float4();
    }
}

__device__ inline void writeVolumeGradients(
        const int (&voxel_coords)[8],
        const float4 grads, const float3 fract){

    const auto linearize = [](const int voxel_coords){
        const int3 c = unpackivec3(voxel_coords);
        return wind3D(c / 4, perBatchData.blockDescriptorLevel[2].compressedOccupancyTextureSide) * 64 + wind3D(c % 4, 4);
    };

    if(voxel_coords[0] != -1 && dot(grads, grads) > 1.0E-8f){
        Half4* const grads_ptr = (Half4*)perBatchData.voxels_colors_grads_linear;
        global_atomicAdd(grads_ptr[linearize(voxel_coords[0])], Half4(grads * lerp3D(fract, 0)));
        global_atomicAdd(grads_ptr[linearize(voxel_coords[1])], Half4(grads * lerp3D(fract, 1)));
        global_atomicAdd(grads_ptr[linearize(voxel_coords[2])], Half4(grads * lerp3D(fract, 2)));
        global_atomicAdd(grads_ptr[linearize(voxel_coords[3])], Half4(grads * lerp3D(fract, 3)));
        global_atomicAdd(grads_ptr[linearize(voxel_coords[4])], Half4(grads * lerp3D(fract, 4)));
        global_atomicAdd(grads_ptr[linearize(voxel_coords[5])], Half4(grads * lerp3D(fract, 5)));
        global_atomicAdd(grads_ptr[linearize(voxel_coords[6])], Half4(grads * lerp3D(fract, 6)));
        global_atomicAdd(grads_ptr[linearize(voxel_coords[7])], Half4(grads * lerp3D(fract, 7)));
    }

}

struct IntegralDataForward{
    float Tpartial;
    float3 C_partial;

    float previous_tsdf;
    float t;
    float dt;
    uint16_t samples_count;
    uint16_t iterations_count;

    __device__ inline IntegralDataForward(){
        Tpartial = 1.0f;
        C_partial = make_float3(0.0f);
        previous_tsdf = -1.0f;
        dt = 1.0f;
        samples_count = uint16_t(0);
        iterations_count = uint16_t(0);
    }
    __device__ inline void handleBackward(float alpha, float3 fract_coords,
                                          const int (&voxel_coords_array)[8],
                                          float tsdf, float weight, bool outsideMask,
                                          float3 C, float3 Cinf, float Tinf,
                                          float dalpha_dprevious_tsdf, float dalpha_dnext_tsdf,
                                          float dalpha_dDensity, float3 dLoss_dCinf, float dLoss_dTinf, float NdotV, float t){
    }

    __device__ inline void markEmpty(){

    }
};



struct IntegralDataBackward{
    float Tpartial;
    float3 C_partial;

    float previous_tsdf;
    float4 grads;
    float dLoss_dDensity;
    int voxel_coords[8];
    float3 fract;
    float t;
    float dt;
    uint16_t samples_count;
    uint16_t iterations_count;

    __device__ inline IntegralDataBackward(){
        Tpartial = 1.0f;
        C_partial = make_float3(0.0f);
        previous_tsdf = -1.0f;
        grads = make_float4(0.0f);
        dLoss_dDensity = 0.0f;
        voxel_coords[0] = -1;
        dt = 1.0f;
        samples_count = uint16_t(0);
        iterations_count = uint16_t(0);
    }

    __device__ inline void handleBackward(float alpha, float3 fract_coords,
                                          const int (&voxel_coords_array)[8],
                                          float tsdf, float weight, bool outsideMask,
                                          float3 C, float3 Cinf, float Tinf,
                                          float dalpha_dprevious_tsdf, float dalpha_dnext_tsdf,
                                          float dalpha_dDensity, float3 dLoss_dCinf,
                                          float dLoss_dTinf, float NdotV, float t){
        const float alpha_inverse = 1.0f / alpha;
        const float3 dCinf_dalpha = -C * float(Tpartial) + (Cinf - C_partial) * alpha_inverse;

        float dLoss_dalpha = dot(dLoss_dCinf, dCinf_dalpha); // color terms
        dLoss_dalpha +=	dLoss_dTinf * Tinf * alpha_inverse;// transmittance terms

        // write the gradients of the previous iteration
        grads.x += dLoss_dalpha * dalpha_dprevious_tsdf;
        if(t < 5){
            grads.x -= 0.01f;
        }
        writeVolumeGradients(voxel_coords, grads, fract);

        grads = make_float4(dLoss_dalpha * dalpha_dnext_tsdf, dLoss_dCinf * weight);
        dLoss_dDensity = dLoss_dalpha * dalpha_dDensity;
        if(outsideMask && tsdf < 0.0f){
            grads.x -= perBatchData.MaskCarvingReg;
        }
        #pragma unroll
        for(int i=0; i<8; i++){
            voxel_coords[i] = voxel_coords_array[i];
        }
        fract = fract_coords;
    }

    __device__ inline void markEmpty(){
        voxel_coords[0] = -1;
    }
};

template<bool DO_BACKWARD, bool SAMPLING_PATH, bool OTHER_RENDER_MODES, typename IntegralData>
__device__ inline void computeLighting(const float3 grid_pos, const RayData rayData,
                                       const float3 Cinf, const float Tinf,
                                       const float3 dLoss_dCinf, const float dLoss_dTinf,
                                       IntegralData& lighting, const bool outsideMask,
                                       const uint3 fineAtlasCoords,
                                       const uint3 cell_coords,
                                       const float3 fract_coords)
{

    int coords_array[8];
    getAtlasCoords(coords_array, fineAtlasCoords, make_int3(cell_coords & 3));

    const float4 value = lerpTexture(coords_array, fract_coords, perBatchData.voxels_colors_tex, perBatchData.voxels_colors_surf);
    const float tsdf = value.x;
    float3 C = make_float3(value.y, value.z, value.w);

    if(OTHER_RENDER_MODES){
        if(perCamData.otherRenderMode != RENDER_DEFAULT){
            const float4 normal = lerpTexture(coords_array, fract_coords, perBatchData.normals_tex, perBatchData.normals_surf);
            if(perCamData.otherRenderMode == RENDER_NORMALS){
                C = make_float3(normal) * 0.5f + 0.5f;
            }else if(perCamData.otherRenderMode == RENDER_NDOTV){
                C = make_float3(-dot(normalize(make_float3(normal)+0.001f), rayData.ray));
            }
        }
    }

    float dalpha_dnext_tsdf, dalpha_dprevious_tsdf, dalpha_dDensity;
    const float alpha = Dtsdf2Alpha(tsdf, lighting.previous_tsdf, perBatchData.density, dalpha_dnext_tsdf, dalpha_dprevious_tsdf, dalpha_dDensity);
    const float weight = (1.0f - alpha) * lighting.Tpartial;


    const float NdotV = clamp(2.0f * (lighting.previous_tsdf - tsdf) / lighting.dt
                              * perBatchData.TSDFInverseSlope, 0.01f, 1.0f);

    lighting.C_partial += C * weight;

    if(DO_BACKWARD){
        lighting.handleBackward(alpha, fract_coords, coords_array,
                                tsdf, weight, outsideMask,
                                C, Cinf, Tinf,
                                dalpha_dprevious_tsdf, dalpha_dnext_tsdf, dalpha_dDensity,
                                dLoss_dCinf, dLoss_dTinf, NdotV, lighting.t);
    }

    if(SAMPLING_PATH){
        const int it = int(lighting.samples_count);
        if(make_int2(blockIdx.x*8+threadIdx.x,blockIdx.y*8+threadIdx.y) == perCamData.mousePos && it < perCamData.dda_max_iterations){
            const uint color = 0xFFFF00FF;
            perCamData.dda_data[3*it+0] = make_float4(toWorldCoord(grid_pos, perBatchData.voxel_size, perBatchData.minCorner), __int_as_float(color));
            perCamData.dda_data[3*it+1] = make_float4(0, 0, 0, 0);
            perCamData.dda_data[3*it+2] = make_float4(lighting.previous_tsdf, lighting.Tpartial, lighting.t, 0);
        }
    }

    float dt = perBatchData.MAX_STEP_SIZE;
    if(lighting.Tpartial > perBatchData.TransmittanceStep){
        // Adaptive step
        const float target_alpha = 1.0f - perBatchData.TransmittanceStep / lighting.Tpartial;
        const float target_tsdf = -1.0f / perBatchData.density * __logf((1.0f + __expf(-perBatchData.density * tsdf)) / target_alpha - 1.0f);
        const float delta_tsdf =  tsdf - target_tsdf;
        dt = delta_tsdf * perBatchData.TSDFInverseSlope * 2.0f / NdotV;
    }
    dt = clamp(dt, perBatchData.MIN_STEP_SIZE, perBatchData.MAX_STEP_SIZE);

    lighting.dt = dt;
    lighting.t += lighting.dt;

    lighting.Tpartial *= alpha;
    lighting.previous_tsdf = tsdf;
    lighting.samples_count++;
}

template<bool DO_BACKWARD, bool SAMPLING_PATH, bool OTHER_RENDER_MODES, typename IntegralData>
__device__ inline IntegralData volumeIntegral(const RayData rayData,
                                              const float3 Cinf, const float Tinf,
                                              const float3 dLoss_dCinf, const float dLoss_dTinf,
                                              const bool outsideMask){

    IntegralData lighting = IntegralData();

    const float3 start = toGridCoord(rayData.camCenter);

    float2 Range = make_float2(0.0f);
    {
        float3 minCorner = perBatchData.minCorner;
        if(perCamData.Visualization && perCamData.RemoveGround){
            minCorner.y = max(minCorner.y, perCamData.GroundHeight);
        }
        minCorner = toGridCoord(minCorner) + 1.0f;
        float3 maxCorner = make_float3(perBatchData.voxels_per_side) - 1.0f;
        const bool intersectingBox = rayVSbox(start, 1.0f / rayData.ray, minCorner, maxCorner, Range.x, Range.y);
        Range.x = max(Range.x, 0.0f);
    }

    if(Range.x < Range.y){

        lighting.t = Range.x;

        while(lighting.t < Range.y){
            const float3 grid_pos = start + rayData.ray * lighting.t;
            const float3 grid_pos_offset = grid_pos - 0.5f;
            const uint3 cell_coords = make_uint3(grid_pos_offset.x, grid_pos_offset.y, grid_pos_offset.z);

            uint3 fineAtlasCoords;
            const bool should_sample = testOccupancy(start, rayData.ray, cell_coords, lighting.t, fineAtlasCoords);

            const float3 fract_coords = grid_pos_offset - make_float3(cell_coords);

            if(should_sample){
                computeLighting<DO_BACKWARD, SAMPLING_PATH, OTHER_RENDER_MODES>(grid_pos, rayData, Cinf, Tinf, dLoss_dCinf, dLoss_dTinf, lighting, outsideMask, fineAtlasCoords, cell_coords, fract_coords);
            }else if(DO_BACKWARD) {
                lighting.markEmpty();
            }

            lighting.iterations_count++;

            if(lighting.Tpartial <= perBatchData.min_transmittance){
                lighting.Tpartial = 0;
                break;
            }

            if(lighting.iterations_count > 4000){
                lighting.C_partial = 1.0f - lighting.C_partial;
                break;
            }

        }

    }

    if(SAMPLING_PATH){
        const int it = int(lighting.samples_count);
        if(make_int2(blockIdx.x*8+threadIdx.x,blockIdx.y*8+threadIdx.y) ==
           perCamData.mousePos && it < perCamData.dda_max_iterations){
            const int it = int(lighting.samples_count);
            perCamData.dda_data[3*it+0] = make_float4(0);
            perCamData.dda_data[3*it+1] = make_float4(0);
            perCamData.dda_data[3*it+2] = make_float4(0);
        }
    }

    return lighting;
}

__device__ uint get_smid(void) {

    uint ret;

    asm("mov.u32 %0, %smid;" : "=r"(ret) );

    return ret;

}

__global__ void kernel_forward_pass(){

    RayData rayData;

    if(perCamData.SparseMode){
        const int tile_id = int(blockIdx.x);
        const int2 localID = make_int2(threadIdx.x, threadIdx.y);
        rayData = computeRayDataSparse(perCamData, tile_id, localID);
    }else{
        const int2 pixelCoords = make_int2(blockIdx.x, blockIdx.y) * 8 + make_int2(threadIdx.x, threadIdx.y);
        rayData = computeRayDataDense(perCamData, pixelCoords);
    }

    const float3 Cinf = make_float3(0.0f);
    const float Tinf = float(0.0f);
    const float3 dLoss_dCinf = make_float3(0.0f);
    const float dLoss_dTinf = float(0.0f);
    IntegralDataForward integral = volumeIntegral<false, true, true, IntegralDataForward>(rayData, Cinf, Tinf, dLoss_dCinf, dLoss_dTinf, false);

    if(perCamData.SparseMode){
        const int tile_id = int(blockIdx.x);
        const int2 localID = make_int2(threadIdx.x, threadIdx.y);
        const int n = (perCamData.tile_buffer_offset + tile_id) * 64 + wind2D(localID, 8);

        ((Half4*)perCamData.cinf_transmittance)[n] = Half4(integral.C_partial, integral.Tpartial);
    }else{
        const short2 pixelCoords = rayData.pixelCoords;

        if(pixelCoords.x < perCamData.surfSizes.x && pixelCoords.y < perCamData.surfSizes.y){
            write_half4_to_surface(perCamData.surf_Cinf_Tinf, Half4(integral.C_partial, integral.Tpartial), pixelCoords.x, pixelCoords.y);
        }
    }

    __syncwarp();

    const int4 counter = warpReduce(make_int4(
            integral.samples_count,
            integral.iterations_count, int(integral.Tpartial != 1.0f), 1), 0xFFFFFFFFu);

    if(threadIdx.x == 0 && perCamData.steps_counter != nullptr){
        atomicAdd(&perCamData.steps_counter->x, counter.x);
        atomicAdd(&perCamData.steps_counter->y, counter.y);
        atomicAdd(&perCamData.steps_counter->z, counter.z);
        atomicAdd(&perCamData.steps_counter->w, counter.w);
    }


}

__global__ void kernel_backward_pass(){

    RayData rayData;
    float4 dLoss_dCinf_transmittance;
    float4 cinf_transmittance;
    float mask = 1.0f; // inside by default

    if(perCamData.SparseMode > 0){
        const int tile_id = int(blockIdx.x);
        const int2 localID = make_int2(threadIdx.x, threadIdx.y);
        rayData = computeRayDataSparse(perCamData, tile_id, localID);

        const int n = (perCamData.tile_buffer_offset + tile_id) * 64 + wind2D(localID, 8);
        cinf_transmittance = ((Half4*)perCamData.cinf_transmittance)[n].to_float4();
        dLoss_dCinf_transmittance = ((Half4*)perCamData.dLoss_dCinf_transmittance)[n].to_float4();

        const int2 actual_image_size = perCamData.imageSizeAtLOD;
        if(rayData.pixelCoords.x < actual_image_size.x && rayData.pixelCoords.y < actual_image_size.y){
            mask = ((Half4*)perCamData.gtPixels)[n].wf();
        }
    }else{
        const int2 pixelCoords = make_int2(blockIdx.x, blockIdx.y) * 8 + make_int2(threadIdx.x, threadIdx.y);
        rayData = computeRayDataDense(perCamData, pixelCoords);

        cinf_transmittance = read_half4_from_surface(perCamData.surf_Cinf_Tinf, pixelCoords).to_float4();
        dLoss_dCinf_transmittance = read_half4_from_surface(perCamData.surf_dLoss_dCinf_Tinf, pixelCoords).to_float4();

        const int2 actual_image_size = perCamData.imageSizeAtLOD;
        if(pixelCoords.x < actual_image_size.x && pixelCoords.y < actual_image_size.y){
            if(perCamData.half_prec){
                mask = read_half4_from_surface(perCamData.surf_gtPixels, pixelCoords).wf();
            }else{
                const uchar4 ret = read_uchar4_from_surface(perCamData.surf_gtPixels, pixelCoords);
                mask = ret.w / 255.0f;
            }
        }
    }

    const float3 Cinf = make_float3(cinf_transmittance);
    const float Tinf = float(cinf_transmittance.w);
    const float3 dLoss_dCinf = make_float3(dLoss_dCinf_transmittance);
    const float dLoss_dTinf = float(dLoss_dCinf_transmittance.w);

    if(dLoss_dCinf.x == 0.0f && dLoss_dCinf.y == 0.0f && dLoss_dCinf.z == 0.0f && dLoss_dTinf == 0.0f){
        return;
    }

    IntegralDataBackward integral = volumeIntegral<true, false, false, IntegralDataBackward>(rayData, Cinf, Tinf, dLoss_dCinf, dLoss_dTinf, mask < 0.5f);

}


void VolumeRenderingCuda::call_forward(const int SMs, const int tiles_x, const int tiles_y, const bool training){
    checkCudaErrors(cudaMemcpyToSymbolAsync(perBatchData, &cudaUniforms.perBatchData, sizeof(Cuda_PerBatchInputData)));
    checkCudaErrors(cudaMemcpyToSymbolAsync(perCamData, &cudaUniforms.perCamData, sizeof(Cuda_PerCamInputData)));

//    checkCudaErrors(cudaDeviceSynchronize());
    auto& t = timers[training ? CUDA_RAYMARCHING_FORWARD_PASS : CUDA_RAYMARCHING_FORWARD_PASS_FULLSCREEN].push_back();
    t.start();
    kernel_forward_pass<<<dim3(tiles_x, tiles_y, 1), dim3(8, 8, 1)>>>();
    t.stop();
//    checkCudaErrors(cudaDeviceSynchronize());
}

void VolumeRenderingCuda::call_backward(const int tiles_x, const int tiles_y){
    auto& t = timers[CUDA_RAYMARCHING_BACKWARD_PASS].push_back();
    t.start();
    dim3 blocks = dim3(tiles_x, tiles_y, 1);
    dim3 threads = dim3(8, 8, 1);

    checkCudaErrors(cudaMemcpyToSymbolAsync(perBatchData, &cudaUniforms.perBatchData, sizeof(Cuda_PerBatchInputData)));
    checkCudaErrors(cudaMemcpyToSymbolAsync(perCamData, &cudaUniforms.perCamData, sizeof(Cuda_PerCamInputData)));
    kernel_backward_pass<<<blocks, threads>>>();
    t.stop();
}

VolumeRenderingCuda::VolumeRenderingCuda(CudaUniforms& cudaUniforms) : cudaUniforms(cudaUniforms){
    timers = std::vector<CudaTimerList>(CUDA_RAYMARCHING_NUM_OPS);
}

VolumeRenderingCuda::~VolumeRenderingCuda() {
}