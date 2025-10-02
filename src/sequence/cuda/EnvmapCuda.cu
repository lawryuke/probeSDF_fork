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

#include "EnvmapCuda.cuh"
#include "helper_cuda.h"
#include "helper_math.h"
#include "Common.cuh"
#include "projection.cuh"
#include <assert.h>
#include <mma.h>
#include <cstdint>
#include <iostream>

using namespace nvcuda;

#define ACTIVATION_A ReLU
#define ACTIVATION_B ReLU
#define ACTIVATION_C Sigmoid
#define WARP_MASK 0xFFFFFFFFu

const int PX = 0;
const int NX = 1;
const int PY = 2;
const int NY = 3;
const int PZ = 4;
const int NZ = 5;

__constant__ int frustum_adjacency[6][6] = {
        //   +X      -X      +Y      -Y      +Z      -Z
        {PZ, NZ, PY, NY, -1, -1}, // +X
        {PZ, NZ, PY, NY, -1, -1}, // -X
        {PZ, NZ, PX, NX, -1, -1}, // +Y
        {PZ, NZ, PX, NX, -1, -1}, // -Y
        {PX, NX, PY, NY, -1, -1}, // +Z
        {PX, NX, PY, NY, -1, -1}  // -Z
};

__constant__ int corner_adjacency[12][8]{
        {1, 1, 3, 3, 5, 5, 7, 7}, // +X x==0 || x==R-1
        {2, 3, 2, 3, 6, 7, 6, 7}, // +X y==0 || y==R-1

        {0, 0, 2, 2, 4, 4, 6, 6}, // -X x==0 || x==R-1
        {0, 1, 0, 1, 4, 5, 4, 5}, // -X y==0 || y==R-1

        {2, 2, 3, 3, 6, 6, 7, 7}, // +Y x==0 || x==R-1
        {2, 3, 2, 3, 6, 7, 6, 7}, // +Y y==0 || y==R-1

        {0, 0, 1, 1, 4, 4, 5, 5}, // -Y x==0 || x==R-1
        {0, 1, 0, 1, 4, 5, 4, 5}, // -Y y==0 || y==R-1

        {1, 1, 3, 3, 5, 5, 7, 7}, // +Z x==0 || x==R-1
        {1, 3, 1, 3, 5, 7, 5, 7}, // +Z y==0 || y==R-1

        {0, 0, 2, 2, 4, 4, 6, 6}, // -Z x==0 || x==R-1
        {0, 2, 0, 2, 4, 6, 4, 6}  // -Z y==0 || y==R-1
};


__constant__ Cuda_PerBatchInputData perBatchData;
__constant__ Cuda_PerCamInputData perCamData;


__device__ inline float3 unproject2world(const float3 frustum_coords, const int face){
    const int4 res = perBatchData.envmap.frustum_voxel_res[face];
    const float4 proj = perBatchData.envmap.frustum_proj[face];
    // in [-1, 1]^3, endpoints included
    const float3 normalized_coords = 2.0f * (frustum_coords-0.5f) /
                                     make_float3(res.x-1, res.y-1, res.z-1) - 1.0f;

    const float fx = proj.x;
    const float fy = proj.y;
    const float k1 = proj.z;
    const float k2 = proj.w;

    const float z = -k2 / (normalized_coords.z + k1);
    const float x = -normalized_coords.x * z / fx;
    const float y = -normalized_coords.y * z / fy;

    float3 scene_coords = perBatchData.envmap.center;
    switch(face){
        case PX: // positive X
            scene_coords += make_float3(-z, y, x);
            break;
        case NX: // negative X
            scene_coords += make_float3(z, y, x);
            break;
        case PY: // positive Y
            scene_coords += make_float3(y, -z, x);
            break;
        case NY: // negative Y
            scene_coords += make_float3(y, z, x);
            break;
        case PZ: // positive Z
            scene_coords += make_float3(x, y, -z);
            break;
        case NZ: // negative Z
            scene_coords += make_float3(x, y, z);
            break;
        default:
            break;
    }
    return scene_coords;
}

__device__ inline float3 unproject2world(const int3 frustum_coords, const int face){
    const int4 res = perBatchData.envmap.frustum_voxel_res[face];
    const float4 proj = perBatchData.envmap.frustum_proj[face];
    // in [-1, 1]^3, endpoints included
    const float3 normalized_coords = 2.0f * make_float3(frustum_coords) /
            make_float3(res.x-1, res.y-1, res.z-1) - 1.0f;

    const float fx = proj.x;
    const float fy = proj.y;
    const float k1 = proj.z;
    const float k2 = proj.w;

    const float z = -k2 / (normalized_coords.z + k1);
    const float x = -normalized_coords.x * z / fx;
    const float y = -normalized_coords.y * z / fy;

    float3 scene_coords = perBatchData.envmap.center;
    switch(face){
        case PX: // positive X
            scene_coords += make_float3(-z, y, x);
            break;
        case NX: // negative X
            scene_coords += make_float3(z, y, x);
            break;
        case PY: // positive Y
            scene_coords += make_float3(y, -z, x);
            break;
        case NY: // negative Y
            scene_coords += make_float3(y, z, x);
            break;
        case PZ: // positive Z
            scene_coords += make_float3(x, y, -z);
            break;
        case NZ: // negative Z
            scene_coords += make_float3(x, y, z);
            break;
        default:
            break;
    }
    return scene_coords;
}

__device__ inline float3 unproject2world_jacobian(const float3 frustum_coords, const int face){
    const int4 res = perBatchData.envmap.frustum_voxel_res[face];
    const float4 proj = perBatchData.envmap.frustum_proj[face];
    // in [-1, 1]^3, endpoints included
    const float ndc_z = 2.0f * float(frustum_coords.z) / float(res.z-1) - 1.0f;

    const float fx = proj.x;
    const float fy = proj.y;
    const float k1 = proj.z;
    const float k2 = proj.w;

    const float denom = 1.0f / (ndc_z + k1);
    const float z = -k2 * denom;
    const float3 dndc_dfrustum_coords = 2.0f / make_float3(res.x-1, res.y-1, res.z-1);
    const float3 dxyz_dndc = make_float3(1.0f/fx, 1.0f/fy, denom); // * (-z);

    return dxyz_dndc*dndc_dfrustum_coords;
}

__device__ inline int3 greaterThanEqual(float3 a, float3 b){
    return make_int3(a.x >= b.x, a.y >= b.y, a.z >= b.z);
}
__device__ inline float3 gtzMix(float3 a, float3 b, float3 test){
    return make_float3(test.x >= 0.0f ? b.x : a.x, test.y >= 0.0f ? b.y : a.y, test.z >= 0.0f ? b.z : a.z);
}
__device__ inline int3 eqzMix(int3 a, int3 b, int3 test){
    return make_int3(test.x == 0 ? b.x : a.x, test.y == 0 ? b.y : a.y, test.z == 0 ? b.z : a.z);
}

__device__ inline void nextGridIntersection(
        const float3 start,
        const float3 ray,
        const uint3 shift_c,
        const float scale,
        float& t_next)
{
    const float eps = 0.001f + 0.5f;
    float3 next_boundary = make_float3(shift_c) + gtzMix(make_float3(-eps), make_float3( scale + eps), ray);
    const float3 next_intersections = (next_boundary - start) / ray;
    t_next = max(min(next_intersections.x, min(next_intersections.y, next_intersections.z)), t_next + perBatchData.MIN_STEP_SIZE);
}

__device__ inline bool testOccupancy(
        const int face,
        uint3 cell_coord,
        uint& scale,
        uint& fineAtlasCoords)
{

    const uint3 cell_coord_s0 = cell_coord >> 0u;
    const uint3 cell_coord_s2 = cell_coord >> 2u;
    const uint3 cell_coord_s4 = cell_coord >> 4u;
    const uint3 cell_coord_s6 = cell_coord >> 6u;


    const int4 coarserRes = perBatchData.envmap.frustum_coarser_res[face];
    const uint idx_s6 = cell_coord_s6.x +
                            cell_coord_s6.y * coarserRes.x +
                            cell_coord_s6.z * coarserRes.x * coarserRes.y;

    const uint64_t mask_s4 = perBatchData.envmap.coarse_occupancy_masks[face][idx_s6];

    if(mask_s4 == 0){
        scale = 64;
        return false;
    }

    const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
    if(!checkMask(mask_s4, suffix_s4)){
        scale = 16;
        return false;
    }

    const int idx_s4 = perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4];
    const uint64_t mask_s2 = perBatchData.envmap.fine_occupancy_masks[idx_s4];
    const uint suffix_s2 =  wind3D(cell_coord_s2 & 3u, 4u);
    if(!checkMask(mask_s2, suffix_s2)){
        scale = 4;
        return false;
    }

    fineAtlasCoords = idx_s4 << 6 | suffix_s2;
    const int idx_s2 = perBatchData.envmap.fine_occupancy[fineAtlasCoords];
    const uint64_t mask_s0 = perBatchData.envmap.voxel_lerp_masks[idx_s2];
    const uint suffix_s0 =  wind3D(cell_coord_s0 & 3u, 4u);
    if(!checkMask(mask_s0, suffix_s0)){
        scale = 1;
        return false;
    }

    return true;
}

__device__ void query_grid_s0(const int3 frustum_coords, const int face,
                                  int& block_id, uint64_t& mask, const bool lerpMasks){
    const int3 cell_coord_s0 = frustum_coords;
    const int3 cell_coord_s2 = cell_coord_s0 >> 2u;
    const int3 cell_coord_s4 = cell_coord_s0 >> 4u;
    const int3 cell_coord_s6 = cell_coord_s0 >> 6u;

    const int4 res = perBatchData.envmap.frustum_voxel_res[face];

    block_id = -1;
    mask = uint64_t(0);

    if( cell_coord_s0.x >= 0 &&
        cell_coord_s0.y >= 0 &&
        cell_coord_s0.z >= 0 &&
        cell_coord_s0.x < res.x &&
        cell_coord_s0.y < res.y &&
        cell_coord_s0.z < res.z)
    {
        const int4 coarserRes = perBatchData.envmap.frustum_coarser_res[face];
        const uint idx_s6 = cell_coord_s6.x +
                            cell_coord_s6.y * coarserRes.x +
                            cell_coord_s6.z * coarserRes.x * coarserRes.y;

        const uint64_t mask_s4 = perBatchData.envmap.coarse_occupancy_masks[face][idx_s6];
        const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
        if(checkMask(mask_s4, suffix_s4)){
            const int idx_s4 = perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4];
            const uint64_t mask_s2 = perBatchData.envmap.fine_occupancy_masks[idx_s4];
            const uint suffix_s2 =  wind3D(cell_coord_s2 & 3u, 4u);
            if(checkMask(mask_s2, suffix_s2)){
                const int idx_s2 = perBatchData.envmap.fine_occupancy[idx_s4 << 6 | suffix_s2];
                const uint64_t mask_s0 = lerpMasks ?
                        perBatchData.envmap.voxel_lerp_masks[idx_s2] :
                        perBatchData.envmap.voxel_masks[idx_s2];
                block_id = idx_s2;
                mask = mask_s0;
            }
        }
    }
}

struct ProjectiveRayData{
    float3 C;
    float3 R;
    float u_end;
    int face;
    int exit_face;
};

__device__ inline void frustum_travel(const float3 camPos, const float3 ray, ProjectiveRayData& data){

    float3 world_start = camPos - perBatchData.envmap.center;
    if(data.face == -1){
        float tmin_envmap, tmax_envmap;
        const bool ok_envmap = rayVSbox(world_start, 1.0f / ray,
                                  perBatchData.envmap.far_planes * -1.0f,
                                  perBatchData.envmap.far_planes * +1.0f, tmin_envmap, tmax_envmap);

        if(!ok_envmap){
            return;
        }

        float tmin_scene, tmax_scene;
        const bool ok_scene = rayVSbox(world_start, 1.0f / ray,
                                 perBatchData.envmap.half_extents * -1.0f,
                                 perBatchData.envmap.half_extents * +1.0f, tmin_scene, tmax_scene);


        if(ok_scene) {
            // the ray hits the scene bounding box

            if(tmin_scene < 0.0f){
                // we are inside the box
            }else{
                // we are in front of the box
            }

            // take the exit point in all cases since we ignore the portion of the volume before the box
            world_start += tmax_scene * ray;
        }else{
            if(tmin_envmap >= 0.0f){ // we are outside the envmap, move forward until we start in it.
                world_start += tmin_envmap * ray;
            }
        }

        // Find which region the starting point is in.
        int face = -1;
        {
            const float3 unit_start = world_start / perBatchData.envmap.half_extents; // make it as if the box is a unit cube
            if(fabs(unit_start.x) >= fabs(unit_start.y)){
                if(fabs(unit_start.x) >= fabs(unit_start.z)){
                    face = unit_start.x >= 0.0f ? 0 : 1; // +X or -X
                }else{
                    face = unit_start.z >= 0.0f ? 4 : 5; // +Z or -Z
                }
            }else if(fabs(unit_start.y) >= fabs(unit_start.z)){
                face = unit_start.y >= 0.0f ? 2 : 3; // +Y or -Y
            }else{
                face = unit_start.z >= 0.0f ? 4 : 5; // +Z or -Z
            }

        }

        data.face = face;
    }else{
        data.face = data.exit_face;
    }

    // Apply the rotation
    float3 C = world_start, R = ray;
    switch (data.face) {
        case PX: // positive X
            C = make_float3(C.z, C.y, -C.x);
            R = make_float3(R.z, R.y, -R.x);
            break;
        case NX: // negative X
            C = make_float3(C.z, C.y, C.x);
            R = make_float3(R.z, R.y, R.x);
            break;
        case PY: // positive Y
            C = make_float3(C.z, C.x, -C.y);
            R = make_float3(R.z, R.x, -R.y);
            break;
        case NY: // negative Y
            C = make_float3(C.z, C.x, C.y);
            R = make_float3(R.z, R.x, R.y);
            break;
        case PZ: // positive Z
            C = make_float3(C.x, C.y, -C.z);
            R = make_float3(R.x, R.y, -R.z);
            break;
        case NZ: // negative Z
            C = make_float3(C.x, C.y, C.z);
            R = make_float3(R.x, R.y, R.z);
            break;
        default:
            break;
    }

    const float4 proj = perBatchData.envmap.frustum_proj[data.face]; // (fx, fy, k1, k2)
    const float3 K = make_float3(proj.x, proj.y, proj.z);

    const float parallel_eps = 1.0E-6f;
    const bool parallel = fabs(R.z) < parallel_eps; // Test if ray is parallel to near / far planes
    const float3 near_planes = perBatchData.envmap.near_planes;
    const float near = data.face/2 == 0 ? near_planes.x : (data.face/2 == 1 ? near_planes.y : near_planes.z);

    if(C.z > -near){
        // the starting point is behind the view frustum's near plane
        if(R.z < -parallel_eps){
            // the ray is going towards the view frustum's far plane
            float t = (-near - C.z) / R.z; // move the starting point to the near plane
            C += t * R;
        }else{
            // we are going parallel or away from the frustum, abort.
            data.face = -1;
            return;
        }
    }

    const float z = C.z;
    const float rz = R.z;
    if(parallel){
        data.C = (K * C + make_float3(0, 0, proj.w)) / -z;
        data.R = (K * R) / -z;
    }else{
        data.C = (K * R) / -rz;
        data.R = K * C + make_float3(0, 0, proj.w) + z * data.C;
        // u = -1 / (z+t*rz)
        const float u0 = -1.0f / z; // u(0)
        data.C += data.R * u0;
    }

    // Change of reference frame from ndc space [-1, +1]^3 to voxel space [0.5, N-0.5]^3
    const int4 res = perBatchData.envmap.frustum_voxel_res[data.face];
    const float3 res_f = make_float3(res.x-1, res.y-1, res.z-1);
    // ((C + u * R) * 0.5 + 0.5) * res_f = (C * 0.5 + 0.5) * res_f + u * R * 0.5 * res_f
    data.C = (data.C * 0.5f + 0.5f) * res_f + 0.5f; // add 0.5 to convert [0, N-1]^3 to [0.5, N-0.5]^3
    data.R = normalize(data.R * 0.5f * res_f);

    // use a small epsilon to restrict the ray within the grid
    float umin, umax;
    rayVSbox(data.C, 1.0f/data.R, make_float3(0.5f), res_f+make_float3(0.5f), umin, umax);

    if(parallel){
        // from max(umin, 0) to umax
        data.C += data.R * max(umin, 0.0f);
        data.u_end = umax - max(umin, 0.0f);
    }else {
        if (rz > 0.0f) {
            // t increasing -> from u0 to umax (increasing)
            // translate the starting point to start at u=0.
            data.C += data.R * max(0.0f, umin);
            data.u_end = umax - max(0.0f, umin);
        } else {
            // t increasing -> from u0 to umin (decreasing)
            // translate the starting point to start at u=0.
            // flip the ray to move towards increasing values of u.
            data.C += data.R * min(0.0f, umax);
            data.u_end = min(0.0f, umax) - umin;
            data.R = -data.R;
        }
    }

    const float3 exit_point = data.C + data.R * data.u_end; // in [0.5, N-0.5]^3
    const float3 unit_exit_point = (exit_point-0.5f) / res_f * 2.0f - 1.0f; // make it as if the frustum is a unit cube

    int exit_face = -1;
    if(fabs(unit_exit_point.x) >= fabs(unit_exit_point.y)){
        if(fabs(unit_exit_point.x) >= fabs(unit_exit_point.z)){
            exit_face = unit_exit_point.x >= 0.0f ? 0 : 1; // +X or -X
        }else{
            exit_face = unit_exit_point.z >= 0.0f ? 4 : 5; // +Z or -Z
        }
    }else if(fabs(unit_exit_point.y) >= fabs(unit_exit_point.z)){
        exit_face = unit_exit_point.y >= 0.0f ? 2 : 3; // +Y or -Y
    }else{
        exit_face = unit_exit_point.z >= 0.0f ? 4 : 5; // +Z or -Z
    }

    data.exit_face = frustum_adjacency[data.face][exit_face];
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

template<bool forward>
__global__ void kernel_envmap_render_forward_backward(){

    RayData rayData{};
    float4 dLoss_dCinf_transmittance = make_float4(0.0f);
    float4 cinf_transmittance = make_float4(0.0f);

    const int2 pixelCoords = make_int2((int)blockIdx.x, (int)blockIdx.y) * 8 + make_int2((int)threadIdx.x, (int)threadIdx.y);
    rayData = computeRayDataDense(perCamData, pixelCoords);

    if(!forward){
        if(pixelCoords.x < perCamData.surfSizes.x && pixelCoords.y < perCamData.surfSizes.y){
            cinf_transmittance = read_half4_from_surface(perCamData.envmap_surf_Cinf_Tinf, pixelCoords).to_float4();
            dLoss_dCinf_transmittance = read_half4_from_surface(perCamData.envmap_surf_dLoss_dCinf_Tinf, pixelCoords).to_float4();
        }
    }

    const float3 Cinf = make_float3(cinf_transmittance);
    const float Tinf = float(cinf_transmittance.w);
    const float3 dLoss_dCinf = make_float3(dLoss_dCinf_transmittance);
    const float dLoss_dTinf = float(dLoss_dCinf_transmittance.w);

    float transmittance = 1.0f;
    float3 C_partial = make_float3(0.0f);

    ProjectiveRayData data;
    data.face = -1;
    data.exit_face = 0;

    const bool isDebugRay = forward && make_int2(blockIdx.x*8+threadIdx.x,blockIdx.y*8+threadIdx.y) == perCamData.mousePos;

    int iterations = 0;
    int outer_iterations = 0;
    while(data.exit_face != -1 && outer_iterations++ < 4){
        frustum_travel(rayData.camCenter, rayData.ray, data);
        if(data.face == -1){
            break;
        }

        const int4 voxel_res = perBatchData.envmap.frustum_voxel_res[data.face];
        const float3 res_f = make_float3(voxel_res.x, voxel_res.y, voxel_res.z) - 0.51f;


        float previous_tsdf = -10.0f; // init
        Half4 dLoss_dsample = Half4(0.0f);
        int previous_indices[8];
        float3 previous_fract = make_float3(0.0f);

        previous_indices[0] = -1;

        float u = 0.0f;
        float du = perBatchData.MAX_STEP_SIZE;
        while(u <= data.u_end){
            const float3 grid_pos = fmaxf(fminf(data.C + data.R * u, res_f), make_float3(0.51f)); // in [0.5, N-0.5[
            const float3 grid_pos_offset = grid_pos - 0.5f;
            const uint3 cell_coords = make_uint3((uint)grid_pos_offset.x, (uint)grid_pos_offset.y, (uint)grid_pos_offset.z);

            uint fineAtlasCoords;
            uint scale; // How many voxels to skip: 1, 4, 16, 64
            const bool should_sample = testOccupancy(data.face, cell_coords, scale, fineAtlasCoords);


            if(!should_sample) {
                nextGridIntersection(data.C, data.R, cell_coords & (~(scale-1u)), float(scale), u);
                if(isDebugRay && iterations < perCamData.dda_max_iterations){
                    perCamData.envmap_dda_data[3*iterations+0] = make_float4(unproject2world(grid_pos, data.face), __int_as_float(0xFF0000FF));
                    perCamData.envmap_dda_data[3*iterations+1] = make_float4(0, 0, 0, 0);
                    perCamData.envmap_dda_data[3*iterations+2] = make_float4(0, transmittance, 0, 1.0f);
                }
                previous_indices[0] = -1;
            } else {
                uint voxel_indices[8];
                {
                    struct neighborhood{
                        int4 c0;
                        int4 c1;
                    };
                    const neighborhood neighbors = ((neighborhood*)perBatchData.envmap.fine_occupancy_neighbors)[fineAtlasCoords];
                    int4 c0 = neighbors.c0;
                    int4 c1 = neighbors.c1;

                    const uint3 subcoords = cell_coords & 3u;
                    const uint3 subcoords_next = (subcoords + 1u) & 3u;
                    const bool fx = subcoords.x == 3;
                    const bool fy = subcoords.y == 3;
                    const bool fz = subcoords.z == 3;

                    if(!fz) c1 = c0;

                    const uint3 m0 = make_uint3(subcoords.x, subcoords.y << 2u, subcoords.z << 4u);
                    const uint3 m1 = make_uint3(subcoords_next.x, subcoords_next.y << 2u, subcoords_next.z << 4u);

                    voxel_indices[0] = (c0.x << 6u) | m0.x | m0.y | m0.z;
                    voxel_indices[1] = ((fx ? c0.y : c0.x) << 6u) | m1.x | m0.y | m0.z;
                    if(fy) {c0.x = c0.z; c0.y = c0.w;}
                    voxel_indices[2] = (c0.x << 6u) | m0.x | m1.y | m0.z;
                    voxel_indices[3] = ((fx ? c0.y : c0.x) << 6u) | m1.x | m1.y | m0.z;
                    c0 = c1;
                    voxel_indices[4] = (c0.x << 6u) | m0.x | m0.y | m1.z;
                    voxel_indices[5] = ((fx ? c0.y : c0.x) << 6u) | m1.x | m0.y | m1.z;
                    if(fy) {c0.x = c0.z; c0.y = c0.w;}
                    voxel_indices[6] = (c0.x << 6u) | m0.x | m1.y | m1.z;
                    voxel_indices[7] = ((fx ? c0.y : c0.x) << 6u) | m1.x | m1.y | m1.z;

                }

                const float3 fract = grid_pos_offset - make_float3(cell_coords);
                const __half lerpWeights[8] = {
                        lerp3D(fract, 0),
                        lerp3D(fract, 1),
                        lerp3D(fract, 2),
                        lerp3D(fract, 3),
                        lerp3D(fract, 4),
                        lerp3D(fract, 5),
                        lerp3D(fract, 6),
                        lerp3D(fract, 7)
                };

                Half4 sample = Half4(0.0f);
                {
                    sample += ((Half4*)perBatchData.envmap.predictions)[voxel_indices[0]] * lerp3D(fract, 0);
                    sample += ((Half4*)perBatchData.envmap.predictions)[voxel_indices[1]] * lerp3D(fract, 1);
                    sample += ((Half4*)perBatchData.envmap.predictions)[voxel_indices[2]] * lerp3D(fract, 2);
                    sample += ((Half4*)perBatchData.envmap.predictions)[voxel_indices[3]] * lerp3D(fract, 3);
                    sample += ((Half4*)perBatchData.envmap.predictions)[voxel_indices[4]] * lerp3D(fract, 4);
                    sample += ((Half4*)perBatchData.envmap.predictions)[voxel_indices[5]] * lerp3D(fract, 5);
                    sample += ((Half4*)perBatchData.envmap.predictions)[voxel_indices[6]] * lerp3D(fract, 6);
                    sample += ((Half4*)perBatchData.envmap.predictions)[voxel_indices[7]] * lerp3D(fract, 7);
                }
                const float4 sample4f = sample.to_float4();
                const float tsdf = sample4f.x;
                const float3 color = make_float3(sample4f.y, sample4f.z, sample4f.w);

                float dalpha_dprevious_tsdf = 0.0f;
                float dalpha_dtsdf = 0.0f;
                float alpha = 1.0f;

                if(previous_tsdf > tsdf){
                    const float s = perBatchData.density;
                    const float a = __expf(-s * tsdf);
                    const float b = __expf(-s * previous_tsdf);
                    const float inv = 1.0f / (1.0f + a);
                    alpha = (1.0f + b) / (1.0f + a);
                    const float k1 = a * alpha * inv;
                    const float k2 = b * inv;
                    dalpha_dtsdf = s * k1;
                    dalpha_dprevious_tsdf = -s * k2;
                }

                const float NdotV = clamp(2.0f * (previous_tsdf - tsdf) / du * perBatchData.TSDFInverseSlope, 0.01f, 1.0f);

                const float weight = transmittance * (1.0f - alpha);
                C_partial += color * weight;

                if(!forward){
                    const float dLoss_dalpha = (-dot(dLoss_dCinf, color) * transmittance +
                                                (dot(dLoss_dCinf, Cinf - C_partial) + dLoss_dTinf * Tinf) / alpha);
                    if(previous_indices[0] != -1){
                        dLoss_dsample.xy.x += dLoss_dalpha * dalpha_dprevious_tsdf;
                        // write the gradients of the previous iteration
                        global_atomicAdd(((Half4*)perBatchData.envmap.predictions_grads)[previous_indices[0]], dLoss_dsample * lerp3D(previous_fract, 0));
                        global_atomicAdd(((Half4*)perBatchData.envmap.predictions_grads)[previous_indices[1]], dLoss_dsample * lerp3D(previous_fract, 1));
                        global_atomicAdd(((Half4*)perBatchData.envmap.predictions_grads)[previous_indices[2]], dLoss_dsample * lerp3D(previous_fract, 2));
                        global_atomicAdd(((Half4*)perBatchData.envmap.predictions_grads)[previous_indices[3]], dLoss_dsample * lerp3D(previous_fract, 3));
                        global_atomicAdd(((Half4*)perBatchData.envmap.predictions_grads)[previous_indices[4]], dLoss_dsample * lerp3D(previous_fract, 4));
                        global_atomicAdd(((Half4*)perBatchData.envmap.predictions_grads)[previous_indices[5]], dLoss_dsample * lerp3D(previous_fract, 5));
                        global_atomicAdd(((Half4*)perBatchData.envmap.predictions_grads)[previous_indices[6]], dLoss_dsample * lerp3D(previous_fract, 6));
                        global_atomicAdd(((Half4*)perBatchData.envmap.predictions_grads)[previous_indices[7]], dLoss_dsample * lerp3D(previous_fract, 7));
                    }

                    #pragma unroll
                    for(int i=0; i<8; i++){
                        previous_indices[i] = voxel_indices[i];
                    }
                    dLoss_dsample = Half4(dLoss_dalpha * dalpha_dtsdf, weight * dLoss_dCinf);
                    previous_fract = fract;
                }

                if(isDebugRay && iterations < perCamData.dda_max_iterations){
                    perCamData.envmap_dda_data[3*iterations+0] = make_float4(unproject2world(grid_pos, data.face), __int_as_float(0xFF00FF00));
                    perCamData.envmap_dda_data[3*iterations+1] = make_float4(0, 0, 0, 0);
                    perCamData.envmap_dda_data[3*iterations+2] = make_float4(tsdf, transmittance, 0, alpha);
                }

                if(transmittance > perBatchData.TransmittanceStep){
                    // Adaptive step
                    const float target_alpha = 1.0f - perBatchData.TransmittanceStep / transmittance;
                    const float target_tsdf = -1.0f / perBatchData.density * __logf((1.0f + __expf(-perBatchData.density * tsdf)) / target_alpha - 1.0f);
                    const float delta_tsdf =  tsdf - target_tsdf;
                    du = delta_tsdf * perBatchData.TSDFInverseSlope * 2.0f / NdotV;
                    du = clamp(du, perBatchData.MIN_STEP_SIZE, perBatchData.MAX_STEP_SIZE);
                }else{
                    du = perBatchData.MAX_STEP_SIZE;
                }

                transmittance *= alpha;
                if(transmittance < perBatchData.min_transmittance){
                    transmittance = 0.0f;
                    break;
                }

                previous_tsdf = tsdf;

                if(u + du < data.u_end){
                    u += du;
                }else if(u != data.u_end){
                    u = data.u_end;
                }else{
                    iterations++;
                    break;
                }
            }

            iterations++;
            if(iterations > 400){
                break;
            }
        }

        if(transmittance < perBatchData.min_transmittance){
            break;
        }
    }


    if(forward){
        if(pixelCoords.x < perCamData.surfSizes.x && pixelCoords.y < perCamData.surfSizes.y){
            write_half4_to_surface(perCamData.envmap_surf_Cinf_Tinf, Half4(C_partial, transmittance), pixelCoords.x, pixelCoords.y);
        }

        if(isDebugRay && iterations < perCamData.dda_max_iterations){
            perCamData.envmap_dda_data[3*iterations+0] = make_float4(0, 0, 0, 0);
            perCamData.envmap_dda_data[3*iterations+1] = make_float4(0, 0, 0, 0);
            perCamData.envmap_dda_data[3*iterations+2] = make_float4(0, 0, 0, 0);
        }
    }

}

__device__ inline int mat_offset(const int x, const int y, const int ldm){
    return x + y * ldm;
}

template<typename A>
__device__ inline void apply_d_activation(
        const wmma::fragment<wmma::accumulator, 16, 16, 16, __half>& accumulator,
        wmma::fragment<wmma::accumulator, 16, 16, 16, __half>& dst_tile) {
    const A activation;
    #pragma unroll
    for(int i=0; i<8; i++){
        const __half2 v = __halves2half2(accumulator.x[2*i+0], accumulator.x[2*i+1]) *
                          activation.d(__halves2half2(dst_tile.x[2*i+0], dst_tile.x[2*i+1]));
        dst_tile.x[2*i+0] = v.x;
        dst_tile.x[2*i+1] = v.y;
    }
}

template <typename Activation>
__device__ inline void apply_activation(wmma::fragment<wmma::accumulator, 16, 16, 16, __half>& accumulator,
                                        Activation activation){
    #pragma unroll
    for(int i=0; i<accumulator.num_elements/2; i++){
        const __half2 v = activation(__halves2half2(accumulator.x[2*i+0], accumulator.x[2*i+1]));
        accumulator.x[2*i+0] = v.x;
        accumulator.x[2*i+1] = v.y;
    }
}

template <typename Activation>
__device__ inline void mat_mul(__half* const smem_src, __half* const smem_dst, const int ldm, const int col,
                               const wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major>&  LeftMat,
                               Activation activation){
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    wmma::load_matrix_sync(frag, smem_src + col, ldm);
    wmma::mma_sync(accumulator, LeftMat, frag, accumulator);
    apply_activation(accumulator, activation);
    wmma::store_matrix_sync(smem_dst + col, accumulator, ldm, wmma::mem_row_major);
}

template<wmma::layout_t layout>
__device__ void wmma_atomic_add(float *__restrict__ p, const wmma::fragment<wmma::accumulator, 16, 16, 16, __half>& a, unsigned ldm){

    static_assert(layout == wmma::mem_row_major, "not implemented");

    const int lane_id = int(threadIdx.x) % 32;
    const int x = 2 * (lane_id % 4);
    const int y = lane_id / 4;

    atomicAdd(p + mat_offset(x + 0, y + 0, ldm), a.x[0]);
    atomicAdd(p + mat_offset(x + 1, y + 0, ldm), a.x[1]);

    atomicAdd(p + mat_offset(x + 0, y + 8, ldm), a.x[2]);
    atomicAdd(p + mat_offset(x + 1, y + 8, ldm), a.x[3]);

    atomicAdd(p + mat_offset(x + 8, y + 0, ldm), a.x[4]);
    atomicAdd(p + mat_offset(x + 9, y + 0, ldm), a.x[5]);

    atomicAdd(p + mat_offset(x + 8, y + 8, ldm), a.x[6]);
    atomicAdd(p + mat_offset(x + 9, y + 8, ldm), a.x[7]);

}

__launch_bounds__(1024)
__global__ void kernel_envmap_predict_forward(){
    const uint BATCH_SIZE = blockDim.x;
    const int ldm = BATCH_SIZE + 8;

    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> A;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> B;
    wmma::load_matrix_sync(A, (__half*)perBatchData.envmap.mlp.coeffs_16f, 16);
    wmma::load_matrix_sync(B, (__half*)perBatchData.envmap.mlp.coeffs_16f+256, 16);

    extern __shared__ __half smem[]; // ldm * 16
    __shared__ __half2 C16f[3 * 8];

    if(threadIdx.x < 3*8){
        C16f[threadIdx.x] = ((__half2*)(perBatchData.envmap.mlp.coeffs_16f+512))[threadIdx.x];
    }
    __syncthreads();

    auto mat_store = [smem=smem, ldm=ldm](int n, Half4 val){
        const int idx = int(threadIdx.x);
        smem[idx + (4*n+0) * ldm] = val.x();
        smem[idx + (4*n+1) * ldm] = val.y();
        smem[idx + (4*n+2) * ldm] = val.z();
        smem[idx + (4*n+3) * ldm] = val.w();
    };
    auto mat_load = [smem=smem, ldm=ldm](int n){
        const int idx = int(threadIdx.x);
        return Half4(
            smem[idx + (4*n+0) * ldm],
            smem[idx + (4*n+1) * ldm],
            smem[idx + (4*n+2) * ldm],
            smem[idx + (4*n+3) * ldm]
            );
    };

    for(int block_id = int(blockIdx.x * blockDim.x + threadIdx.x) / 64; block_id < perBatchData.envmap.num_voxel_tiles; block_id += int(blockDim.x * gridDim.x) / 64){
        if(((perBatchData.envmap.visibility[block_id / 32] >> (block_id % 32)) & 1) == 0){
            continue;
        }

        const EnvmapBlock desc = perBatchData.envmap.voxel_tiles[block_id];
        const int3 local_coords = make_int3(int(threadIdx.x)%4, (int(threadIdx.x)/4)%4, (int(threadIdx.x)/16)%4);
        const bool ok = checkMask(perBatchData.envmap.voxel_masks[block_id], local_coords);
        const int face = desc.face;
        const int3 cell_coord_s0 = make_int3(desc.x, desc.y, desc.z) * 4 + local_coords;
        const int3 cell_coord_s4 = cell_coord_s0 >> 4;
        const int3 cell_coord_s6 = cell_coord_s0 >> 6;

        const int4 frustum_coarser_res = perBatchData.envmap.frustum_coarser_res[face];
        const int idx_s6 =  cell_coord_s6.x +
                            cell_coord_s6.y * frustum_coarser_res.x +
                            cell_coord_s6.z * frustum_coarser_res.x * frustum_coarser_res.y;
        const uint suffix_s4 = wind3D(cell_coord_s4 & 3u, 4u);
        const int idx_s4 = perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4];

        const float3 frac = (make_float3(cell_coord_s0%16) + 0.5f) / 16.0f;
        float3 fetchCoords = make_float3(make_float2(unwind2D(idx_s4, perBatchData.envmap.packed_angular_features_half_dims) ), 0) * 2.0f;
        fetchCoords += frac + 0.5f;

        const auto lerp_beta_j = [&](const int j){
            return Half4(tex3D<float4>(perBatchData.envmap.angular_features_tex, fetchCoords.x, fetchCoords.y, fetchCoords.z + float(j*2)));
        };

        const int SH_Order = perBatchData.envmap.SH_Order;
        const float3 world_coords = unproject2world(cell_coord_s0, face);
        const float3 V = normalize(world_coords - perCamData.camCenter);
        const float x = V.x, y = V.y, z = V.z;

        Half4 F_angular = Half4();
        F_angular += lerp_beta_j(0);
        if(SH_Order >= 2){
            F_angular += lerp_beta_j(1) * x;
            F_angular += lerp_beta_j(2) * y;
            F_angular += lerp_beta_j(3) * z;
        }

        if(SH_Order >= 3){
            F_angular += lerp_beta_j(4) * (x*y);
            F_angular += lerp_beta_j(5) * (y*z);
            F_angular += lerp_beta_j(6) * (3.0f*z*z - 1.0f);
            F_angular += lerp_beta_j(7) * (x*z);
            F_angular += lerp_beta_j(8) * (x*x-y*y);
        }

        if(SH_Order >= 4){
            F_angular += lerp_beta_j( 9) * y * (3.0f * x*x - y*y);
            F_angular += lerp_beta_j(10) * (x*y*z);
            F_angular += lerp_beta_j(11) * y * (5.0f*z*z - 1.0f);
            F_angular += lerp_beta_j(12) * z * (5.0f*z*z - 3.0f);
            F_angular += lerp_beta_j(13) * x * (5.0f*z*z - 1.0f);
            F_angular += lerp_beta_j(14) * z * (x*x - y*y);
            F_angular += lerp_beta_j(15) * x * (x*x - 3.0f*y*y);
        }

        const int N = block_id * 64 + int(threadIdx.x % 64);
        const Half4 F_surface = ((Half4*)perBatchData.envmap.convolved_features)[N];
        mat_store(0, F_surface);
        mat_store(1, F_angular);
        mat_store(2, Half4(0.0f, 0.0f, 0.0f, 0.0f));
        mat_store(3, Half4(0.0f, 0.0f, 0.0f, 0.0f));

        __syncwarp();

        const int col = int(threadIdx.x/32)*32;

        // First layer
        mat_mul(smem, smem, ldm, col +  0, A, ACTIVATION_A());
        mat_mul(smem, smem, ldm, col + 16, A, ACTIVATION_A());
        __syncwarp();

        // Second layer
        mat_mul(smem, smem, ldm, col +  0, B, ACTIVATION_B());
        mat_mul(smem, smem, ldm, col + 16, B, ACTIVATION_B());
        __syncwarp();

        const Half4 f0 = mat_load(0);
        const Half4 f1 = mat_load(1);
        const Half4 f2 = mat_load(2);
        const Half4 f3 = mat_load(3);

        // Third layer
        float rgb[3];
        #pragma unroll
        for(int i=0; i<3; i++){
            ACTIVATION_C activation;
            __half2 tmp = __float2half2_rn(0.0f);
            tmp += C16f[8 * i + 0] * f0.xy + C16f[8 * i + 1] * f0.zw;
            tmp += C16f[8 * i + 2] * f1.xy + C16f[8 * i + 3] * f1.zw;
            tmp += C16f[8 * i + 4] * f2.xy + C16f[8 * i + 5] * f2.zw;
            tmp += C16f[8 * i + 6] * f3.xy + C16f[8 * i + 7] * f3.zw;
            rgb[i] = activation(tmp.x + tmp.y);
        }

        const float tsdf = ((__half*)perBatchData.envmap.convolved_tsdfs)[N];
        ((Half4*)perBatchData.envmap.predictions)[N] = ok ? Half4(tsdf, rgb[0], rgb[1], rgb[2]) : Half4();

    }

}

__launch_bounds__(1024)
__global__ void kernel_envmap_predict_backward(const bool do_minimum, const bool test_mlp_frwd, const bool test_mlp_bckw, const bool test_sh_bckw){
    // X, Y, Z, A, B, PADDING
    const uint BATCH_SIZE = 1024; //blockDim.x;
    const int ldm = BATCH_SIZE*3+16+16+8;

    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> dA16f;
    wmma::fragment<wmma::accumulator, 16, 16, 16, __half> dB16f;
    wmma::fill_fragment(dA16f, 0.0f);
    wmma::fill_fragment(dB16f, 0.0f);

    extern __shared__ __half smem[]; // ldm * 16
    __shared__ __half2 C16f[3 * 8];
    __shared__ float dC32f[3 * 16];

    __half* const X = smem + BATCH_SIZE*0;
    __half* const Y = smem + BATCH_SIZE*1;
    __half* const Z = smem + BATCH_SIZE*2;
    __half* const A16f = smem + BATCH_SIZE*3;
    __half* const B16f = smem + BATCH_SIZE*3 + 16;

    if(threadIdx.x < 16*16){
        int x = threadIdx.x % 16;
        int y = threadIdx.x / 16;
        A16f[x + y * ldm] = ((__half*)perBatchData.envmap.mlp.coeffs_16f)[x+y*16];
        B16f[x + y * ldm] = ((__half*)perBatchData.envmap.mlp.coeffs_16f)[x+y*16+256];
    }
    if(threadIdx.x < 3*8){
        C16f[threadIdx.x] = ((__half2*)(perBatchData.envmap.mlp.coeffs_16f+512))[threadIdx.x];
    }
    if(threadIdx.x < 3*16) dC32f[threadIdx.x] = 0.0f;
    __syncthreads();

    auto mat_store = [ldm=ldm](__half* const ptr, int n, Half4 val){
        const int idx = int(threadIdx.x);
        ptr[idx + (4*n+0) * ldm] = val.x();
        ptr[idx + (4*n+1) * ldm] = val.y();
        ptr[idx + (4*n+2) * ldm] = val.z();
        ptr[idx + (4*n+3) * ldm] = val.w();
    };
    auto mat_load = [ldm=ldm](const __half* const ptr, int n){
        const int idx = int(threadIdx.x);
        return Half4(
                ptr[idx + (4*n+0) * ldm],
                ptr[idx + (4*n+1) * ldm],
                ptr[idx + (4*n+2) * ldm],
                ptr[idx + (4*n+3) * ldm]
        );
    };

    for(int block_id = int(blockIdx.x * blockDim.x + threadIdx.x) / 64; block_id < perBatchData.envmap.num_voxel_tiles; block_id += int(blockDim.x * gridDim.x) / 64){
        if(((perBatchData.envmap.visibility[block_id / 32] >> (block_id % 32)) & 1) == 0){
            continue;
        }

        const int N = block_id * 64 + int(threadIdx.x % 64);
        const EnvmapBlock desc = perBatchData.envmap.voxel_tiles[block_id];
        const int3 local_coords = unwind3D(threadIdx.x % 64, 4);
        const bool ok = checkMask(perBatchData.envmap.voxel_masks[block_id], local_coords);
        const int face = desc.face;
        const int3 cell_coord_s0 = make_int3(desc.x, desc.y, desc.z) * 4 + local_coords;
        const int3 cell_coord_s4 = cell_coord_s0 >> 4;
        const int3 cell_coord_s6 = cell_coord_s0 >> 6;

        const int4 frustum_coarser_res = perBatchData.envmap.frustum_coarser_res[face];
        const int idx_s6 =  cell_coord_s6.x +
                            cell_coord_s6.y * frustum_coarser_res.x +
                            cell_coord_s6.z * frustum_coarser_res.y * frustum_coarser_res.x;
        const uint suffix_s4 = wind3D(cell_coord_s4 & 3u, 4u);
        const int idx_s4 = perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4];

        const float3 frac = (make_float3(cell_coord_s0%16) + 0.5f) / 16.0f;
        float3 fetchCoords = make_float3(make_float2(unwind2D(idx_s4, perBatchData.envmap.packed_angular_features_half_dims) ), 0) * 2.0f;
        fetchCoords += frac + 0.5f;

        const auto lerp_beta_j = [&](const int j){
            return Half4(tex3D<float4>(perBatchData.envmap.angular_features_tex, fetchCoords.x, fetchCoords.y, fetchCoords.z + float(j*2)));
        };

        const int SH_Order = perBatchData.envmap.SH_Order;
        const float3 world_coords = unproject2world(cell_coord_s0, face);
        const float3 V = normalize(world_coords - perCamData.camCenter);
        const float x = V.x, y = V.y, z = V.z;

        Half4 F_angular = Half4();
        F_angular += lerp_beta_j(0);
        if(SH_Order >= 2){
            F_angular += lerp_beta_j(1) * x;
            F_angular += lerp_beta_j(2) * y;
            F_angular += lerp_beta_j(3) * z;
        }

        if(SH_Order >= 3){
            F_angular += lerp_beta_j(4) * (x*y);
            F_angular += lerp_beta_j(5) * (y*z);
            F_angular += lerp_beta_j(6) * (3.0f*z*z - 1.0f);
            F_angular += lerp_beta_j(7) * (x*z);
            F_angular += lerp_beta_j(8) * (x*x-y*y);
        }

        if(SH_Order >= 4){
            F_angular += lerp_beta_j( 9) * y * (3.0f * x*x - y*y);
            F_angular += lerp_beta_j(10) * (x*y*z);
            F_angular += lerp_beta_j(11) * y * (5.0f*z*z - 1.0f);
            F_angular += lerp_beta_j(12) * z * (5.0f*z*z - 3.0f);
            F_angular += lerp_beta_j(13) * x * (5.0f*z*z - 1.0f);
            F_angular += lerp_beta_j(14) * z * (x*x - y*y);
            F_angular += lerp_beta_j(15) * x * (x*x - 3.0f*y*y);
        }

        const Half4 F_surface = ((Half4*)perBatchData.envmap.convolved_features)[N];
        mat_store(X, 0, F_surface);
        mat_store(X, 1, F_angular);
        mat_store(X, 2, Half4(0.0f, 0.0f, 0.0f, 0.0f));
        mat_store(X, 3, Half4(0.0f, 0.0f, 0.0f, 0.0f));

        __syncwarp();

        const int col = int(threadIdx.x/32)*32;

        // First layer
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> A;
            wmma::load_matrix_sync(A, A16f, ldm);
            mat_mul(X, Y, ldm, col +  0, A, ACTIVATION_A());
            mat_mul(X, Y, ldm, col + 16, A, ACTIVATION_A());
            __syncwarp();
        }

        // Second layer
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> B;
            wmma::load_matrix_sync(B, B16f, ldm);
            mat_mul(Y, Z, ldm, col +  0, B, ACTIVATION_B());
            mat_mul(Y, Z, ldm, col + 16, B, ACTIVATION_B());
            __syncwarp();
        }

        const Half4 f0 = mat_load(Z, 0);
        const Half4 f1 = mat_load(Z, 1);
        const Half4 f2 = mat_load(Z, 2);
        const Half4 f3 = mat_load(Z, 3);

        // Third layer
        float rgb[3];
        #pragma unroll
        for(int i=0; i<3; i++){
            __half2 tmp = __float2half2_rn(0.0f);
            tmp += C16f[8 * i + 0] * f0.xy + C16f[8 * i + 1] * f0.zw;
            tmp += C16f[8 * i + 2] * f1.xy + C16f[8 * i + 3] * f1.zw;
            tmp += C16f[8 * i + 4] * f2.xy + C16f[8 * i + 5] * f2.zw;
            tmp += C16f[8 * i + 6] * f3.xy + C16f[8 * i + 7] * f3.zw;
            ACTIVATION_C activation;
            rgb[i] = activation(tmp.x + tmp.y);
        }
        __syncwarp();

        const Half4 dL_dorgb = ok ? ((Half4*)perBatchData.envmap.predictions_grads)[N] : Half4();
        ((__half*)perBatchData.envmap.tsdfs_grads)[N] += dL_dorgb.x();

        const Half4 dW = dL_dorgb * Half4(0.0f,
                               ACTIVATION_C().d(rgb[0]),
                               ACTIVATION_C().d(rgb[1]),
                               ACTIVATION_C().d(rgb[2]));

        // dC32f += dW @ Z.T and dZ = (C16f.T @ dW) * f'(Z)
        #pragma unroll
        for(int i=0; i<8; i++){
            const __half2 z = make_half2(
                    Z[threadIdx.x + ldm * (2 * i + 0)],
                    Z[threadIdx.x + ldm * (2 * i + 1)]);

            const __half2 gx = warpReduce(z * dW.yy(), WARP_MASK);
            const __half2 gy = warpReduce(z * dW.zz(), WARP_MASK);
            const __half2 gz = warpReduce(z * dW.ww(), WARP_MASK);

            if(threadIdx.x % 32 == 0) {
                atomicAdd(&dC32f[2*i+0 + 16 * 0], gx.x);
                atomicAdd(&dC32f[2*i+1 + 16 * 0], gx.y);
                atomicAdd(&dC32f[2*i+0 + 16 * 1], gy.x);
                atomicAdd(&dC32f[2*i+1 + 16 * 1], gy.y);
                atomicAdd(&dC32f[2*i+0 + 16 * 2], gz.x);
                atomicAdd(&dC32f[2*i+1 + 16 * 2], gz.y);
            }

            const __half2 dz = ACTIVATION_B().d(z) * (
                    C16f[i + 8 * 0] * dW.yy() +
                    C16f[i + 8 * 1] * dW.zz() +
                    C16f[i + 8 * 2] * dW.ww()
            );

            Z[threadIdx.x + ldm * (2 * i + 0)] = dz.x;
            Z[threadIdx.x + ldm * (2 * i + 1)] = dz.y;
        }
        __syncwarp();

        // Compute dB += dZ @ Y.T
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frags;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frags; // transpose the b_frags

            wmma::load_matrix_sync(a_frags, Z + mat_offset( 0 + col,  0, ldm), ldm);
            wmma::load_matrix_sync(b_frags, Y + mat_offset( 0 + col,  0, ldm), ldm);
            wmma::mma_sync(dB16f, a_frags, b_frags, dB16f);

            wmma::load_matrix_sync(a_frags, Z + mat_offset(16 + col,  0, ldm), ldm);
            wmma::load_matrix_sync(b_frags, Y + mat_offset(16 + col,  0, ldm), ldm);
            wmma::mma_sync(dB16f, a_frags, b_frags, dB16f);
        }
        __syncwarp();

        // Compute dY = (B.T @ dZ) * F(Y)
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frags; // transpose the a_frags
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frags;
            wmma::fragment<wmma::accumulator, 16, 16, 16, __half> accumulator;
            wmma::fragment<wmma::accumulator, 16, 16, 16, __half> dst_frags;

            wmma::load_matrix_sync(a_frags, B16f, ldm);

            wmma::load_matrix_sync(b_frags, Z + mat_offset(0 + col, 0, ldm), ldm);
            wmma::fill_fragment(accumulator, 0.0f);
            wmma::mma_sync(accumulator, a_frags, b_frags, accumulator);
            wmma::load_matrix_sync(dst_frags, Y + mat_offset(0 + col, 0, ldm), ldm, wmma::mem_row_major);
            apply_d_activation<ACTIVATION_B>(accumulator, dst_frags); // dst_frags = d_activation(dst_frags) * accumulator
            wmma::store_matrix_sync(Y + mat_offset(0 + col, 0, ldm), dst_frags, ldm, wmma::mem_row_major);

            wmma::load_matrix_sync(b_frags, Z + mat_offset(16 + col, 0, ldm), ldm);
            wmma::fill_fragment(accumulator, 0.0f);
            wmma::mma_sync(accumulator, a_frags, b_frags, accumulator);
            wmma::load_matrix_sync(dst_frags, Y + mat_offset(16 + col, 0, ldm), ldm, wmma::mem_row_major);
            apply_d_activation<ACTIVATION_B>(accumulator, dst_frags); // dst_frags = d_activation(dst_frags) * accumulator
            wmma::store_matrix_sync(Y + mat_offset(16 + col, 0, ldm), dst_frags, ldm, wmma::mem_row_major);
        }
        __syncwarp();

        // Compute dA += dY @ X.T
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a_frags;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b_frags; // transpose the b_frags

            wmma::load_matrix_sync(a_frags, Y + mat_offset( 0 + col,  0, ldm), ldm);
            wmma::load_matrix_sync(b_frags, X + mat_offset( 0 + col,  0, ldm), ldm);
            wmma::mma_sync(dA16f, a_frags, b_frags, dA16f);

            wmma::load_matrix_sync(a_frags, Y + mat_offset(16 + col,  0, ldm), ldm);
            wmma::load_matrix_sync(b_frags, X + mat_offset(16 + col,  0, ldm), ldm);
            wmma::mma_sync(dA16f, a_frags, b_frags, dA16f);
        }
        __syncwarp();

        // Compute dX = (A.T @ dY) * F(X), F(X) == identity
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::col_major> a_frags; // transpose the a_frags
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> b_frags;
            wmma::fragment<wmma::accumulator, 16, 16, 16, __half> accumulator;

            wmma::load_matrix_sync(a_frags, A16f, ldm);

            wmma::load_matrix_sync(b_frags, Y + mat_offset(0 + col, 0, ldm), ldm);
            wmma::fill_fragment(accumulator, 0.0f);
            wmma::mma_sync(accumulator, a_frags, b_frags, accumulator);
            wmma::store_matrix_sync(X + mat_offset(0 + col, 0, ldm), accumulator, ldm, wmma::mem_row_major);

            wmma::load_matrix_sync(b_frags, Y + mat_offset(16 + col, 0, ldm), ldm);
            wmma::fill_fragment(accumulator, 0.0f);
            wmma::mma_sync(accumulator, a_frags, b_frags, accumulator);
            wmma::store_matrix_sync(X + mat_offset(16 + col, 0, ldm), accumulator, ldm, wmma::mem_row_major);
        }
        __syncwarp();

        const Half4 dF_surface = ok ? mat_load(X, 0) : Half4();
        ((Half4*)perBatchData.envmap.features_grads)[N] += dF_surface;

        {
            const int lane = int(threadIdx.x) % 32;
            const Half4 dF_angular = ok ? mat_load(X, 1) : Half4();
            mat_store(X, 0, Half4(1.0f, x, y, z) );
            mat_store(X, 1, Half4( (x*y), (y*z), (3.0f*z*z - 1.0f), (x*z) ));
            mat_store(X, 2, Half4( (x*x-y*y), y * (3.0f * x*x - y*y), (x*y*z), y * (5.0f*z*z - 1.0f) ));
            mat_store(X, 3, Half4( z * (5.0f*z*z - 3.0f), x * (5.0f*z*z - 1.0f), z * (x*x - y*y), x * (x*x - 3.0f*y*y) ));

            mat_store(Y, 0, dF_angular * ((1.0f - frac.x) * (1.0f - frac.y) * (1.0f - frac.z)));
            mat_store(Y, 1, dF_angular * ((       frac.x) * (1.0f - frac.y) * (1.0f - frac.z)));
            mat_store(Y, 2, dF_angular * ((1.0f - frac.x) * (       frac.y) * (1.0f - frac.z)));
            mat_store(Y, 3, dF_angular * ((       frac.x) * (       frac.y) * (1.0f - frac.z)));

            mat_store(Z, 0, dF_angular * ((1.0f - frac.x) * (1.0f - frac.y) * (       frac.z)));
            mat_store(Z, 1, dF_angular * ((       frac.x) * (1.0f - frac.y) * (       frac.z)));
            mat_store(Z, 2, dF_angular * ((1.0f - frac.x) * (       frac.y) * (       frac.z)));
            mat_store(Z, 3, dF_angular * ((       frac.x) * (       frac.y) * (       frac.z)));

            __syncwarp();

            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> left[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> right[2];
            wmma::fragment<wmma::accumulator, 16, 16, 16, __half> accumulator;

            // load transposed
            wmma::load_matrix_sync(right[0], X + mat_offset( 0 + col, 0, ldm), ldm);
            wmma::load_matrix_sync(right[1], X + mat_offset(16 + col, 0, ldm), ldm);

            __syncwarp();

            wmma::fill_fragment(accumulator, 0.0f);
            wmma::load_matrix_sync(left[0], Y + mat_offset( 0 + col,  0, ldm), ldm);
            wmma::load_matrix_sync(left[1], Y + mat_offset(16 + col,  0, ldm), ldm);
            wmma::mma_sync(accumulator, left[0], right[0], accumulator);
            wmma::mma_sync(accumulator, left[1], right[1], accumulator);
            wmma::store_matrix_sync(X + mat_offset( 0 + col,  0, ldm), accumulator, ldm, wmma::mem_row_major);

            wmma::fill_fragment(accumulator, 0.0f);
            wmma::load_matrix_sync(left[0], Z + mat_offset( 0 + col,  0, ldm), ldm);
            wmma::load_matrix_sync(left[1], Z + mat_offset(16 + col,  0, ldm), ldm);
            wmma::mma_sync(accumulator, left[0], right[0], accumulator);
            wmma::mma_sync(accumulator, left[1], right[1], accumulator);
            wmma::store_matrix_sync(X + mat_offset(16 + col,   0, ldm), accumulator, ldm, wmma::mem_row_major);
            __syncwarp();

            const int SHCoeffs = SH_Order*SH_Order;
            const int coeff = lane%16;
            if(coeff < SHCoeffs){
                #pragma unroll
                for(int i=0; i<4; i++){
                    const Half4 dBeta = mat_load(X, i);
                    const int corner = 4*(lane/16)+i;
                    global_atomicAdd(&((Half4*)perBatchData.envmap.angular_features_grads)[(idx_s4*SHCoeffs + coeff)*8 + corner], dBeta);
                }
            }
            __syncwarp();

        }


    }

    __syncthreads();

    // reduce the shared mem gradients to global mem
    wmma_atomic_add<wmma::mem_row_major>((float*)perBatchData.envmap.mlp.coeffs_grads, dA16f, 16);
    wmma_atomic_add<wmma::mem_row_major>((float*)perBatchData.envmap.mlp.coeffs_grads + 256, dB16f, 16);

    for(uint i = threadIdx.x; i < 3 * 16; i += blockDim.x){
        atomicAdd((float*)perBatchData.envmap.mlp.coeffs_grads + 512 + i, dC32f[i]);
    }


}

__global__ void kernel_envmap_frustum_culling(){

    const int num_blocks = perBatchData.envmap.num_voxel_tiles;
    const int block_id = int(blockIdx.x * blockDim.x + threadIdx.x);

    bool visible = false;
    if(block_id < num_blocks){
        // x, y, z, face
        const EnvmapBlock descriptor = perBatchData.envmap.voxel_tiles[block_id];
        if(descriptor.face >= 0){
            int count = 0;
            for(int i=0; i<8; i++){
                const int3 local_coords = unwind3D(i, 2) * 3; // in [0, 3]^3
                const int3 frustum_coords = make_int3(descriptor.x, descriptor.y, descriptor.z) * 4 + local_coords;
                const float3 world_coords = unproject2world(frustum_coords, descriptor.face);
                float depth;
                float2 pixelCoords = project(perBatchData, perCamData, world_coords, depth);
                const int margin = 10;
                count += bool(depth > 0.0f &&
                              pixelCoords.x > -margin &&
                              pixelCoords.y > -margin &&
                              pixelCoords.x < perCamData.imageSizeAtLOD.x + margin &&
                              pixelCoords.y < perCamData.imageSizeAtLOD.y + margin);
            }
            visible = count > 0;
        }
    }

//    const bool visible = true;

    uint32_t mask = __ballot_sync(0xFFFFFFFF, visible);
    if(threadIdx.x % 32 == 0 && (block_id+31)/32 < (num_blocks+31)/32){
        perBatchData.envmap.visibility[block_id / 32] = mask;
    }
}


__global__ void kernel_envmap_eikonal(){
    const int block_id = int(blockIdx.x);
    const EnvmapBlock descriptor = perBatchData.envmap.voxel_tiles[block_id];
    const int face = descriptor.face;
    if(descriptor.face == -1){
        return; // not allocated
    }

    __shared__ uint64_t masks[27];
    __shared__ int block_ids[27];
    __shared__ __half tsdfs[27][64];

    const int local_idx = wind3D(threadIdx, 4);
    if(local_idx < 27){
        const int3 offset = unwind3D(local_idx, 3) - 1;
        const int3 cell_coord_s2 = make_int3(descriptor.x, descriptor.y, descriptor.z) + offset;
        query_grid_s0(cell_coord_s2 * 4, face, block_ids[local_idx], masks[local_idx], false);
    }
    __syncthreads();
    for(int i=0; i<27; i++){
        if(block_ids[i] >= 0){
            tsdfs[i][local_idx] = ((__half*)perBatchData.envmap.tsdfs)[block_ids[i] * 64 + local_idx];
        }else{
            tsdfs[i][local_idx] = __half(0.0f/0.0f); // TODO: just a sanity check, remove later
        }
    }
    __syncthreads();

    auto readCenterTSDF = [&local_idx](bool& ok){
        ok = checkMask(masks[13], local_idx);
        return tsdfs[13][local_idx];
    };
    auto readTSDF = [](const int delta, const int axis, bool& ok){
        int block = 13;
        int3 coord = make_int3(0);
        if(axis == 0){
            int d = int(threadIdx.x) + delta;
            coord = make_int3(d & 3, threadIdx.y, threadIdx.z);
            block = d < 0 ? 12 : (d >= 4 ? 14 : 13);
        }else if(axis == 1){
            int d = int(threadIdx.y) + delta;
            coord = make_int3(threadIdx.x, d & 3, threadIdx.z);
            block = d < 0 ? 10 : (d >= 4 ? 16 : 13);
        }else{
            int d = int(threadIdx.z) + delta;
            coord = make_int3(threadIdx.x, threadIdx.y, d & 3);
            block = d < 0 ? 4 : (d >= 4 ? 22 : 13);
        }
        const int n = (coord.x<<0) | (coord.y<<2) | (coord.z<<4);
        ok = checkMask(masks[block], n);
        return tsdfs[block][n];
    };

    auto finite_diffs = [](bool b1, bool b2, float f0, float f1, float f2, bool& ok){
        float f = 0.0f;
        if(b1 && b2){
            f = f1 - f2;
        }else if(b1){
            f = (f1 - f0) * 2.0f;
        }else if(b2){
            f = (f0 - f2) * 2.0f;
        }else{
            ok = false;
        }
        return f;
    };

    auto finite_diffs_xyz = [&finite_diffs, &readCenterTSDF, &readTSDF](const int scale, bool& ok){
        bool b0, b1, b2, b3, b4, b5, b6;
        float f0 = readCenterTSDF(b0);
        float f1 = readTSDF(+scale, 0, b1);
        float f2 = readTSDF(-scale, 0, b2);
        float f3 = readTSDF(+scale, 1, b3);
        float f4 = readTSDF(-scale, 1, b4);
        float f5 = readTSDF(+scale, 2, b5);
        float f6 = readTSDF(-scale, 2, b6);

        ok = b0;
        float3 N;
        N.x = finite_diffs(b1, b2, f0, f1, f2, ok);
        N.y = finite_diffs(b3, b4, f0, f3, f4, ok);
        N.z = finite_diffs(b5, b6, f0, f5, f6, ok);

        if(!ok) N = make_float3(0.0f);
        return N / float(scale);
    };

    bool ok;
    const float tsdf = readCenterTSDF(ok);
    if(ok){
        const int3 cell_coord_s0 = make_int3(descriptor.x, descriptor.y, descriptor.z)*4+make_int3(threadIdx);
        // X is the world coordinate (the rotation of the frustum is not accounted for), U is the frustum coordinate
        // the jacobian is a 3x3 diagonal matrix
//        const float3 dX_dU = normalize(unproject2world_jacobian(make_float3(cell_coord_s0)+0.5f, face));
//        const float3 dU_dX = normalize(-1.0f / dX_dU);

        const float3 N = finite_diffs_xyz(1, ok);
        const float3 nN = N * rsqrt(dot(N, N) + 1.0E-6f);

        if(ok){
            const float3 voxel_center = make_float3(threadIdx + 4); // + 0.5f;
            const float3 lookup_coord = voxel_center - nN * sign(tsdf); // - 0.5f;

            const int3 c = make_int3(lookup_coord);
            const float3 fract = lookup_coord - make_float3(c);

            const float lerpWeights[8] = {
                    lerp3D(fract, 0),
                    lerp3D(fract, 1),
                    lerp3D(fract, 2),
                    lerp3D(fract, 3),
                    lerp3D(fract, 4),
                    lerp3D(fract, 5),
                    lerp3D(fract, 6),
                    lerp3D(fract, 7)
            };

            bool lerp_ok = true;
            float lookup_tsdf = 0.0f;
            #pragma unroll
            for(int i=0; i<8; i++){
                const int3 c_i = c + unwind3D(i, 2);
                const int b = wind3D(c_i>>2, 3);
                const int k = wind3D(c_i&3, 4);
                lerp_ok = lerp_ok & checkMask(masks[b], k);
                lookup_tsdf += float(tsdfs[b][k]) * lerpWeights[i];
            }

            if(lerp_ok){
                const float S = 1.0f / perBatchData.TSDFInverseSlope;
                const float expected_tsdf = tsdf - sign(tsdf) * S;

                float dtsdf = 0.0f;
                dtsdf += 2.0f*(expected_tsdf - lookup_tsdf);
//                dtsdf += 2.0f*(expected_tsdf - lookup_tsdf) / (min(abs(expected_tsdf), abs(lookup_tsdf)) + 0.1f);

                if(isnan(dtsdf)){
                    printf("nan %f %f %f \n", tsdf, expected_tsdf, lookup_tsdf);
//                    printf("nan %f %f %f | desc: %d %d %d %d | nN: %f %f %f | c: %d %d %d\n", tsdf, expected_tsdf, lookup_tsdf,
//                           descriptor.x, descriptor.y, descriptor.z, descriptor.face,
//                           nN.x, nN.y, nN.z,
//                           c.x, c.y, c.z);
                }

                const float EikonalReg = perBatchData.envmap.EnvmapEikonal / perBatchData.InvCamsInBatch;
                ((__half*)perBatchData.envmap.tsdfs_grads)[block_id * 64 + local_idx] += dtsdf * EikonalReg;
            }

        }
    }


}

__global__ void kernel_envmap_convolve(const bool forward){

    const int block_id = int(blockIdx.x);
    const EnvmapBlock descriptor = perBatchData.envmap.voxel_tiles[block_id];
    const int face = descriptor.face;
    if(descriptor.face == -1){
        return; // not allocated
    }

    const int3 local_coords = make_int3(threadIdx);
    const int local_idx = wind3D(threadIdx, 4);

    __shared__ uint64_t masks[27];
    __shared__ int block_ids[27];
    __shared__ __half tsdfs[27][4*4*4];
    __shared__ Half4 features[27][4*4*4];
    if(local_idx < 27){
        const int3 cell_coord_s2 = make_int3(descriptor.x, descriptor.y, descriptor.z) + unwind3D(local_idx, 3) - 1;
        query_grid_s0(cell_coord_s2 * 4, face, block_ids[local_idx], masks[local_idx], false);
    }
    __syncthreads();
    #pragma unroll
    for(int i=0; i<27; i++){
        if(block_ids[i] >= 0){
            if(forward){
                tsdfs[i][local_idx] = ((__half*)perBatchData.envmap.tsdfs)[(block_ids[i] << 6) | local_idx];
                features[i][local_idx] = ((Half4*)perBatchData.envmap.features)[(block_ids[i] << 6) | local_idx];
            }else{
                tsdfs[i][local_idx] = ((__half*)perBatchData.envmap.tsdfs_grads)[block_ids[i] * 64 + local_idx];
                features[i][local_idx] = ((Half4*)perBatchData.envmap.features_grads)[block_ids[i] * 64 + local_idx];
            }
        }
    }
    __syncthreads();


    float avgTSDF = 0.0f;
    float4 avgFeature = make_float4(0.0f);
    float weight = 0.0f;
    #pragma unroll
    for(int k=-2; k<=2; k++){
        const float gz = perBatchData.gaussian_weights[abs(k)];
        #pragma unroll
        for(int j=-2; j<=2; j++){
            const float gy = perBatchData.gaussian_weights[abs(j)];
            #pragma unroll
            for(int i=-2; i<=2; i++){
                const float gx = perBatchData.gaussian_weights[abs(i)];
                const int3 c = local_coords + make_int3(i,j,k);
                const int b = wind3D((c + 4) >> 2, 3);
                const int n = wind3D((c + 4) & 3, 4);

                if(checkMask(masks[b], n)){
                    const float w = gx*gy*gz;
                    avgTSDF += float(tsdfs[b][n]) * w;
                    avgFeature += features[b][n].to_float4() * w;
                    weight += w;
                }
            }
        }
    }

    if(weight > 0){
        avgTSDF /= weight;
        avgFeature /= weight;
    }

    const bool ok = checkMask(masks[13], local_idx);
    if(ok){
        if(forward){
            ((Half4*)perBatchData.envmap.convolved_features)[block_id * 64 + local_idx] = Half4(avgFeature);
            ((__half*)perBatchData.envmap.convolved_tsdfs)[block_id * 64 + local_idx] = avgTSDF;
        }else{
            ((Half4*)perBatchData.envmap.convolved_features_grads)[block_id * 64 + local_idx] = Half4(avgFeature);
            ((__half*)perBatchData.envmap.convolved_tsdfs_grads)[block_id * 64 + local_idx] = avgTSDF;
        }
    }

    /*
    __shared__ uint64_t masks[7];
    __shared__ int block_ids[7];
    __shared__ Half4 features[7][64];
    __shared__ __half tsdfs[7][64];

    const int local_idx = wind3D(threadIdx, 4);
    if(local_idx < 7){
        const int3 offsets[7] = {
                make_int3(0,0,0),
                make_int3(+1,0,0),
                make_int3(-1,0,0),
                make_int3(0,+1,0),
                make_int3(0,-1,0),
                make_int3(0,0,+1),
                make_int3(0,0,-1)
        };

        const int3 cell_coord_s2 = make_int3(descriptor.x, descriptor.y, descriptor.z) + offsets[local_idx];
        query_grid_s0(cell_coord_s2 * 4, face, block_ids[local_idx], masks[local_idx], false);
    }
    __syncthreads();
    if(forward){
        for(int i=0; i<7; i++){
            if(block_ids[i] >= 0){
                features[i][local_idx] = ((Half4*)perBatchData.envmap.features)[block_ids[i] * 64 + local_idx];
                tsdfs[i][local_idx] = ((__half*)perBatchData.envmap.tsdfs)[block_ids[i] * 64 + local_idx];
            }
        }
    }else{
        for(int i=0; i<7; i++){
            if(block_ids[i] >= 0){
                features[i][local_idx] = ((Half4*)perBatchData.envmap.features_grads)[block_ids[i] * 64 + local_idx];
                tsdfs[i][local_idx] = ((__half*)perBatchData.envmap.tsdfs_grads)[block_ids[i] * 64 + local_idx];
            }
        }
    }
    __syncthreads();

    const bool ok = checkMask(masks[0], local_idx);
    const Half4 feature = features[0][local_idx];
    const float tsdf = tsdfs[0][local_idx];

    Half4 avgFeature = feature;
    float avgtsdf = tsdf;
    int count = 1;

    const int3 offsets[6] = {
            make_int3(+1,0,0),
            make_int3(-1,0,0),
            make_int3(0,+1,0),
            make_int3(0,-1,0),
            make_int3(0,0,+1),
            make_int3(0,0,-1)
    };
    const int b_array[6] = {
            threadIdx.x == 3 ? 1 : 0,
            threadIdx.x == 0 ? 2 : 0,
            threadIdx.y == 3 ? 3 : 0,
            threadIdx.y == 0 ? 4 : 0,
            threadIdx.z == 3 ? 5 : 0,
            threadIdx.z == 0 ? 6 : 0
    };

    #pragma unroll
    for(int i=0; i<6; i++){
        const int idx = wind3D((make_int3(threadIdx) + offsets[i]) & 3, 4);
        const int b = b_array[i];
        if(checkMask(masks[b], idx)){
            avgFeature += features[b][idx];
            avgtsdf += float(tsdfs[b][idx]);
            count++;
        }
    }
    avgFeature *= (1.0f / count);
    avgtsdf *= (1.0f / count);

    if(ok){
        if(forward){
            ((Half4*)perBatchData.envmap.convolved_features)[block_id * 64 + local_idx] = avgFeature;
            ((__half*)perBatchData.envmap.convolved_tsdfs)[block_id * 64 + local_idx] = avgtsdf;
        }else{
            ((Half4*)perBatchData.envmap.convolved_features_grads)[block_id * 64 + local_idx] = avgFeature;
            ((__half*)perBatchData.envmap.convolved_tsdfs_grads)[block_id * 64 + local_idx] = avgtsdf;
        }
    }

    */

}

__global__ void kernel_envmap_smooth_reg(){

    const int block_id = int(blockIdx.x);
    const EnvmapBlock descriptor = perBatchData.envmap.voxel_tiles[block_id];
    if(descriptor.face == -1){
        return; // not allocated
    }

    const int local_idx = wind3D(threadIdx, 4);
    const bool ok = checkMask(perBatchData.envmap.voxel_masks[block_id], local_idx);
    const int index = block_id * 64 + local_idx;

    if(ok){
        const float scaling = 2.0f * perBatchData.envmap.EnvmapSmoothness / perBatchData.InvCamsInBatch;

        const Half4 feature = ((Half4*)perBatchData.envmap.features)[index];
        const float tsdf = ((__half*)perBatchData.envmap.tsdfs)[index];

        const Half4 avgFeature = ((Half4*)perBatchData.envmap.convolved_features)[index];
        const float avgtsdf = ((__half*)perBatchData.envmap.convolved_tsdfs)[index];

        ((Half4*)perBatchData.envmap.convolved_features_grads)[index] += (feature - avgFeature) * scaling;
        ((__half*)perBatchData.envmap.convolved_tsdfs_grads)[index] += (tsdf - avgtsdf) * scaling;
    }
}

__global__ void kernel_envmap_smooth_sh_reg(){
    const int SH_Order = perBatchData.envmap.SH_Order;

    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int num_blocks = perBatchData.envmap.num_occupancy_tiles;
    const int block_id = index / (SH_Order*SH_Order*8);
    const int local_index = index % (SH_Order*SH_Order*8);

    if(block_id >= num_blocks){
        return;
    }

    EnvmapBlock descriptor = perBatchData.envmap.occupancy_tiles[block_id];
    if(descriptor.face == -1){
        return;
    }

    const Half4 data = ((Half4*)perBatchData.envmap.angular_features)[index];
    const Half4 centerValue = subgroupClusteredAdd(data, 8) * (1.0f / 8.0f);

    const int3 offsets[6] = {
            make_int3(+1, 0, 0),
            make_int3(-1, 0, 0),
            make_int3( 0, +1, 0),
            make_int3( 0, -1, 0),
            make_int3( 0, 0, +1),
            make_int3( 0, 0, -1)
    };

    float count = 1.0f;
    Half4 avgData = data;
    #pragma unroll
    for(int i=0; i<6; i++){
        const int4 res = perBatchData.envmap.frustum_coarse_res[descriptor.face];
        const int3 cell_coord_s4 = make_int3(descriptor.x, descriptor.y, descriptor.z) + offsets[i];
        const bool ok = isWithinVolumeBounds(cell_coord_s4, make_int3(res.x, res.y, res.z));
        if(!ok)continue;

        const int3 cell_coord_s6 = cell_coord_s4 >> 2;
        const int4 coarserRes = perBatchData.envmap.frustum_coarser_res[descriptor.face];
        const uint idx_s6 = cell_coord_s6.x +
                            cell_coord_s6.y * coarserRes.x +
                            cell_coord_s6.z * coarserRes.x * coarserRes.y;
        const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
        const int idx_s4 = perBatchData.envmap.coarse_occupancy[descriptor.face][idx_s6 << 6 | suffix_s4];
        if(idx_s4 < 0)continue;

        const int neighbor_index = idx_s4 * (SH_Order*SH_Order*8) + local_index;
        avgData += ((Half4*)perBatchData.envmap.angular_features)[neighbor_index];
        count += 1.0f;
    }
    avgData *= (1.0f / count);

    avgData = (avgData + centerValue) * 0.5f;
    const float scaling = 2.0f * perBatchData.envmap.EnvmapSmoothness / perBatchData.InvCamsInBatch;
    ((Half4*)perBatchData.envmap.angular_features_grads)[index] +=
            ((data - avgData) / (max(abs(data), abs(avgData)) + Half4(1.0E-3f)) + data * 0.1f) * scaling;

}

__global__ void kernel_envmap_average_sh_grads(){
    const int SH_Order = perBatchData.envmap.SH_Order;
    // sum the gradient from the overlapping corners of the neighboring coarse blocks
    // apply a smoothness regularization so that overlapping corners have identical values

    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int num_blocks = perBatchData.envmap.num_occupancy_tiles;
    const int block_id = index / (SH_Order*SH_Order*8);
    const int local_index = index % (SH_Order*SH_Order*8);

    if(block_id >= num_blocks){
        return;
    }

    const EnvmapBlock descriptor = perBatchData.envmap.occupancy_tiles[block_id];
    const int face = descriptor.face;
    if(descriptor.face == -1){
        return; // not allocated
    }

    const int3 local_block_pos = unwind3D(local_index % 8, 2);

    const float4 F = ((Half4*)perBatchData.envmap.angular_features)[index].to_float4();
    float4 avgGrads = make_float4(0.0f);
    float4 avgF = make_float4(0.0f);
    int validNeighbors = 0;

    for(int i=0; i<8; i++) {
        const int3 offset = unwind3D(i, 2);
        int3 tile_offset = make_int3(0);
        tile_offset = eqzMix(make_int3(+1), make_int3(-1), local_block_pos);
        tile_offset = eqzMix(tile_offset, make_int3(0), offset);

        const int3 neighbor_local_block_pos = eqzMix(1-local_block_pos, local_block_pos, offset);
        const int4 res = perBatchData.envmap.frustum_coarse_res[face];
        const int3 cell_coord_s4 = make_int3(descriptor.x, descriptor.y, descriptor.z) + tile_offset;
        const bool ok = isWithinVolumeBounds(cell_coord_s4, make_int3(res.x, res.y, res.z));
        if(ok) {
            const int3 cell_coord_s6 = cell_coord_s4 >> 2;
            const int4 coarserRes = perBatchData.envmap.frustum_coarser_res[face];
            const uint idx_s6 = cell_coord_s6.x +
                                cell_coord_s6.y * coarserRes.x +
                                cell_coord_s6.z * coarserRes.x * coarserRes.y;

            const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
            const int idx_s4 = perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4];

            if(idx_s4 >= 0) {
                const int neighbor_index = idx_s4 * (SH_Order*SH_Order*8) + wind3D(neighbor_local_block_pos, 2) + (local_index & (~7));
                const float4 neighbors_grad = ((Half4*)perBatchData.envmap.angular_features_grads)[neighbor_index].to_float4();
                const float4 neighbors_data = ((Half4*)perBatchData.envmap.angular_features)[neighbor_index].to_float4();
                avgF += neighbors_data;
                avgGrads += neighbors_grad;
                validNeighbors++;
            }
        }
    }

    avgF /= float(validNeighbors);
    avgGrads *= perBatchData.InvCamsInBatch;

    ((Half4*)perBatchData.envmap.angular_features_averaged_grads)[index] = Half4(avgGrads);
    ((Half4*)perBatchData.envmap.angular_features)[index] = Half4(avgF);

}

__global__ void kernel_envmap_clear_voxel_grads(){
    const int block_id = int(blockIdx.x);
    const EnvmapBlock descriptor = perBatchData.envmap.voxel_tiles[block_id];
    if(descriptor.face == -1){
        return; // not allocated
    }
    const int index = block_id * 64 + int(threadIdx.x);
    ((Half4*)perBatchData.envmap.features_grads)[index] = Half4();
    ((__half*)perBatchData.envmap.tsdfs_grads)[index] = 0.0f;
}

__global__ void kernel_envmap_clear_sh_grads(){
    const int block_id = int(blockIdx.x);
    const EnvmapBlock descriptor = perBatchData.envmap.occupancy_tiles[block_id];
    if(descriptor.face == -1){
        return; // not allocated
    }
    const int SH_Order = perBatchData.envmap.SH_Order;
    const int index = block_id * SH_Order * SH_Order * 8 + int(threadIdx.x);
    ((Half4*)perBatchData.envmap.angular_features_grads)[index] = Half4();
    ((Half4*)perBatchData.envmap.angular_features_averaged_grads)[index] = Half4();
}

__global__ void kernel_envmap_clear_mlp_grads(){
    perBatchData.envmap.mlp.coeffs_grads[threadIdx.x] = 0.0f;
}

__global__ void kernel_envmap_clear_prediction_grads(){
    const int block_id = int(blockIdx.x);
    const EnvmapBlock descriptor = perBatchData.envmap.voxel_tiles[block_id];
    if(descriptor.face == -1){
        return; // not allocated
    }
    const int index = block_id * 64 + int(threadIdx.x);
    ((Half4*)perBatchData.envmap.predictions_grads)[index] = Half4();
}

template<typename T>
__device__ void update_coeff(T& value, T& grad,
                        T& adam1, T& adam2,
                        const float2 beta,
                        const float2 biasCorrections,
                        float lr){
    grad *= perBatchData.InvCamsInBatch;
    auto new_adam1 = custom_math::lerp(grad, adam1, beta.x);
    auto new_adam2 = sqrtf(custom_math::lerp(grad*grad, adam2*adam2, beta.y));

    if(perBatchData.iteration < 50){
        lr *= custom_math::lerp(0.1f, 1.0f, float(perBatchData.iteration) / 50);
    }

    auto dv = lr * biasCorrections.x * new_adam1
              * rsqrtf(biasCorrections.y * new_adam2 * new_adam2 + 1.0E-5f);

    const float clip = 0.025f;
    auto new_value = value - clamp(dv, -clip, +clip);

    value = new_value;
    adam1 = new_adam1;
    adam2 = new_adam2;
};

__global__ void kernel_envmap_voxels_update(){
    const int block_id = int(blockIdx.x);
    const EnvmapBlock descriptor = perBatchData.envmap.voxel_tiles[block_id];
    if(descriptor.face == -1){
        return; // not allocated
    }

    const int face = descriptor.face;
    const int x = int(descriptor.x) * 4 + int(threadIdx.x /  1) % 4;
    const int y = int(descriptor.y) * 4 + int(threadIdx.x /  4) % 4;
    const int z = int(descriptor.z) * 4 + int(threadIdx.x / 16) % 4;
    const int4 res = perBatchData.envmap.frustum_voxel_res[face];

    const int index = block_id * 64 + int(threadIdx.x);

    Half4 feature_grad = ((Half4*)perBatchData.envmap.convolved_features_grads)[index];
    float tsdf_grad = ((__half*)perBatchData.envmap.convolved_tsdfs_grads)[index];
    Half4 feature = ((Half4*)perBatchData.envmap.features)[index];
    float tsdf = ((__half*)perBatchData.envmap.tsdfs)[index];

    if(x==0 || y==0 || x==res.x-1 || y == res.y-1){
        int boundary_count = 1;

        Half4 avgFeature = feature;
        float avgtsdf = tsdf;

        const auto sample_boundary = [&feature_grad, &avgFeature, &tsdf_grad, &avgtsdf, &boundary_count](const int3 coords, const int other_face){
            int block;
            uint64_t mask;
            query_grid_s0(coords, other_face, block, mask, false);
            const int suffix = wind3D(coords & 3, 4);
            if(checkMask(mask, suffix)){
                feature_grad += ((Half4*)perBatchData.envmap.convolved_features_grads)[block * 64 + suffix];
                tsdf_grad += float(((__half*)perBatchData.envmap.convolved_tsdfs_grads)[block * 64 + suffix]);
                avgFeature += ((Half4*)perBatchData.envmap.features)[block * 64 + suffix];
                avgtsdf += float(((__half*)perBatchData.envmap.tsdfs)[block * 64 + suffix]);
                boundary_count++;
            }
        };

        if(face == PX || face == NX){
            if(x == 0 || x == res.x-1){
                const int other_face = x == 0 ? NZ : PZ;
                const int4 other_res = perBatchData.envmap.frustum_voxel_res[other_face];
                sample_boundary(make_int3(face == PX ? other_res.x-1 : 0, y, z), other_face);
            }
            if(y == 0 || y == res.y-1){
                const int other_face = y == 0 ? NY : PY;
                const int4 other_res = perBatchData.envmap.frustum_voxel_res[other_face];
                sample_boundary(make_int3(x, face == PX ? other_res.y-1 : 0, z), other_face);
            }
        }

        if(face == PY || face == NY){
            if(x == 0 || x == res.x-1){
                const int other_face = x == 0 ? NZ : PZ;
                const int4 other_res = perBatchData.envmap.frustum_voxel_res[other_face];
                sample_boundary(make_int3(y, face == PY ? other_res.y-1 : 0, z), other_face);
            }
            if(y == 0 || y == res.y-1){
                const int other_face = y == 0 ? NX : PX;
                const int4 other_res = perBatchData.envmap.frustum_voxel_res[other_face];
                sample_boundary(make_int3(x, face == PY ? other_res.y-1 : 0, z), other_face);
            }
        }

        if(face == PZ || face == NZ){
            if(x == 0 || x == res.x-1){
                const int other_face = x == 0 ? NX : PX;
                const int4 other_res = perBatchData.envmap.frustum_voxel_res[other_face];
                sample_boundary(make_int3(face == PZ ? other_res.x-1 : 0, y, z), other_face);
            }
            if(y == 0 || y == res.y-1){
                const int other_face = y == 0 ? NY : PY;
                const int4 other_res = perBatchData.envmap.frustum_voxel_res[other_face];
                sample_boundary(make_int3(face == PZ ? other_res.x-1 : 0, x, z), other_face);
            }
        }

        if(boundary_count > 1){
            const float norm = (1.0f / boundary_count);
            feature_grad *= norm;
            tsdf_grad *= norm;
            feature = avgFeature * norm;
            tsdf = avgtsdf * norm;
        }

    }

    {
        float4 F = feature.to_float4();
        float4 G1 = ((Half4*)perBatchData.envmap.features_adam_g1)[index].to_float4();
        float4 G2 = ((Half4*)perBatchData.envmap.features_adam_g2)[index].to_float4();
        float4 g = feature_grad.to_float4();

        update_coeff(F, g, G1, G2,
                     perBatchData.envmap.beta,
                     perBatchData.envmap.biasCorrections,
                     perBatchData.envmap.learningRate);

        const float max_val = 5.0f;
        F = clamp(F, -max_val, +max_val);

        ((Half4*)perBatchData.envmap.features)[index] = Half4(F);
        ((Half4*)perBatchData.envmap.features_adam_g1)[index] = Half4(G1);
        ((Half4*)perBatchData.envmap.features_adam_g2)[index] = Half4(G2);
    }
    {
        float F = tsdf;
        float G1 = ((__half*)perBatchData.envmap.tsdfs_adam_g1)[index];
        float G2 = ((__half*)perBatchData.envmap.tsdfs_adam_g2)[index];
        float g = tsdf_grad;

        update_coeff(F, g, G1, G2,
                     perBatchData.envmap.beta,
                     perBatchData.envmap.biasCorrections,
                     perBatchData.envmap.learningRate);
        F = min(max(F, -10.0f), 10.0f);

        ((__half*)perBatchData.envmap.tsdfs)[index] = F;
        ((__half*)perBatchData.envmap.tsdfs_adam_g1)[index] = G1;
        ((__half*)perBatchData.envmap.tsdfs_adam_g2)[index] = G2;
    }

}

__global__ void kernel_envmap_sh_init_tex(){
    const int SH_Order = perBatchData.envmap.SH_Order;

    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int num_blocks = perBatchData.envmap.num_occupancy_tiles;
    const int block_id = index / (SH_Order*SH_Order*8);
    const int local_index = index % (SH_Order*SH_Order*8);

    if(block_id >= num_blocks){
        return;
    }

    const EnvmapBlock descriptor = perBatchData.envmap.occupancy_tiles[block_id];
    if(descriptor.face == -1){
        return; // not allocated
    }

    const float4 F = ((Half4*)perBatchData.envmap.angular_features)[index].to_float4();

    const int atlas_width = perBatchData.envmap.packed_angular_features_half_dims;
    const int2 c2d = unwind2D(block_id, atlas_width);
    const int corner = local_index % 8;
    const int coeff = local_index / 8;
    const int3 c3d = make_int3(c2d, coeff) * 2 + unwind3D(corner, 2);

    write_half4_to_surface(perBatchData.envmap.angular_features_surf, Half4(F), c3d);

}

__global__ void kernel_envmap_sh_update(){
    const int SH_Order = perBatchData.envmap.SH_Order;

    const int index = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int num_blocks = perBatchData.envmap.num_occupancy_tiles;
    const int block_id = index / (SH_Order*SH_Order*8);
    const int local_index = index % (SH_Order*SH_Order*8);

    if(block_id >= num_blocks){
        return;
    }

    const EnvmapBlock descriptor = perBatchData.envmap.occupancy_tiles[block_id];
    const int face = descriptor.face;
    if(descriptor.face == -1){
        return; // not allocated
    }

    const int3 local_block_pos = unwind3D(local_index % 8, 2);

    float4 F = ((Half4*)perBatchData.envmap.angular_features)[index].to_float4();
    float4 avgGrads = ((Half4*)perBatchData.envmap.angular_features_averaged_grads)[index].to_float4();

    const int x = descriptor.x;
    const int y = descriptor.y;
    const int z = descriptor.z;
    const int4 res = perBatchData.envmap.frustum_coarse_res[face];

    const bool x_boundary = (x==0 && local_block_pos.x==0) || (x==res.x-1 && local_block_pos.x==1);
    const bool y_boundary = (y==0 && local_block_pos.y==0) || (y == res.y-1 && local_block_pos.y==1);

    if(x_boundary || y_boundary) {
        float4 boundary_feature = make_float4(0.0f);
        float4 boundary_grad = make_float4(0.0f);
        int boundary_count = 0;
        const auto sample_boundary = [&boundary_feature, &boundary_grad, &boundary_count, &local_index, &SH_Order]
                (const int3 cell_coord_s4, const int other_face, const int corner){
            const int3 cell_coord_s6 = cell_coord_s4 >> 2;
            const int4 coarserRes = perBatchData.envmap.frustum_coarser_res[other_face];
            const uint idx_s6 = cell_coord_s6.x +
                                cell_coord_s6.y * coarserRes.x +
                                cell_coord_s6.z * coarserRes.x * coarserRes.y;
            const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
            const int idx_s4 = perBatchData.envmap.coarse_occupancy[other_face][idx_s6 << 6 | suffix_s4];
            if(idx_s4 >= 0) {
                const int neighbor_index = idx_s4 * (SH_Order*SH_Order*8) + (local_index & ~7) + corner;
                boundary_feature += ((Half4*)perBatchData.envmap.angular_features)[neighbor_index].to_float4();
                boundary_grad += ((Half4*)perBatchData.envmap.angular_features_averaged_grads)[neighbor_index].to_float4();
                boundary_count++;
            }
        };

        if(face == PX || face == NX){
            if(x_boundary){
                const int other_face = x == 0 ? NZ : PZ;
                const int4 other_res = perBatchData.envmap.frustum_coarse_res[other_face];
                sample_boundary(make_int3(face == PX ? other_res.x-1 : 0, y, z), other_face, corner_adjacency[2*face+0][local_index % 8]);
            }
            if(y_boundary){
                const int other_face = y == 0 ? NY : PY;
                const int4 other_res = perBatchData.envmap.frustum_coarse_res[other_face];
                sample_boundary(make_int3(x, face == PX ? other_res.y-1 : 0, z), other_face, corner_adjacency[2*face+1][local_index % 8]);
            }
        }else if(face == PY || face == NY){
            if(x_boundary){
                const int other_face = x == 0 ? NZ : PZ;
                const int4 other_res = perBatchData.envmap.frustum_coarse_res[other_face];
                sample_boundary(make_int3(y, face == PY ? other_res.y-1 : 0, z), other_face, corner_adjacency[2*face+0][local_index % 8]);
            }
            if(y_boundary){
                const int other_face = y == 0 ? NX : PX;
                const int4 other_res = perBatchData.envmap.frustum_coarse_res[other_face];
                sample_boundary(make_int3(x, face == PY ? other_res.y-1 : 0, z), other_face, corner_adjacency[2*face+1][local_index % 8]);
            }
        }else if(face == PZ || face == NZ){
            if(x_boundary){
                const int other_face = x == 0 ? NX : PX;
                const int4 other_res = perBatchData.envmap.frustum_coarse_res[other_face];
                sample_boundary(make_int3(face == PZ ? other_res.x-1 : 0, y, z), other_face, corner_adjacency[2*face+0][local_index % 8]);
            }
            if(y_boundary){
                const int other_face = y == 0 ? NY : PY;
                const int4 other_res = perBatchData.envmap.frustum_coarse_res[other_face];
                sample_boundary(make_int3(face == PZ ? other_res.x-1 : 0, x, z), other_face, corner_adjacency[2*face+1][local_index % 8]);
            }
        }

        if(boundary_count > 0){
            F = (boundary_feature + F) * (1.0f / (boundary_count+1));
            avgGrads = (boundary_grad + avgGrads) * (1.0f / (boundary_count+1));
        }
    }

    {
        float4 G1 = ((Half4*)perBatchData.envmap.angular_features_adam_g1)[index].to_float4();
        float4 G2 = ((Half4*)perBatchData.envmap.angular_features_adam_g2)[index].to_float4();

        update_coeff(F, avgGrads, G1, G2,
                     perBatchData.envmap.beta,
                     perBatchData.envmap.biasCorrections,
                     perBatchData.envmap.learningRate);

        const float max_val = 5.0f;
        F = clamp(F, -max_val, +max_val);

        ((Half4*)perBatchData.envmap.angular_features)[index] = Half4(F);
        ((Half4*)perBatchData.envmap.angular_features_adam_g1)[index] = Half4(G1);
        ((Half4*)perBatchData.envmap.angular_features_adam_g2)[index] = Half4(G2);

        const int atlas_width = perBatchData.envmap.packed_angular_features_half_dims;
        const int2 c2d = unwind2D(block_id, atlas_width);
        const int corner = local_index % 8;
        const int coeff = local_index / 8;
        const int3 c3d = make_int3(c2d, coeff) * 2 + unwind3D(corner, 2);

        write_half4_to_surface(perBatchData.envmap.angular_features_surf, Half4(F), c3d);
    }

}

__global__ void kernel_envmap_mlp_update(){
    const int index = int(threadIdx.x);
    {
        float F = ((float*)perBatchData.envmap.mlp.coeffs)[index];
        float G1 = ((float*)perBatchData.envmap.mlp.coeffs_adam_g1)[index];
        float G2 = ((float*)perBatchData.envmap.mlp.coeffs_adam_g2)[index];
        float g = ((float*)perBatchData.envmap.mlp.coeffs_grads)[index];

        update_coeff(F, g, G1, G2,
                     perBatchData.MLPbeta,
                     perBatchData.MLPBiasCorrections,
                     perBatchData.MLPLearningRate);

        const float max_val = 5.0f;
        F = clamp(F, -max_val, +max_val);

        ((float*)perBatchData.envmap.mlp.coeffs)[index] = F;
        ((__half*)perBatchData.envmap.mlp.coeffs_16f)[index] = F;
        ((float*)perBatchData.envmap.mlp.coeffs_adam_g1)[index] = G1;
        ((float*)perBatchData.envmap.mlp.coeffs_adam_g2)[index] = G2;
    }

}

const int ALLOC = 0;
const int DELETE = 1;
__global__ void kernel_envmap_test_allocate_or_delete(const bool alloc_or_delete){
    const int block_id = int(blockIdx.x);
    const EnvmapBlock descriptor = perBatchData.envmap.voxel_tiles[block_id];
    if(descriptor.face == -1){
        return; // not allocated
    }
    const int face = descriptor.face;
    const int3 local_coords = make_int3(threadIdx);
    const int local_idx = wind3D(local_coords, 4);


    __shared__ uint64_t masks[27];
    __shared__ int block_ids[27];
    __shared__ __half tsdfs[27][4*4*4];
    if(local_idx < 27){
        const int3 cell_coord_s2 = make_int3(descriptor.x, descriptor.y, descriptor.z) + unwind3D(local_idx, 3) - 1;
        query_grid_s0(cell_coord_s2 * 4, face, block_ids[local_idx], masks[local_idx], false);
    }
    __syncthreads();
    #pragma unroll
    for(int i=0; i<27; i++){
        if(block_ids[i] >= 0){
            tsdfs[i][local_idx] = ((__half*)perBatchData.envmap.convolved_tsdfs)[(block_ids[i] << 6) | local_idx];
        }
    }
    __syncthreads();

    const bool ok = checkMask(masks[13], local_idx);
    bool shouldChange = false;
    int4 changeCoords = make_int4(0);
    float newtsdf = 0.0f;

    if(ok){
        const float tsdf = tsdfs[13][local_idx];

        const float allocationThreshold = perBatchData.allocationThreshold;
        const float eps = 1.25f;

        if(alloc_or_delete==DELETE && abs(tsdf) > eps * allocationThreshold){
            // should delete
            const int3 c = make_int3(descriptor.x, descriptor.y, descriptor.z)*4 + local_coords;
            shouldChange = true;
            changeCoords = make_int4(c, face);
        }else if(alloc_or_delete==ALLOC && abs(tsdf) < allocationThreshold){
            // try to allocate neighbors
            const int3 offsets[6] = {
                    make_int3(+1, 0, 0),
                    make_int3(-1, 0, 0),
                    make_int3(0, +1, 0),
                    make_int3(0, -1, 0),
                    make_int3(0, 0, +1),
                    make_int3(0, 0, -1)
                };
            #pragma unroll
            for(int i=0; i<6; i++){
                const int3 c0 = local_coords + offsets[i];
                const int b = wind3D((c0 + 4) / 4, 3);
                const int n = wind3D((c0 + 4) & 3, 4);
                const bool allocated = checkMask(masks[b], n);
                const int3 c = make_int3(descriptor.x, descriptor.y, descriptor.z)*4 + c0;
                const int4 bounds = perBatchData.envmap.frustum_voxel_res[face];
                const bool withinBounds = c.x >= 0 && c.y >= 0 && c.z >= 0 && c.x < bounds.x && c.y < bounds.y && c.z < bounds.z;
                if(!allocated && withinBounds){
                    shouldChange = true;
                    changeCoords = make_int4(c, face);
                    newtsdf = tsdf * 1.1f + sign(tsdf) * 0.05f;
                    break;
                }
            }

        }
    }

    __syncwarp();
    const uint32_t m = __ballot_sync(0xFFFFFFFF,shouldChange);
    const int count = __popc(m);
    if(count > 0){
        // exclusive sum
        const int local_offset = (local_idx%32)==0 ? 0 : __popc(m << (32 - (local_idx % 32)));

        int global_offset = 0;
        if((local_idx % 32) == 0){
            global_offset = atomicAdd(perBatchData.envmap.allocate_or_delete_current_stack_size, count);
        }
        // broadcast
        global_offset = __shfl_sync(WARP_MASK, global_offset, 0);
        const int offset = global_offset + local_offset;

        if(ok && shouldChange && offset < perBatchData.envmap.allocate_or_delete_max_stack_size){
            perBatchData.envmap.allocate_or_delete_stack[offset] =
                    EnvmapAllocInfo{changeCoords.x, changeCoords.y, changeCoords.z, face, make_float3(0), newtsdf};
        }
    }


}

__global__ void kernel_envmap_delete_voxels(){

    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if(idx >= min(perBatchData.envmap.allocate_or_delete_max_stack_size,
                 *perBatchData.envmap.allocate_or_delete_current_stack_size)){
        return;
    }

    const auto& info = perBatchData.envmap.allocate_or_delete_stack[idx];

    const int face = info.face;
    const int3 cell_coord_s0 = make_int3(info.x, info.y, info.z);
    const int3 cell_coord_s2 = cell_coord_s0 >> 2u;
    const int3 cell_coord_s4 = cell_coord_s0 >> 4u;
    const int3 cell_coord_s6 = cell_coord_s0 >> 6u;

    const int4 res = perBatchData.envmap.frustum_voxel_res[face];

    if(!(cell_coord_s0.x >= 0 &&
        cell_coord_s0.y >= 0 &&
        cell_coord_s0.z >= 0 &&
        cell_coord_s0.x < res.x &&
        cell_coord_s0.y < res.y &&
        cell_coord_s0.z < res.z &&
        face >= 0 && face < 6))
    {
        printf("Error in kernel_envmap_delete_voxels, out of bounds voxel: %d | %d %d %d | %d %d %d \n",
               face,
               info.x, info.y, info.z,
               res.x, res.y, res.z);
        return;
    }

    const int4 coarserRes = perBatchData.envmap.frustum_coarser_res[face];
    const uint idx_s6 = cell_coord_s6.x +
                        cell_coord_s6.y * coarserRes.x +
                        cell_coord_s6.z * coarserRes.x * coarserRes.y;

    const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
    const uint64_t mask_s4 = perBatchData.envmap.coarse_occupancy_masks[face][idx_s6];
    if(!checkMask(mask_s4, suffix_s4)){
        printf("Error in kernel_envmap_delete_voxels, not in mask_s4.\n");
        return;
    }

    const int idx_s4 = perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4];
    const uint suffix_s2 =  wind3D(cell_coord_s2 & 3u, 4u);
    const uint64_t mask_s2 = perBatchData.envmap.fine_occupancy_masks[idx_s4];
    if(!checkMask(mask_s2, suffix_s2)){
        printf("Error in kernel_envmap_delete_voxels, not in mask_s2.\n");
        return;
    }

    const int idx_s2 = perBatchData.envmap.fine_occupancy[idx_s4 << 6 | suffix_s2];
    const uint64_t mask_s0 = perBatchData.envmap.voxel_masks[idx_s2];
    const uint suffix_s0 = wind3D(cell_coord_s0 & 3,4u);

    if(!checkMask(mask_s0, suffix_s0)){
        printf("Error in kernel_envmap_delete_voxels, not in mask_s0.\n");
        return;
    }

    // delete the voxel
    if(setMask(&perBatchData.envmap.voxel_masks[idx_s2], suffix_s0, false) == uint64_t(0)){
        // delete the voxel tile
        const int stack_size_y = atomicAdd(&perBatchData.envmap.free_tiles_count->y, +1);
        perBatchData.envmap.free_voxel_tiles[stack_size_y] = idx_s2;
        perBatchData.envmap.fine_occupancy[idx_s4 << 6 | suffix_s2] = -1;
        perBatchData.envmap.voxel_tiles[idx_s2] = EnvmapBlock{-1,-1,-1,-1};
        if(setMask(&perBatchData.envmap.fine_occupancy_masks[idx_s4], suffix_s2, false) == uint64_t(0)){
            // delete the coarse occupancy tile
            const int stack_size_x = atomicAdd(&perBatchData.envmap.free_tiles_count->x, +1);
            perBatchData.envmap.free_occupancy_tiles[stack_size_x] = idx_s4;
            perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4] = -1;
            perBatchData.envmap.occupancy_tiles[idx_s4] = EnvmapBlock{-1,-1,-1,-1};
            setMask(&perBatchData.envmap.coarse_occupancy_masks[face][idx_s6], suffix_s4, false);
        }
    }

}

const int alloc_stage_coarse=0;
const int alloc_stage_fine=1;
const int alloc_stage_voxel=2;

__global__ void kernel_envmap_alloc_voxels(const int alloc_stage){

    const int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if(idx >= min(perBatchData.envmap.allocate_or_delete_max_stack_size,
                  *perBatchData.envmap.allocate_or_delete_current_stack_size)){
        return;
    }

    const auto& info = perBatchData.envmap.allocate_or_delete_stack[idx];

    const int3 frustum_coords = make_int3(info.x, info.y, info.z);
    const int face = info.face;

    const int3 cell_coord_s0 = frustum_coords;
    const int3 cell_coord_s2 = cell_coord_s0 >> 2u;
    const int3 cell_coord_s4 = cell_coord_s0 >> 4u;
    const int3 cell_coord_s6 = cell_coord_s0 >> 6u;

    const int4 res = perBatchData.envmap.frustum_voxel_res[face];

    if(!(cell_coord_s0.x >= 0 &&
        cell_coord_s0.y >= 0 &&
        cell_coord_s0.z >= 0 &&
        cell_coord_s0.x < res.x &&
        cell_coord_s0.y < res.y &&
        cell_coord_s0.z < res.z &&
        face >= 0 && face < 6))
    {
        printf("Error in kernel_envmap_alloc_voxels, out of bounds voxel.\n");
        return;
    }

    const int4 coarserRes = perBatchData.envmap.frustum_coarser_res[face];
    const uint idx_s6 = cell_coord_s6.x +
                        cell_coord_s6.y * coarserRes.x +
                        cell_coord_s6.z * coarserRes.x * coarserRes.y;

    const uint suffix_s4 = wind3D(cell_coord_s4 & 3u, 4u);
    const uint suffix_s2 = wind3D(cell_coord_s2 & 3u, 4u);
    const uint suffix_s0 = wind3D(cell_coord_s0 & 3u, 4u);

    if(alloc_stage == alloc_stage_coarse){

        const uint64_t mask_s4 = perBatchData.envmap.coarse_occupancy_masks[face][idx_s6];
        if(!checkMask(mask_s4, suffix_s4)) {
            // try to allocate
            const int old = atomicCAS(&perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4],-1, -2);
            if(old == -1){
                // we have the lock, try to allocate
                const int stack_size_x = atomicAdd(&perBatchData.envmap.free_tiles_count->x, -1)-1;
                if(stack_size_x >= 0){
                    const int idx_s4 = perBatchData.envmap.free_occupancy_tiles[stack_size_x];
                    perBatchData.envmap.free_occupancy_tiles[stack_size_x] = -1;
                    atomicExch(&perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4], idx_s4);
                    setMask(&perBatchData.envmap.coarse_occupancy_masks[face][idx_s6], suffix_s4, true);
                    perBatchData.envmap.fine_occupancy_masks[idx_s4] = 0ULL;
                    perBatchData.envmap.occupancy_tiles[idx_s4] = EnvmapBlock{(int16_t)cell_coord_s4.x,
                                                                            (int16_t)cell_coord_s4.y,
                                                                            (int16_t)cell_coord_s4.z,
                                                                          (int16_t)info.face};
                }else{
                    // empty stack, give up
                    atomicAdd(&perBatchData.envmap.free_tiles_count->x, +1);
                    // don't unlock
                }
            }else{
                // someone else has the lock and will try to allocate the block instead
            }
        }

        return;
    } else if(alloc_stage == alloc_stage_fine){

        const int idx_s4 = perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4];

        if(idx_s4 == -1){
            // failed to allocate, already unlocked
            return;
        }else if(idx_s4 == -2){
            // failed to allocate, still locked, unlock
            atomicExch(&perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4], -1);
            return;
        }else if(idx_s4 < 0){
            printf("ERROR in kernel_envmap_alloc_voxels line %d \n", __LINE__);
            return;
        }

        const uint64_t mask_s2 = perBatchData.envmap.fine_occupancy_masks[idx_s4];
        if(!checkMask(mask_s2, suffix_s2)) {
            // try to allocate
            const int old = atomicCAS(&perBatchData.envmap.fine_occupancy[idx_s4 << 6 | suffix_s2],-1, -2);
            if(old == -1){
                // we have the lock, try to allocate
                const int stack_size_y = atomicAdd(&perBatchData.envmap.free_tiles_count->y, -1)-1;
                if(stack_size_y >= 0){
                    const int idx_s2 = perBatchData.envmap.free_voxel_tiles[stack_size_y];
                    perBatchData.envmap.free_voxel_tiles[stack_size_y] = -1;
                    atomicExch(&perBatchData.envmap.fine_occupancy[idx_s4 << 6 | suffix_s2], idx_s2);
                    setMask(&perBatchData.envmap.fine_occupancy_masks[idx_s4], suffix_s2, true);
                    perBatchData.envmap.voxel_masks[idx_s2] = 0ULL;
                    perBatchData.envmap.voxel_tiles[idx_s2] = EnvmapBlock{(int16_t)cell_coord_s2.x,
                                                                          (int16_t)cell_coord_s2.y,
                                                                          (int16_t)cell_coord_s2.z,
                                                                          (int16_t)info.face};
                }else{
                    // empty stack, give up
                    atomicAdd(&perBatchData.envmap.free_tiles_count->y, +1);
                    // don't unlock
                }
            }else{
                // someone else has the lock and will try to allocate the block instead
            }
        }
        return;
    }else if(alloc_stage == alloc_stage_voxel){

        const int idx_s4 = perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4];

        if(idx_s4 == -1){
            // failed to allocate, already unlocked
            return;
        }else if(idx_s4 < 0){
            printf("ERROR in kernel_envmap_alloc_voxels line %d \n", __LINE__);
            return;
        }

        const int idx_s2 = perBatchData.envmap.fine_occupancy[idx_s4 << 6 | suffix_s2];

        if(idx_s2 == -1){
            // failed to allocate, already unlocked
            return;
        }else if(idx_s2 == -2){
            // failed to allocate, still locked, unlock
            int old = atomicExch(&perBatchData.envmap.fine_occupancy[idx_s4 << 6 | suffix_s2], -1);
            if(old == -2){
                // check if the coarse block is empty
                const uint64_t mask_s2 = perBatchData.envmap.fine_occupancy_masks[idx_s4];
                if(mask_s2 == 0ULL){
                    // the coarse block is empty
                    old = atomicExch(&perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4], -1);
                    if(old == idx_s4){
                        // delete the coarse block
                        const int stack_size_x = atomicAdd(&perBatchData.envmap.free_tiles_count->x, +1);
                        perBatchData.envmap.free_occupancy_tiles[stack_size_x] = idx_s4;
                        perBatchData.envmap.occupancy_tiles[idx_s4] = EnvmapBlock{-1,-1,-1,-1};
                        setMask(perBatchData.envmap.coarse_occupancy_masks[face]+idx_s6, suffix_s4, false);
                    }
                }
            }
            return;
        }else if(idx_s2 < 0){
            printf("ERROR in kernel_envmap_alloc_voxels line %d \n", __LINE__);
            return;
        }

        const uint64_t mask_s0 = perBatchData.envmap.voxel_masks[idx_s2];

        if(checkMask(mask_s0, suffix_s0)){
            // not an error, can occur if the same voxel is registered to be allocated more than once
            //  printf("Error in kernel_envmap_alloc_voxels, voxel is already allocated.\n ");
            return;
        }

        setMask(&perBatchData.envmap.voxel_masks[idx_s2], suffix_s0, true);

        ((__half*)perBatchData.envmap.tsdfs)[idx_s2 << 6 | suffix_s0] = info.tsdf;
        ((__half*)perBatchData.envmap.tsdfs_adam_g1)[idx_s2 << 6 | suffix_s0] = 0.0f;
        ((__half*)perBatchData.envmap.tsdfs_adam_g2)[idx_s2 << 6 | suffix_s0] = 0.0f;
        ((__half*)perBatchData.envmap.tsdfs_grads)[idx_s2 << 6 | suffix_s0] = 0.0f;

        ((Half4*)perBatchData.envmap.features)[idx_s2 << 6 | suffix_s0] = Half4(0.0f);
        ((Half4*)perBatchData.envmap.features_adam_g1)[idx_s2 << 6 | suffix_s0] = Half4(0.0f);
        ((Half4*)perBatchData.envmap.features_adam_g2)[idx_s2 << 6 | suffix_s0] = Half4(0.0f);
        ((Half4*)perBatchData.envmap.features_grads)[idx_s2 << 6 | suffix_s0] = Half4(0.0f);

        return;
    }

}


__global__ void kernel_envmap_init_tsdf(){
    const int block_id = int(blockIdx.x);
    const EnvmapBlock descriptor = perBatchData.envmap.voxel_tiles[block_id];
    if(descriptor.face == -1){
        return; // not allocated
    }
    const int face = descriptor.face;
    const int3 local_coords = make_int3(threadIdx);
    const int local_idx = wind3D(local_coords, 4);

    const int3 frustum_coords = make_int3(descriptor.x, descriptor.y, descriptor.z) * 4 + make_int3(threadIdx);
    if(isWithinVolumeBounds(frustum_coords, make_int3(perBatchData.envmap.frustum_voxel_res[face]))){
        float3 ws = unproject2world(frustum_coords, face);
        ws = (fabs(ws - perBatchData.envmap.center) - perBatchData.envmap.near_planes)
             / (perBatchData.envmap.far_planes - perBatchData.envmap.near_planes); // [-1, +1]

        float tsdf = max(ws.x, max(ws.y, ws.z)) - 0.25f;
        tsdf = tsdf * perBatchData.envmap.frustum_voxel_res[face].z / perBatchData.TSDFInverseSlope / 4.0f;
        tsdf = tsdf * -1.0f;
        ((__half*)perBatchData.envmap.tsdfs)[block_id * 64 + local_idx] = tsdf;
        ((__half*)perBatchData.envmap.convolved_tsdfs)[block_id * 64 + local_idx] = tsdf;

    }
}

__global__ void kernel_envmap_compute_lerp_masks(){
    const int block_id = int(blockIdx.x);
    const EnvmapBlock descriptor = perBatchData.envmap.voxel_tiles[block_id];
    if(descriptor.face == -1){
        return; // not allocated
    }
    const int face = descriptor.face;
    const int3 local_coords = make_int3(threadIdx);
    const int local_idx = wind3D(local_coords, 4);

    __shared__ uint64_t masks[8];
    __shared__ int block_ids[8];
    if(local_idx < 8){
        const int3 cell_coord_s2 = make_int3(descriptor.x, descriptor.y, descriptor.z) + unwind3D(local_idx, 2);
        query_grid_s0(cell_coord_s2 * 4, face, block_ids[local_idx], masks[local_idx], false);
    }
    __syncthreads();

    bool ok = true;
    for(int k=0; k<2; k++){
        for(int j=0; j<2; j++){
            for(int i=0; i<2; i++){
                const int3 c = local_coords + make_int3(i, j, k);
                const int b = wind3D(c / 4, 2);
                const int n = wind3D(c & 3, 4);
                ok = ok && checkMask(masks[b], n);
            }
        }
    }

    const uint32_t m = __ballot_sync(0xFFFFFFFF,ok);
    if((local_idx % 32) == 0){
        ((uint32_t*)perBatchData.envmap.voxel_lerp_masks)[block_id * 2 + (local_idx/32)] = m;
    }

    if(local_idx < 8){
        const int3 cell_coord_s2 = make_int3(descriptor.x, descriptor.y, descriptor.z);
        const int3 cell_coord_s4 = cell_coord_s2 >> 2u;
        const int3 cell_coord_s6 = cell_coord_s2 >> 4u;
        const int4 coarserRes = perBatchData.envmap.frustum_coarser_res[face];
        const uint idx_s6 = cell_coord_s6.x +
                            cell_coord_s6.y * coarserRes.x +
                            cell_coord_s6.z * coarserRes.x * coarserRes.y;
        const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
        const int idx_s4 = perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4];
        const uint suffix_s2 =  wind3D(cell_coord_s2 & 3u, 4u);
        const int fineAtlasCoords = idx_s4 << 6 | suffix_s2;
        perBatchData.envmap.fine_occupancy_neighbors[fineAtlasCoords*8+local_idx] = block_ids[local_idx];
    }

}

__device__ bool inline boxTestCoarse(const float3 minCorner, const float3 maxCorner, const int face, const CudaEnvmapUpscaleData& data){
    const int4 N = data.frustum_coarse_res[face];
    const int3 imin = max(make_int3(floor(minCorner / 16)), make_int3(0));
    const int3 imax = min(make_int3(ceil(maxCorner / 16)), make_int3(N.x, N.y, N.z)-1);

    for(int k = imin.z; k <= imax.z; k++){
        for(int j = imin.y; j <= imax.y; j++){
            for(int i = imin.x; i <= imax.x; i++){
                const int3 cell_coord_s4 = make_int3(i, j, k);
                const int3 cell_coord_s6 = cell_coord_s4 >> 2;
                const int4 coarserRes = data.frustum_coarser_res[face];
                const uint idx_s6 = cell_coord_s6.x +
                                    cell_coord_s6.y * coarserRes.x +
                                    cell_coord_s6.z * coarserRes.x * coarserRes.y;
                const uint64_t mask_s4 = data.coarse_occupancy_masks[face][idx_s6];
                const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
                if(checkMask(mask_s4, suffix_s4)){
                    return true;
                }
            }
        }
    }
    return false;
};

__device__ bool inline boxTestFine(const float3 minCorner, const float3 maxCorner, const int face, const CudaEnvmapUpscaleData& data){
    const int4 N = data.frustum_fine_res[face];
    const int3 imin = max(make_int3(floor(minCorner / 4)), make_int3(0));
    const int3 imax = min(make_int3(ceil(maxCorner / 4)), make_int3(N.x, N.y, N.z)-1);

    for(int k = imin.z; k <= imax.z; k++){
        for(int j = imin.y; j <= imax.y; j++){
            for(int i = imin.x; i <= imax.x; i++){
                const int3 cell_coord_s2 = make_int3(i, j, k);
                const int3 cell_coord_s4 = cell_coord_s2 >> 2;
                const int3 cell_coord_s6 = cell_coord_s2 >> 4;
                const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
                const uint suffix_s2 =  wind3D(cell_coord_s2 & 3u, 4u);
                const int4 coarserRes = data.frustum_coarser_res[face];
                const uint idx_s6 = cell_coord_s6.x +
                                    cell_coord_s6.y * coarserRes.x +
                                    cell_coord_s6.z * coarserRes.x * coarserRes.y;
                const uint64_t mask_s4 = data.coarse_occupancy_masks[face][idx_s6];
                if(checkMask(mask_s4, suffix_s4)){
                    const int idx_s4 = data.coarse_occupancy[face][idx_s6 << 6 | suffix_s4];
                    const uint64_t mask_s2 = data.fine_occupancy_masks[idx_s4];
                    if(checkMask(mask_s2, suffix_s2)){
                        return true;
                    }
                }
            }
        }
    }
    return false;
};

__device__ bool inline boxTestVoxel(const float3 minCorner, const float3 maxCorner, const int face, const CudaEnvmapUpscaleData& data){
    const int4 N = data.frustum_voxel_res[face];
    const int3 imin = max(make_int3(floor(minCorner)), make_int3(0));
    const int3 imax = min(make_int3(ceil(maxCorner)), make_int3(N.x, N.y, N.z)-1);

    for(int k = imin.z; k <= imax.z; k++){
        for(int j = imin.y; j <= imax.y; j++){
            for(int i = imin.x; i <= imax.x; i++){
                const int3 cell_coord_s0 = make_int3(i, j, k);
                const int3 cell_coord_s2 = cell_coord_s0 >> 2;
                const int3 cell_coord_s4 = cell_coord_s0 >> 4;
                const int3 cell_coord_s6 = cell_coord_s0 >> 6;
                const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
                const uint suffix_s2 =  wind3D(cell_coord_s2 & 3u, 4u);
                const uint suffix_s0 =  wind3D(cell_coord_s0 & 3u, 4u);
                const int4 coarserRes = data.frustum_coarser_res[face];
                const uint idx_s6 = cell_coord_s6.x +
                                    cell_coord_s6.y * coarserRes.x +
                                    cell_coord_s6.z * coarserRes.x * coarserRes.y;
                const uint64_t mask_s4 = data.coarse_occupancy_masks[face][idx_s6];
                if(checkMask(mask_s4, suffix_s4)){
                    const int idx_s4 = data.coarse_occupancy[face][idx_s6 << 6 | suffix_s4];
                    const uint64_t mask_s2 = data.fine_occupancy_masks[idx_s4];
                    if(checkMask(mask_s2, suffix_s2)){
                        const int idx_s2 = data.fine_occupancy[idx_s4 << 6 | suffix_s2];
                        const uint64_t mask_s0 = data.voxel_masks[idx_s2];
                        if(checkMask(mask_s0, suffix_s0)){
                            return true;
                        }
                    }
                }
            }
        }
    }

    return false;
};

__global__ void kernel_envmap_upscale_count_tiles(
        const int face,
        int* const coarse_tiles_counter,
        int* const fine_tiles_counter,
        const CudaEnvmapUpscaleData upscaleData) {

    // old res
    const float3 N = make_float3(upscaleData.frustum_voxel_res[face].x,
                                 upscaleData.frustum_voxel_res[face].y,
                                 upscaleData.frustum_voxel_res[face].z);

    // new res
    const float3 M = 2*(N-1) + 1;

    const int3 coarse_coord = make_int3(blockIdx * 4 + threadIdx);
    const int local_idx = wind3D(threadIdx, 4);

    __shared__ bool valid_coarse_blocks[64];

    // min and max corner in [0, M], map to [.25, N-.25]
    const bool is_coarse_coord_valid = boxTestFine(
        make_float3((coarse_coord+0)*16) * (N - 0.5f) / M + 0.25f,
        make_float3((coarse_coord+1)*16) * (N - 0.5f) / M + 0.25f,
            face, upscaleData);

    valid_coarse_blocks[local_idx] = is_coarse_coord_valid;

    const int valid_coarse_tiles = __syncthreads_count(is_coarse_coord_valid);

    if(valid_coarse_tiles == 0){
        return;
    }

    if(local_idx == 0){
        atomicAdd(coarse_tiles_counter, valid_coarse_tiles);
    }

    int valid_fine_tiles = 0;
    for(int i=0; i<64; i++){
        if(!valid_coarse_blocks[i]){
            continue;
        }

        const int3 fine_coord = make_int3(blockIdx) * 16 + unwind3D(i, 4) * 4 + make_int3(threadIdx);
        const bool is_fine_coord_valid = boxTestVoxel(
                make_float3((fine_coord+0)*4) * (N - 0.5f) / M + 0.25f,
                make_float3((fine_coord+1)*4) * (N - 0.5f) / M + 0.25f,
                face, upscaleData);

        valid_fine_tiles += __syncthreads_count(is_fine_coord_valid);
    }

    if(local_idx == 0){
        atomicAdd(fine_tiles_counter, valid_fine_tiles);
    }

}

__global__ void kernel_envmap_upscale_alloc_coarse_tiles(
        const int face,
        const CudaEnvmapUpscaleData upscaleData) {

    // old res
    const float3 N = make_float3(upscaleData.frustum_voxel_res[face].x,
                                 upscaleData.frustum_voxel_res[face].y,
                                 upscaleData.frustum_voxel_res[face].z);

    // new res
    const float3 M = make_float3(perBatchData.envmap.frustum_voxel_res[face].x,
                                 perBatchData.envmap.frustum_voxel_res[face].y,
                                 perBatchData.envmap.frustum_voxel_res[face].z);

    const int3 cell_coord_s4 = make_int3(blockIdx * 4 + threadIdx);
    const int local_idx = wind3D(threadIdx, 4);
    const bool ok = isWithinVolumeBounds(cell_coord_s4, make_int3(perBatchData.envmap.frustum_coarse_res[face]));

    // min and max corner in [0, M], map to [.25, N-.25]
    const bool is_coarse_coord_valid = ok && boxTestFine(
            make_float3((cell_coord_s4+0)*16) * (N - 0.5f) / M + 0.25f,
            make_float3((cell_coord_s4+1)*16) * (N - 0.5f) / M + 0.25f,
            face, upscaleData);

    if(!is_coarse_coord_valid) return;

    const int stack_size_x = atomicAdd(&perBatchData.envmap.free_tiles_count->x, -1)-1;
    if(stack_size_x < 0){
        printf("ERROR line %d, coarse tile stack is too small. \n", __LINE__);
        return; // give up since this should not happen
    }


    const int3 cell_coord_s6 = cell_coord_s4 >> 2;
    const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
    const int4 coarserRes = perBatchData.envmap.frustum_coarser_res[face];
    const uint idx_s6 = cell_coord_s6.x +
                        cell_coord_s6.y * coarserRes.x +
                        cell_coord_s6.z * coarserRes.x * coarserRes.y;

    const int idx_s4 = perBatchData.envmap.free_occupancy_tiles[stack_size_x];
    perBatchData.envmap.free_occupancy_tiles[stack_size_x] = -1;
    atomicExch(&perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4], idx_s4);
    setMask(&perBatchData.envmap.coarse_occupancy_masks[face][idx_s6], suffix_s4, true);
    perBatchData.envmap.fine_occupancy_masks[idx_s4] = 0ULL;
    perBatchData.envmap.occupancy_tiles[idx_s4] = EnvmapBlock{(int16_t)cell_coord_s4.x,
                                                              (int16_t)cell_coord_s4.y,
                                                              (int16_t)cell_coord_s4.z,
                                                              (int16_t)face};

}


__global__ void kernel_envmap_upscale_alloc_fine_tiles(const CudaEnvmapUpscaleData upscaleData) {

    const int idx_s4 = int(blockIdx.x);
    const EnvmapBlock descriptor = perBatchData.envmap.occupancy_tiles[idx_s4];
    if(descriptor.face == -1){
        return; // not allocated
    }
    const int face = descriptor.face;
    const int local_idx = wind3D(threadIdx, 4);

    // old res
    const float3 N = make_float3(upscaleData.frustum_voxel_res[face].x,
                                 upscaleData.frustum_voxel_res[face].y,
                                 upscaleData.frustum_voxel_res[face].z);

    // new res
    const float3 M = make_float3(perBatchData.envmap.frustum_voxel_res[face].x,
                                 perBatchData.envmap.frustum_voxel_res[face].y,
                                 perBatchData.envmap.frustum_voxel_res[face].z);


    const int3 cell_coord_s4 = make_int3(descriptor.x, descriptor.y, descriptor.z);
    bool is_fine_coord_valid = false;
    {
        const int3 cell_coord_s2 = cell_coord_s4 * 4 + make_int3(threadIdx);
        const bool ok = isWithinVolumeBounds(cell_coord_s2, make_int3(perBatchData.envmap.frustum_fine_res[face]));

        // min and max corner in [0, M], map to [.25, N-.25]
        is_fine_coord_valid = ok && boxTestVoxel(
                make_float3((cell_coord_s2+0)*4) * (N - 0.5f) / M + 0.25f,
                make_float3((cell_coord_s2+1)*4) * (N - 0.5f) / M + 0.25f,
                face, upscaleData);
    }

    __shared__ int valid_fine_coords[64];
    valid_fine_coords[local_idx] = is_fine_coord_valid;

    if(__syncthreads_count(valid_fine_coords[local_idx]) > 0){
        for(int i=0; i<64; i++){
            if(!valid_fine_coords[i])continue;

            const int3 cell_coord_s2 = cell_coord_s4 * 4 + unwind3D(i, 4);
            const int3 cell_coord_s0 = cell_coord_s2 * 4 + make_int3(threadIdx);

            float tsdf = 0.0f;
            Half4 f = Half4(0.0f);

            bool isVoxelValid = isWithinVolumeBounds(cell_coord_s0, make_int3(perBatchData.envmap.frustum_voxel_res[face]));
            if(isVoxelValid){

                const float3 prevCoord = make_float3(cell_coord_s0) * (N-1.01f) / (M-1);
                const int3 c = make_int3(floor(prevCoord));
                const float3 fract = prevCoord - make_float3(c);

                const float lerpWeights[8] = {
                        lerp3D(fract, 0),
                        lerp3D(fract, 1),
                        lerp3D(fract, 2),
                        lerp3D(fract, 3),
                        lerp3D(fract, 4),
                        lerp3D(fract, 5),
                        lerp3D(fract, 6),
                        lerp3D(fract, 7)
                };

                int valid_voxels = 0;
                for(int k=0; k < 8; k++){
                    const int3 c0 = c + unwind3D(k, 2);
                    const int3 c2 = c0 >> 2;
                    const int3 c4 = c0 >> 4;
                    const int3 c6 = c0 >> 6;

                    const uint s0 =  wind3D(c0 & 3u, 4u);
                    const uint s2 =  wind3D(c2 & 3u, 4u);
                    const uint s4 =  wind3D(c4 & 3u, 4u);

                    if(isWithinVolumeBounds(c0, make_int3(upscaleData.frustum_voxel_res[face]))){
                        const int4 coarserRes = upscaleData.frustum_coarser_res[face];
                        const int idx_s6 = c6.x +
                                           c6.y * coarserRes.x +
                                           c6.z * coarserRes.x * coarserRes.y;
                        const int idx_s4 = upscaleData.coarse_occupancy[face][idx_s6 << 6 | s4];
                        if(idx_s4 >= 0){
                            const int idx_s2 = upscaleData.fine_occupancy[idx_s4 << 6 | s2];
                            if(idx_s2 >= 0){
                                if(checkMask(upscaleData.voxel_masks[idx_s2], s0)){
                                    tsdf += float(((__half*)upscaleData.convolved_tsdfs)[idx_s2 << 6 | s0]) * lerpWeights[k];
                                    f += ((Half4*)upscaleData.convolved_features)[idx_s2 << 6 | s0] * lerpWeights[k];
                                    valid_voxels++;
                                }
                            }
                        }
                    }
                }

                isVoxelValid = valid_voxels == 8;
            }

            __shared__ uint32_t mask[2];
            __shared__ int idx_s2;

            const uint m = __reduce_xor_sync(0xFFFFFFFF, int(isVoxelValid) << (local_idx % 32));
            if(local_idx % 32 == 0) mask[local_idx / 32] = m;

            if(__syncthreads_count(isVoxelValid) == 0){
                if(local_idx == 0) valid_fine_coords[i] = false; // it was a false positive, the tile is empty
                continue;
            }

            if(local_idx == 0){
                idx_s2 = -1;
                const int stack_size_y = atomicAdd(&perBatchData.envmap.free_tiles_count->y, -1)-1;
                if(stack_size_y >= 0){
                    const uint suffix_s2 =  wind3D(cell_coord_s2 & 3u, 4u);
                    idx_s2 = perBatchData.envmap.free_voxel_tiles[stack_size_y];
                    perBatchData.envmap.free_voxel_tiles[stack_size_y] = -1;
                    atomicExch(&perBatchData.envmap.fine_occupancy[idx_s4 << 6 | suffix_s2], idx_s2);
                    setMask(&perBatchData.envmap.fine_occupancy_masks[idx_s4], suffix_s2, true);
                    ((uint32_t*)perBatchData.envmap.voxel_masks)[2*idx_s2+0] = mask[0];
                    ((uint32_t*)perBatchData.envmap.voxel_masks)[2*idx_s2+1] = mask[1];
                    perBatchData.envmap.voxel_tiles[idx_s2] = EnvmapBlock{(int16_t)cell_coord_s2.x,
                                                                          (int16_t)cell_coord_s2.y,
                                                                          (int16_t)cell_coord_s2.z,
                                                                          (int16_t)face};
                }else{
                    atomicAdd(&perBatchData.envmap.free_tiles_count->y, +1);
                }
            }
            __syncthreads();

            if(idx_s2 == -1){
                if(local_idx == 0){
                    printf("ERROR line %d, fine tile stack is too small. \n", __LINE__);
                }
                return; // give up since this should not happen
            }

            ((__half*)perBatchData.envmap.tsdfs)[idx_s2 << 6 | local_idx] = tsdf * 2.0f;
            ((__half*)perBatchData.envmap.convolved_tsdfs)[idx_s2 << 6 | local_idx] = tsdf * 2.0f;
            ((Half4*)perBatchData.envmap.features)[idx_s2 << 6 | local_idx] = f;
            ((Half4*)perBatchData.envmap.convolved_features)[idx_s2 << 6 | local_idx] = f;

        }
    }

    if(__syncthreads_count(valid_fine_coords[local_idx]) == 0){
        if(local_idx == 0){
            // turns out the coarse tile is actually empty, we must delete it
            const int4 coarserRes = perBatchData.envmap.frustum_coarser_res[face];
            const int3 cell_coord_s6 = cell_coord_s4 >> 2;
            const uint suffix_s4 =  wind3D(cell_coord_s4 & 3u, 4u);
            const uint idx_s6 = cell_coord_s6.x +
                                cell_coord_s6.y * coarserRes.x +
                                cell_coord_s6.z * coarserRes.x * coarserRes.y;
            const int stack_size_x = atomicAdd(&perBatchData.envmap.free_tiles_count->x, +1);
            perBatchData.envmap.free_occupancy_tiles[stack_size_x] = idx_s4;
            perBatchData.envmap.coarse_occupancy[face][idx_s6 << 6 | suffix_s4] = -1;
            perBatchData.envmap.occupancy_tiles[idx_s4] = EnvmapBlock{-1,-1,-1,-1};
            setMask(&perBatchData.envmap.coarse_occupancy_masks[face][idx_s6], suffix_s4, false);
        }
    }else{

        // transfer the angular features
        const int corner = local_idx % 8;
        float3 prevCoord = make_float3((cell_coord_s4 + unwind3D(corner, 2)) * 16) * (N-1.01f) / (M-1) + 0.25f;
        prevCoord = fminf(prevCoord, N - 1.0f);
        const int3 c4 = make_int3(floor(prevCoord / 16.0f));
        const float3 fract = prevCoord / 16.0f - make_float3(c4);
        const int3 c6 = c4 >> 2;

        const int sh_order = perBatchData.envmap.SH_Order;
        const int4 coarserRes = upscaleData.frustum_coarser_res[face];
        const int idx_s6 = c6.x +
                           c6.y * coarserRes.x +
                           c6.z * coarserRes.x * coarserRes.y;
        const uint s4 =  wind3D(c4 & 3u, 4u);
        const int old_id = upscaleData.coarse_occupancy[face][idx_s6 << 6 | s4];
        if(old_id >= 0){

            const auto lerp_beta_j = [&](const int j){
                const float2 c2d = make_float2(unwind2D(old_id, upscaleData.packed_angular_features_half_dims));
                const float3 fetchCoords = make_float3(c2d * 2.0f, 0) + 0.5f + fract;
                return Half4(tex3D<float4>(upscaleData.angular_features_lerp, fetchCoords.x, fetchCoords.y, fetchCoords.z + float(j*2)));
            };

            for(int sh_coeff = (local_idx / 8); sh_coeff < sh_order*sh_order; sh_coeff += 8){
                const Half4 f = Half4(lerp_beta_j(sh_coeff));
                ((Half4*)perBatchData.envmap.angular_features)[idx_s4*sh_order*sh_order*8 + sh_coeff * 8 + corner] = f;

                const int atlas_width = perBatchData.envmap.packed_angular_features_half_dims;
                const int2 c2d = unwind2D(idx_s4, atlas_width);
                const int3 c3d = make_int3(c2d, sh_coeff) * 2 + unwind3D(corner, 2);
                write_half4_to_surface(perBatchData.envmap.angular_features_surf, f, c3d);
            }
        }

    }

}


void EnvmapCuda::clearGrads(){
    checkCudaErrors(cudaMemcpyToSymbolAsync(perBatchData, &cudaUniforms.perBatchData, sizeof(Cuda_PerBatchInputData)));
    checkCudaErrors(cudaMemcpyToSymbolAsync(perCamData, &cudaUniforms.perCamData, sizeof(Cuda_PerCamInputData)));
    const int num_blocks = cudaUniforms.perBatchData.envmap.num_voxel_tiles;
    const int num_coarse_blocks = cudaUniforms.perBatchData.envmap.num_occupancy_tiles;
    const int SH_Order = cudaUniforms.perBatchData.envmap.SH_Order;
    const int sh_coeffs = SH_Order * SH_Order * 8;
    kernel_envmap_clear_voxel_grads<<<dim3(num_blocks), dim3(64)>>>();
    kernel_envmap_clear_sh_grads<<<dim3(num_coarse_blocks), dim3(sh_coeffs)>>>();
    kernel_envmap_clear_mlp_grads<<<dim3(1), dim3(16*16+16*16+3*16)>>>();
    kernel_envmap_convolve<<<dim3(num_blocks), dim3(4,4,4)>>>(true);
}

void EnvmapCuda::forward(const int tiles_x, const int tiles_y){
    checkCudaErrors(cudaMemcpyToSymbolAsync(perBatchData, &cudaUniforms.perBatchData, sizeof(Cuda_PerBatchInputData)));
    checkCudaErrors(cudaMemcpyToSymbolAsync(perCamData, &cudaUniforms.perCamData, sizeof(Cuda_PerCamInputData)));
    const int num_blocks = cudaUniforms.perBatchData.envmap.num_voxel_tiles;
    kernel_envmap_frustum_culling<<<dim3((num_blocks+255)/256), dim3(256)>>>();
    kernel_envmap_predict_forward<<<SMs, kernel_launch_params_forward.x, kernel_launch_params_forward.y>>>();
    kernel_envmap_render_forward_backward<true><<<dim3(tiles_x, tiles_y), dim3(8,8)>>>();
}

void EnvmapCuda::backward(const int tiles_x, const int tiles_y){
    const int num_blocks = cudaUniforms.perBatchData.envmap.num_voxel_tiles;
    kernel_envmap_clear_prediction_grads<<<dim3(num_blocks), dim3(64)>>>();
    kernel_envmap_render_forward_backward<false><<<dim3(tiles_x, tiles_y), dim3(8,8)>>>();
    kernel_envmap_predict_backward<<<SMs, kernel_launch_params_backward.x, kernel_launch_params_backward.y>>>(true, false, false, false);
}

void EnvmapCuda::update(){
    const int num_blocks = cudaUniforms.perBatchData.envmap.num_voxel_tiles;
    const int num_coarse_blocks = cudaUniforms.perBatchData.envmap.num_occupancy_tiles;
    const int SH_Order = cudaUniforms.perBatchData.envmap.SH_Order;
    const int sh_coeffs = SH_Order * SH_Order * 8;

    kernel_envmap_eikonal<<<dim3(num_blocks), dim3(4,4,4)>>>();
    kernel_envmap_convolve<<<dim3(num_blocks), dim3(4,4,4)>>>(false);
    kernel_envmap_smooth_reg<<<dim3(num_blocks), dim3(4,4,4)>>>();
    kernel_envmap_smooth_sh_reg<<<(num_coarse_blocks * sh_coeffs + 255) / 256, 256>>>();
    kernel_envmap_voxels_update<<<dim3(num_blocks), dim3(64)>>>();
    kernel_envmap_average_sh_grads<<<(num_coarse_blocks * sh_coeffs + 255) / 256, 256>>>();
    kernel_envmap_sh_update<<<(num_coarse_blocks * sh_coeffs + 255) / 256, 256>>>();
    kernel_envmap_mlp_update<<<dim3(1), dim3(16*16+16*16+3*16)>>>();

}

void EnvmapCuda::trim(const bool alloc_or_delete) {
    const int num_blocks = cudaUniforms.perBatchData.envmap.num_voxel_tiles;
    const int max_alloc_voxels = cudaUniforms.perBatchData.envmap.allocate_or_delete_max_stack_size;
    checkCudaErrors(cudaMemcpyToSymbolAsync(perBatchData, &cudaUniforms.perBatchData, sizeof(Cuda_PerBatchInputData)));

    int zero = 0;
    // reset the counter
    checkCudaErrors(cudaMemcpyAsync(cudaUniforms.perBatchData.envmap.allocate_or_delete_current_stack_size, &zero, sizeof(int), cudaMemcpyHostToDevice));
    kernel_envmap_test_allocate_or_delete<<<dim3(num_blocks), dim3(4,4,4)>>>(alloc_or_delete);
    checkCudaErrors(cudaDeviceSynchronize());

//    int count = 0;
//    checkCudaErrors(cudaMemcpy(&count, cudaUniforms.perBatchData.envmap.allocate_or_delete_current_stack_size, sizeof(int), cudaMemcpyDeviceToHost));

    if(alloc_or_delete == ALLOC){
        kernel_envmap_alloc_voxels<<<dim3((max_alloc_voxels+255)/256), dim3(256)>>>(alloc_stage_coarse);
        kernel_envmap_alloc_voxels<<<dim3((max_alloc_voxels+255)/256), dim3(256)>>>(alloc_stage_fine);
        kernel_envmap_alloc_voxels<<<dim3((max_alloc_voxels+255)/256), dim3(256)>>>(alloc_stage_voxel);
    }else{
        kernel_envmap_delete_voxels<<<dim3((max_alloc_voxels+255)/256), dim3(256)>>>();
    }

    kernel_envmap_compute_lerp_masks<<<dim3(num_blocks), dim3(4,4,4)>>>();
}

void EnvmapCuda::initLerpMasks(){
    const int num_blocks = cudaUniforms.perBatchData.envmap.num_voxel_tiles;
    const int num_coarse_blocks = cudaUniforms.perBatchData.envmap.num_occupancy_tiles;
    const int SH_Order = cudaUniforms.perBatchData.envmap.SH_Order;
    const int sh_coeffs = SH_Order * SH_Order * 8;

    checkCudaErrors(cudaMemcpyToSymbolAsync(perBatchData, &cudaUniforms.perBatchData, sizeof(Cuda_PerBatchInputData)));
    kernel_envmap_compute_lerp_masks<<<dim3(num_blocks), dim3(4,4,4)>>>();
    kernel_envmap_sh_init_tex<<<(num_coarse_blocks * sh_coeffs + 255) / 256, 256>>>();
    kernel_envmap_init_tsdf<<<dim3(num_blocks), dim3(4,4,4)>>>();

}

void EnvmapCuda::countNextLevelOfDetailTiles(int& coarseTiles, int& fineTiles, const CudaEnvmapUpscaleData& upscaleData){

    int* counters_ptr;
    checkCudaErrors(cudaMalloc(&counters_ptr, sizeof(int2)));
    checkCudaErrors(cudaMemset(counters_ptr, 0, sizeof(int2)));

    for(int face = 0; face < 6; face++){
        int3 current_res = make_int3(upscaleData.frustum_voxel_res[face].x,
                                 upscaleData.frustum_voxel_res[face].y,
                                 upscaleData.frustum_voxel_res[face].z);

        int3 next_coarse_res = ((2*(current_res-1) + 1) + 15) / 16;
        int3 groups = (next_coarse_res + 3) / 4;
        kernel_envmap_upscale_count_tiles<<<dim3(groups.x, groups.y, groups.z),
        dim3(4,4,4)>>>(face, counters_ptr, counters_ptr+1, upscaleData);
    }
    int2 counters;
    checkCudaErrors(cudaDeviceSynchronize());
    checkCudaErrors(cudaMemcpy(&counters, counters_ptr, sizeof(int2), cudaMemcpyDeviceToHost));

    std::cout <<"Envmap Coarse tiles: " <<counters.x <<" Envmap Fine tiles: " <<counters.y <<std::endl;

    coarseTiles = counters.x;
    fineTiles = counters.y;

}

void EnvmapCuda::initFromPreviousLevel(const CudaEnvmapUpscaleData& upscaleData) {

    checkCudaErrors(cudaMemcpyToSymbolAsync(perBatchData, &cudaUniforms.perBatchData, sizeof(Cuda_PerBatchInputData)));

    for(int face=0; face<6; face++){
        int3 coarse_res = make_int3(cudaUniforms.perBatchData.envmap.frustum_coarse_res[face].x,
                                 cudaUniforms.perBatchData.envmap.frustum_coarse_res[face].y,
                                 cudaUniforms.perBatchData.envmap.frustum_coarse_res[face].z);

        int3 groups = (coarse_res + 3) / 4;
        kernel_envmap_upscale_alloc_coarse_tiles<<<dim3(groups.x, groups.y, groups.z), dim3(4,4,4)>>>(face, upscaleData);
    }

    const int num_blocks = cudaUniforms.perBatchData.envmap.num_voxel_tiles;
    const int num_coarse_blocks = cudaUniforms.perBatchData.envmap.num_occupancy_tiles;
    kernel_envmap_upscale_alloc_fine_tiles<<<num_coarse_blocks, dim3(4,4,4)>>>(upscaleData);
    kernel_envmap_compute_lerp_masks<<<dim3(num_blocks), dim3(4,4,4)>>>();

}


EnvmapCuda::EnvmapCuda(CudaUniforms& cudaUniforms) : cudaUniforms(cudaUniforms){

    int device;
    checkCudaErrors(cudaGetDevice(&device));
    cudaDeviceProp properties;
    checkCudaErrors(cudaGetDeviceProperties(&properties, device));
    SMs = properties.multiProcessorCount;
    const uint max_smem = uint(properties.sharedMemPerBlockOptin);

    const auto setAttributes
        = [&](auto kernel, const uint smem_base_alloc, const uint smem_per_thread){
            cudaFuncAttributes attr;
            cudaFuncGetAttributes(&attr, kernel);
            int static_smem = int(attr.sharedSizeBytes);
            const uint available_smem = max_smem - (static_smem + smem_base_alloc);
            const uint max_threads = std::min((available_smem / smem_per_thread)/32*32, (uint)attr.maxThreadsPerBlock);
            const uint dynamic_smem_alloc = smem_base_alloc + max_threads * smem_per_thread;
            checkCudaErrors(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dynamic_smem_alloc));
            return make_uint2(max_threads, dynamic_smem_alloc);
        };

    // 16 * (BATCH_SIZE+PADDING)
    kernel_launch_params_forward = setAttributes(kernel_envmap_predict_forward, 16*8*sizeof(__half), 16*sizeof(__half));

    // 16 * (A+B+X+Y+Z+PADDING)
    kernel_launch_params_backward = setAttributes(kernel_envmap_predict_backward, 16*(16+16+8)*sizeof(__half), 3*16*sizeof(__half));

    std::cout <<"kernel_envmap_predict_forward  | threads: " <<kernel_launch_params_forward.x <<" smem: " <<kernel_launch_params_forward.y <<std::endl;
    std::cout <<"kernel_envmap_predict_backward | threads: " <<kernel_launch_params_backward.x <<" smem: " <<kernel_launch_params_backward.y <<std::endl;
}

EnvmapCuda::~EnvmapCuda()= default;