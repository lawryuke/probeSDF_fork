#
# Copyright (C) 2024, Inria
# MORPHEO research group, https://team.inria.fr/morpheo
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact briac.toussaint@inria.fr, jean-sebastien.franco@inria.fr
#

from VolumeDataOps import *

@wp.func
def coil2D(c0: wp.vec2i, c1: wp.vec2i):
    return c0.y * 64 + c0.x * 16 + c1.y * 4 + c1.x

@wp.kernel
def interpolateProbes_kernel(
    sh_coeffs: wp.int32,
    voxels_per_side: wp.vec3i,
    block_descriptors_lvl2: wp.array1d(dtype=wp.vec4i),
    packed_angular_features: wp.array3d(dtype=wp.vec4h),
    interpolated_sh_coeffs: wp.array4d(dtype=wp.vec4h),
    occupancy_lvl0 : wp.array3d(dtype=wp.int32),
    occupancy_lvl1 : wp.array3d(dtype=wp.int32),
    compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64)):

    tid = wp.tid()

    block_index = tid / 64
    u, v, w = tid % 4, (tid / 4) % 4, (tid / 16) % 4

    desc = block_descriptors_lvl2[block_index]
    if desc.w != 1:
        return
    
    voxel_coords = wp.vec3i(desc.x, desc.y, desc.z) * 4 + wp.vec3i(u, v, w)

    lookup_coord, coarseBlockID, ok = lookupCoarseBlockID(voxel_coords,  voxels_per_side, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)

    packed_angular_features_half_dims = packed_angular_features.shape[1] // 2
    X = coarseBlockID % packed_angular_features_half_dims
    Y = coarseBlockID / packed_angular_features_half_dims
    frac = (wp.vec3(mod16(voxel_coords)) + wp.vec3(0.5)) * (1.0 / 16.0)

    if ok:
        for Z in range(sh_coeffs):
            v000 = wp.vec4(packed_angular_features[2*Z+0][2*Y+0][2*X+0])
            v001 = wp.vec4(packed_angular_features[2*Z+0][2*Y+0][2*X+1])
            v010 = wp.vec4(packed_angular_features[2*Z+0][2*Y+1][2*X+0])
            v011 = wp.vec4(packed_angular_features[2*Z+0][2*Y+1][2*X+1])
            v100 = wp.vec4(packed_angular_features[2*Z+1][2*Y+0][2*X+0])
            v101 = wp.vec4(packed_angular_features[2*Z+1][2*Y+0][2*X+1])
            v110 = wp.vec4(packed_angular_features[2*Z+1][2*Y+1][2*X+0])
            v111 = wp.vec4(packed_angular_features[2*Z+1][2*Y+1][2*X+1])

            v00 = wp.lerp(v000, v001, frac.x)
            v01 = wp.lerp(v010, v011, frac.x)

            v10 = wp.lerp(v100, v101, frac.x)
            v11 = wp.lerp(v110, v111, frac.x)

            v0 = wp.lerp(v00, v01, frac.y)
            v1 = wp.lerp(v10, v11, frac.y)

            val = wp.lerp(v0, v1, frac.z)

            interpolated_sh_coeffs[Z][lookup_coord.z][lookup_coord.y][lookup_coord.x] = wp.vec4h(val)


@wp.func
def fetchSHCoeff(interpolated_sh_coeffs: wp.array4d(dtype=wp.vec4h), c: wp.vec3i, j: wp.int32):
    return wp.vec4(interpolated_sh_coeffs[j][c.z][c.y][c.x])

@wp.kernel
def evalSHBasis_kernel(
    sh_coeffs: wp.int32,
    cameraPos: wp.vec3, 
    useNormalVec: wp.bool,
    voxelSize: wp.float32,
    minCorner: wp.vec3,
    voxels_per_side: wp.vec3i,
    block_descriptors_lvl2: wp.array1d(dtype=wp.vec4i),
    interpolated_sh_coeffs: wp.array4d(dtype=wp.vec4h),
    normals: wp.array3d(dtype=wp.vec4h),
    angular_features: wp.array3d(dtype=wp.vec4h),
    occupancy_lvl0 : wp.array3d(dtype=wp.int32),
    occupancy_lvl1 : wp.array3d(dtype=wp.int32),
    compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64)):

    tid = wp.tid()

    block_index = tid / 64
    u, v, w = tid % 4, (tid / 4) % 4, (tid / 16) % 4

    desc = block_descriptors_lvl2[block_index]
    if desc.w != 1:
        return
    
    voxel_coords = wp.vec3i(desc.x, desc.y, desc.z) * 4 + wp.vec3i(u, v, w)

    voxelCenter = (wp.vec3(voxel_coords) + wp.vec3(0.5)) * voxelSize + minCorner
    
    lookup_coord, ok = lookupCheck(voxel_coords,  voxels_per_side, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)

    if ok:
        N = wp.vec4(normals[lookup_coord.z][lookup_coord.y][lookup_coord.x])
        n = wp.vec3(N.x, N.y, N.z)

        x, y, z = n.x, n.y, n.z

        if not useNormalVec:
            V = wp.normalize(voxelCenter - cameraPos) # unit vector from camera to voxel center
            W = V - n * (wp.dot(n, V) * 2.0) # Reflected vector
            x, y, z = W.x, W.y, W.z

        F = fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 0)

        if sh_coeffs >= 4:
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 1) * x
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 2) * y
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 3) * z

        if sh_coeffs >= 9:
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 4) * (x*y)
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 5) * (y*z)
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 6) * (3.0*z*z - 1.0)
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 7) * (x*z)
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 8) * (x*x-y*y)

        if sh_coeffs == 16:
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord,  9) * y * (3.0 * x*x - y*y)
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 10) * (x*y*z)
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 11) * y * (5.0*z*z - 1.0)
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 12) * z * (5.0*z*z - 3.0)
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 13) * x * (5.0*z*z - 1.0)
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 14) * z * (x*x - y*y)
            F += fetchSHCoeff(interpolated_sh_coeffs, lookup_coord, 15) * x * (x*x - 3.0*y*y)

        angular_features[lookup_coord.z][lookup_coord.y][lookup_coord.x] = wp.vec4h(F)


@wp.kernel
def incidenceAngleEmbedding_kernel(
    cameraPos: wp.vec3, 
    useNormalVec: wp.bool,
    voxelSize: wp.float32,
    minCorner: wp.vec3,
    voxels_per_side: wp.vec3i,
    block_descriptors_lvl2: wp.array1d(dtype=wp.vec4i),
    normals: wp.array3d(dtype=wp.vec4h),
    embedding_0: wp.array3d(dtype=wp.vec4h),
    embedding_1: wp.array3d(dtype=wp.vec4h),
    occupancy_lvl0 : wp.array3d(dtype=wp.int32),
    occupancy_lvl1 : wp.array3d(dtype=wp.int32),
    compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64)):

    tid = wp.tid()

    block_index = tid / 64
    u, v, w = tid % 4, (tid / 4) % 4, (tid / 16) % 4

    desc = block_descriptors_lvl2[block_index]
    if desc.w != 1:
        return
    
    voxel_coords = wp.vec3i(desc.x, desc.y, desc.z) * 4 + wp.vec3i(u, v, w)
    voxelCenter = (wp.vec3(voxel_coords) + wp.vec3(0.5)) * voxelSize + minCorner
    
    lookup_coord, ok = lookupCheck(voxel_coords,  voxels_per_side, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)

    if ok:
        N = wp.vec4(normals[lookup_coord.z][lookup_coord.y][lookup_coord.x])
        n = wp.vec3(N.x, N.y, N.z)

        NdotV = -1.0
        if not useNormalVec:
            V = wp.normalize(voxelCenter - cameraPos) # unit vector from camera to voxel center
            NdotV = wp.dot(n, V)

        r1 = 1.0 + NdotV
        r2 = r1*r1
        r3 = r2*r1
        r4 = r2*r2
        r5 = r4*r1

        embedding_0[lookup_coord.z][lookup_coord.y][lookup_coord.x] = wp.vec4h(wp.vec4(0.0, 0.0, r5, r4))
        embedding_1[lookup_coord.z][lookup_coord.y][lookup_coord.x] = wp.vec4h(wp.vec4(r3, r2, r1, 1.0))