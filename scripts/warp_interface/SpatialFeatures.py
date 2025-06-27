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
def computeSpatialFeatures_kernel(
    voxels_per_side: wp.vec3i,
    block_descriptors_lvl2: wp.array1d(dtype=wp.vec4i),
    features: wp.array1d(dtype=wp.vec4h),
    spatial_features: wp.array3d(dtype=wp.vec4h),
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
    localCoords = wp.vec3i(u, v, w)

    lookup_coord, coarseBlockID, ok = lookupCoarseBlockID(voxel_coords,  voxels_per_side, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)

    if ok:
        # Planes: x (y, z) | y (z, x) | z (x,y)

        local_indices = wp.vec3i(0)
        local_indices.x = coil2D(wp.vec2i(desc.y % 4, desc.z % 4), wp.vec2i(localCoords.y, localCoords.z))
        local_indices.y = coil2D(wp.vec2i(desc.z % 4, desc.x % 4), wp.vec2i(localCoords.z, localCoords.x))
        local_indices.z = coil2D(wp.vec2i(desc.x % 4, desc.y % 4), wp.vec2i(localCoords.x, localCoords.y))

        global_indices = wp.vec3i(0)
        numCoarseBlockDescriptors = (occupancy_lvl1.shape[0] * occupancy_lvl1.shape[1] * occupancy_lvl1.shape[2]) / 64
        global_indices.x = (numCoarseBlockDescriptors * 0 + coarseBlockID) * 256 + local_indices.x
        global_indices.y = (numCoarseBlockDescriptors * 1 + coarseBlockID) * 256 + local_indices.y
        global_indices.z = (numCoarseBlockDescriptors * 2 + coarseBlockID) * 256 + local_indices.z

        f0 = wp.vec4(features[global_indices.x])
        f1 = wp.vec4(features[global_indices.y])
        f2 = wp.vec4(features[global_indices.z])

        f = wp.vec4(
                f0.x * f1.x * f2.x,
                f0.y * f1.y * f2.y,
                f0.z * f1.z * f2.z,
                f0.w * f1.w * f2.w
            )

        spatial_features[lookup_coord.z][lookup_coord.y][lookup_coord.x] = wp.vec4h(f)
    