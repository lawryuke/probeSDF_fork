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

@wp.kernel
def convolveTSDF_kernel(
    voxels_per_side: wp.vec3i,
    gaussian_weights: wp.vec3, 
    block_descriptors_lvl2: wp.array1d(dtype=wp.vec4i),
    rawTSDF: wp.array3d(dtype=wp.float16),
    smoothedTSDF: wp.array3d(dtype=wp.float16),
    occupancy_lvl0 : wp.array3d(dtype=wp.int32),
    occupancy_lvl1 : wp.array3d(dtype=wp.int32),
    compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64)):

    tid = wp.tid()
    block_index = tid / 64
    u, v, w = tid % 4, (tid / 4) % 4, (tid / 16) % 4

    desc = block_descriptors_lvl2[block_index]

    if desc.w != 1:
        return
    
    tsdf = wp.float32(0.0)
    total_weight = wp.float32(0.0)

    voxel_coords = wp.vec3i(desc.x, desc.y, desc.z) * 4 + wp.vec3i(u, v, w)
    voxel_lookup_coord, voxel_is_allocated = lookupCheck(voxel_coords,
                                        voxels_per_side,
                                        occupancy_lvl0,
                                        occupancy_lvl1,
                                        compressedOccupancy_lvl2)
    
    if voxel_is_allocated:
        for i in range(-2, 3):
            for j in range(-2, 3):
                for k in range(-2, 3):
                    grid_coords = voxel_coords + wp.vec3i(i,j,k)
                    lookup_coord, ok = lookupCheck(grid_coords, voxels_per_side,
                                        occupancy_lvl0,
                                        occupancy_lvl1,
                                        compressedOccupancy_lvl2)
                    if ok:
                        weight = gaussian_weights[abs(i)] * gaussian_weights[abs(j)] * gaussian_weights[abs(k)]
                        tsdf += wp.float32(rawTSDF[lookup_coord.z][lookup_coord.y][lookup_coord.x]) * weight
                        total_weight += weight

        if total_weight > 0.0:
            tsdf = tsdf / total_weight

    smoothedTSDF[voxel_lookup_coord.z][voxel_lookup_coord.y][voxel_lookup_coord.x] = wp.float16(tsdf)
