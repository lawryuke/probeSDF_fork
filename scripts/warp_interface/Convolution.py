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
    compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64),
    convolution_offsets: wp.array1d(dtype=wp.vec3i)):
    """
    Applies a 5^3 gaussian kernel on the rawTSDF.
    Stores the smoothed TSDF in smoothedTSDF.
    """

    tid = wp.tid()  # index of the thread, corresponds to the index of the voxel
    block_index = tid / 64 # index of the block of voxels
    u, v, w = tid % 4, (tid / 4) % 4, (tid / 16) % 4 # local coordinates of the voxel within its 4^3 block

    desc = block_descriptors_lvl2[block_index] 

    if desc.w != 1: # Check if the block of voxels is in use
        return
    
    tsdf = wp.float32(0.0)
    total_weight = wp.float32(0.0)

    # coordinates of the voxel in the scene
    voxel_coords = wp.vec3i(desc.x, desc.y, desc.z) * 4 + wp.vec3i(u, v, w) 
    voxel_lookup_coord, voxel_is_allocated = lookupCheck(voxel_coords,
                                        voxels_per_side,
                                        occupancy_lvl0,
                                        occupancy_lvl1,
                                        compressedOccupancy_lvl2)
    
    if voxel_is_allocated:
        # iterate over the 5^3 neighborhood of the voxel
        # The list of offsets is supplied through a tensor, instead of using a triple nested for loop.
        # Using a nested for loop takes forever to compile due to the compiler unrolling all 125 iterations.
        for i in range(convolution_offsets.shape[0]):
            offset = convolution_offsets[i] # in [-2, +2]^3
            grid_coords = voxel_coords + offset
            lookup_coord, ok = lookupCheck(grid_coords, voxels_per_side,
                                occupancy_lvl0,
                                occupancy_lvl1,
                                compressedOccupancy_lvl2)
            if ok: # Test if the neighbor exists
                weight = gaussian_weights[abs(offset.x)] * gaussian_weights[abs(offset.y)] * gaussian_weights[abs(offset.z)]
                tsdf += wp.float32(rawTSDF[lookup_coord.z][lookup_coord.y][lookup_coord.x]) * weight
                total_weight += weight

        if total_weight > 0.0:
            tsdf = tsdf / total_weight # normalize the weight to sum up to one.

        smoothedTSDF[voxel_lookup_coord.z][voxel_lookup_coord.y][voxel_lookup_coord.x] = wp.float16(tsdf)
