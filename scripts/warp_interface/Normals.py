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
def computeNormals_kernel(
    voxels_per_side: wp.vec3i,
    block_descriptors_lvl2: wp.array1d(dtype=wp.vec4i),
    smoothedTSDF: wp.array3d(dtype=wp.float16),
    normals: wp.array3d(dtype=wp.vec4h),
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
    N = wp.vec3(0.0)

    lookup_coord, f0, b0 = lookupTSDF(voxel_coords + wp.vec3i(0,0,0),  voxels_per_side, smoothedTSDF, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    _, f1, b1 = lookupTSDF(voxel_coords + wp.vec3i(+1,0,0), voxels_per_side, smoothedTSDF, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    _, f2, b2 = lookupTSDF(voxel_coords + wp.vec3i(-1,0,0), voxels_per_side, smoothedTSDF, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    _, f3, b3 = lookupTSDF(voxel_coords + wp.vec3i(0,+1,0), voxels_per_side, smoothedTSDF, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    _, f4, b4 = lookupTSDF(voxel_coords + wp.vec3i(0,-1,0), voxels_per_side, smoothedTSDF, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    _, f5, b5 = lookupTSDF(voxel_coords + wp.vec3i(0,0,+1), voxels_per_side, smoothedTSDF, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    _, f6, b6 = lookupTSDF(voxel_coords + wp.vec3i(0,0,-1), voxels_per_side, smoothedTSDF, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)

    nx, ok_x = finiteDiffs(b0, b1, b2, f0, f1, f2)
    ny, ok_y = finiteDiffs(b0, b3, b4, f0, f3, f4)
    nz, ok_z = finiteDiffs(b0, b5, b6, f0, f5, f6)

    if ok_x and ok_y and ok_z:
        N = wp.normalize(wp.vec3(nx, ny, nz))

    normals[lookup_coord.z][lookup_coord.y][lookup_coord.x] = wp.vec4h(wp.vec4(N.x, N.y, N.z, 0.0))
    