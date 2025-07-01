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
    """
    Expand the tri-planar representation into per-voxel spatial features.
    features: contains the local tri-plane factorization.
    spatial_features: destination for the spatial features.
    """

    tid = wp.tid()  # index of the thread, corresponds to the index of the voxel
    block_index = tid / 64 # index of the block of voxels
    u, v, w = tid % 4, (tid / 4) % 4, (tid / 16) % 4 # local coordinates of the voxel within its 4^3 block
    localCoords = wp.vec3i(u, v, w)

    desc = block_descriptors_lvl2[block_index] 

    if desc.w != 1: # Check if the block of voxels is in use
        return
    
    voxel_coords = wp.vec3i(desc.x, desc.y, desc.z) * 4 + localCoords # coordinates of the voxel in the scene

    # get the index of the coarse block containing the tri-planar factorization
    lookup_coord, coarseBlockID, ok = lookupCoarseBlockID(voxel_coords,  voxels_per_side, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)

    if ok:
        # Planes: x (y, z) | y (z, x) | z (x,y)

        # The indices within the 16x16 planes
        # We use a tiling pattern so that each voxel block loads consecutive elements from the plane
        local_indices = wp.vec3i(0) 
        local_indices.x = coil2D(wp.vec2i(desc.y % 4, desc.z % 4), wp.vec2i(localCoords.y, localCoords.z))
        local_indices.y = coil2D(wp.vec2i(desc.z % 4, desc.x % 4), wp.vec2i(localCoords.z, localCoords.x))
        local_indices.z = coil2D(wp.vec2i(desc.x % 4, desc.y % 4), wp.vec2i(localCoords.x, localCoords.y))

        # Global indices within the buffer
        # The planes are not interleaved:
        # First all the yz planes are stored, then all the zx planes and finally all the xy planes
        global_indices = wp.vec3i(0) 
        numCoarseBlockDescriptors = (occupancy_lvl1.shape[0] * occupancy_lvl1.shape[1] * occupancy_lvl1.shape[2]) / 64
        global_indices.x = (numCoarseBlockDescriptors * 0 + coarseBlockID) * 256 + local_indices.x
        global_indices.y = (numCoarseBlockDescriptors * 1 + coarseBlockID) * 256 + local_indices.y
        global_indices.z = (numCoarseBlockDescriptors * 2 + coarseBlockID) * 256 + local_indices.z

        # Fetch the features from the three planes
        f0 = wp.vec4(features[global_indices.x])
        f1 = wp.vec4(features[global_indices.y])
        f2 = wp.vec4(features[global_indices.z])

        # Apply component-wise multiplication
        f = wp.vec4(
                f0.x * f1.x * f2.x,
                f0.y * f1.y * f2.y,
                f0.z * f1.z * f2.z,
                f0.w * f1.w * f2.w
            )

        # Store the spatial feature in a 3D tensor, at the same coordinates at the other attributes (tsdf, normal, etc...)
        spatial_features[lookup_coord.z][lookup_coord.y][lookup_coord.x] = wp.vec4h(f)
    


@wp.kernel
def sparseTriplanesToDenseTensor_kernel(
    voxels_per_side: wp.vec3i,
    numCoarseBlockDescriptors: wp.int32,
    block_descriptors_lvl1: wp.array1d(dtype=wp.vec4i),
    features: wp.array1d(dtype=wp.vec4h),
    out_tensor: wp.array3d(dtype=wp.vec4h)):

    tid = wp.tid()
    coarseBlockID = tid / 256
    desc = block_descriptors_lvl1[coarseBlockID] 

    if desc.w != 1:
        return
    
    # Undo the tiling to store the plane texels in a more intuitive order.
    u, v = tid % 16, (tid / 16) % 16
    x, y = u % 4, v % 4
    X, Y = (u / 4) % 4, (v / 4) % 4

    local_index = coil2D(wp.vec2i(X, Y), wp.vec2i(x, y))

    global_indices = wp.vec3i(0) 
    global_indices.x = (numCoarseBlockDescriptors * 0 + coarseBlockID) * 256 + local_index
    global_indices.y = (numCoarseBlockDescriptors * 1 + coarseBlockID) * 256 + local_index
    global_indices.z = (numCoarseBlockDescriptors * 2 + coarseBlockID) * 256 + local_index

    f0 = wp.vec4(features[global_indices.x])
    f1 = wp.vec4(features[global_indices.y])
    f2 = wp.vec4(features[global_indices.z])

    W, H, D = (voxels_per_side[0] + 15) // 16, (voxels_per_side[1] + 15) // 16, (voxels_per_side[2] + 15) // 16
    K = linearize(wp.vec3i(desc.x, desc.y, desc.z), wp.vec3i(W, H, D))

    out_tensor[0][K][tid % 256] = wp.vec4h(f0)
    out_tensor[1][K][tid % 256] = wp.vec4h(f1)
    out_tensor[2][K][tid % 256] = wp.vec4h(f2)

