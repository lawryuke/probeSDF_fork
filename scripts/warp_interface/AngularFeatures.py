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
    """
    Interpolates the 8 nearest probes at the coordinates of the voxels.
    Stores the result in interpolated_sh_coeffs, with shape (sh_coeffs, N, N, N, 4).
    packed_angular_features has shape (2*sh_coeffs, 2*P, 2*P, 4), such that P² is the number of coarse blocks.
    In the cuda implementation, this is a 3D texture with trilinear filtering allowing for hardware-accelerated interpolation.
    Here, we have to do the interpolation manually.
    """

    tid = wp.tid()  # index of the thread, corresponds to the index of the voxel
    block_index = tid / 64 # index of the block of voxels
    u, v, w = tid % 4, (tid / 4) % 4, (tid / 16) % 4 # local coordinates of the voxel within its 4^3 block

    desc = block_descriptors_lvl2[block_index] 

    if desc.w != 1: # Check if the block of voxels is in use
        return
    
    # coordinates of the voxel in the scene
    voxel_coords = wp.vec3i(desc.x, desc.y, desc.z) * 4 + wp.vec3i(u, v, w) 
    
    # get the index of the coarse block containing the spherical harmonic coefficients
    lookup_coord, coarseBlockID, ok = lookupCoarseBlockID(voxel_coords,  voxels_per_side, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)

    # Find which texels correspond to the 8 nearest probes
    # To do so, we unwind the coarse block ID into a 2D coordinate in the texture atlas of probes.
    packed_angular_features_half_dims = packed_angular_features.shape[1] // 2
    X = coarseBlockID % packed_angular_features_half_dims
    Y = coarseBlockID / packed_angular_features_half_dims

    # Interpolation weights. 
    # We add an offset of .5 to get the center of the voxel instead of its lower corner.
    frac = (wp.vec3(mod16(voxel_coords)) + wp.vec3(0.5)) * (1.0 / 16.0)

    if ok:
        # We iterate over the spherical harmonic coefficients
        for Z in range(sh_coeffs):
            # We load the coefficients corresponding to the 8 nearest probes
            v000 = wp.vec4(packed_angular_features[2*Z+0][2*Y+0][2*X+0])
            v001 = wp.vec4(packed_angular_features[2*Z+0][2*Y+0][2*X+1])
            v010 = wp.vec4(packed_angular_features[2*Z+0][2*Y+1][2*X+0])
            v011 = wp.vec4(packed_angular_features[2*Z+0][2*Y+1][2*X+1])
            v100 = wp.vec4(packed_angular_features[2*Z+1][2*Y+0][2*X+0])
            v101 = wp.vec4(packed_angular_features[2*Z+1][2*Y+0][2*X+1])
            v110 = wp.vec4(packed_angular_features[2*Z+1][2*Y+1][2*X+0])
            v111 = wp.vec4(packed_angular_features[2*Z+1][2*Y+1][2*X+1])

            # Trilinear interpolation
            v00 = wp.lerp(v000, v001, frac.x)
            v01 = wp.lerp(v010, v011, frac.x)

            v10 = wp.lerp(v100, v101, frac.x)
            v11 = wp.lerp(v110, v111, frac.x)

            v0 = wp.lerp(v00, v01, frac.y)
            v1 = wp.lerp(v10, v11, frac.y)

            val = wp.lerp(v0, v1, frac.z)

            # We store the interpolated SH coefficient in the ouput tensor
            interpolated_sh_coeffs[Z][lookup_coord.z][lookup_coord.y][lookup_coord.x] = wp.vec4h(val)


@wp.func
def fetchSHCoeff(interpolated_sh_coeffs: wp.array4d(dtype=wp.vec4h), c: wp.vec3i, j: wp.int32):
    """ A helper method to compact the code just a bit. """
    return wp.vec4(interpolated_sh_coeffs[j][c.z][c.y][c.x])

@wp.kernel
def evalSHBasis_kernel(
    sh_coeffs: wp.int32,
    cameraPos: wp.vec3, 
    useNormalVec: wp.bool,
    voxelSize: wp.float32,
    minCorner: wp.vec3, # min corner of the reconstruction volume
    voxels_per_side: wp.vec3i,
    block_descriptors_lvl2: wp.array1d(dtype=wp.vec4i),
    interpolated_sh_coeffs: wp.array4d(dtype=wp.vec4h),
    normals: wp.array3d(dtype=wp.vec4h),
    angular_features: wp.array3d(dtype=wp.vec4h),
    occupancy_lvl0 : wp.array3d(dtype=wp.int32),
    occupancy_lvl1 : wp.array3d(dtype=wp.int32),
    compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64)):
    """
    Evaluate the SH basis to give the angular features.
    useNormalVec: If True, we evaluate the SH basis in the direction of the normal. Otherwise, we do so in the direction of the reflected vector.
    angular_features: the destination tensor, with shape (N, N, N, 4).
    """

    tid = wp.tid()  # index of the thread, corresponds to the index of the voxel
    block_index = tid / 64 # index of the block of voxels
    u, v, w = tid % 4, (tid / 4) % 4, (tid / 16) % 4 # local coordinates of the voxel within its 4^3 block

    desc = block_descriptors_lvl2[block_index] 

    if desc.w != 1: # Check if the block of voxels is in use
        return
    
    # coordinates of the voxel in the scene
    voxel_coords = wp.vec3i(desc.x, desc.y, desc.z) * 4 + wp.vec3i(u, v, w)

    # world-space coordinates of the voxel. We add .5 to get the center of the voxel.
    voxelCenter = (wp.vec3(voxel_coords) + wp.vec3(0.5)) * voxelSize + minCorner
    
    lookup_coord, ok = lookupCheck(voxel_coords, voxels_per_side, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)

    if ok:
        # Get the normal vector
        N = wp.vec4(normals[lookup_coord.z][lookup_coord.y][lookup_coord.x])
        n = wp.vec3(N.x, N.y, N.z)

        x, y, z = n.x, n.y, n.z

        if not useNormalVec:
            V = wp.normalize(voxelCenter - cameraPos) # unit vector from camera to voxel center
            W = V - n * (wp.dot(n, V) * 2.0) # Reflected vector
            x, y, z = W.x, W.y, W.z

        # We can now fetch all the interpolated SH coefficients and evaluate the SH basis.
        # There is always at least a constant term in the basis
        # We do not apply the normalization constants as these are implicitly embedded in the SH coefficients.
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

        # Store the spatial feature in a 3D tensor, at the same coordinates at all the other attributes (tsdf, normal, etc...)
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
    """
    Computes a positional embedding of the angle of incidence.
    This embedding is 8-dimensional, so we split it into two 4-dimensional components called embedding_0 and embedding_1.
    useNormalVec: If True, we set the angle of incidence to zero as we assume the camera is looking along the normal vector.
    """

    tid = wp.tid()  # index of the thread, corresponds to the index of the voxel
    block_index = tid / 64 # index of the block of voxels
    u, v, w = tid % 4, (tid / 4) % 4, (tid / 16) % 4 # local coordinates of the voxel within its 4^3 block

    desc = block_descriptors_lvl2[block_index] 

    if desc.w != 1: # Check if the block of voxels is in use
        return
    
    # coordinates of the voxel in the scene
    voxel_coords = wp.vec3i(desc.x, desc.y, desc.z) * 4 + wp.vec3i(u, v, w)
    
    # world-space coordinates of the voxel. We add .5 to get the center of the voxel.
    voxelCenter = (wp.vec3(voxel_coords) + wp.vec3(0.5)) * voxelSize + minCorner
    
    lookup_coord, ok = lookupCheck(voxel_coords,  voxels_per_side, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)

    if ok:
        N = wp.vec4(normals[lookup_coord.z][lookup_coord.y][lookup_coord.x])
        n = wp.vec3(N.x, N.y, N.z)

        NdotV = -1.0
        if not useNormalVec:
            V = wp.normalize(voxelCenter - cameraPos) # unit vector from camera to voxel center
            NdotV = wp.dot(n, V)

        # The paper uses (1-NdotV)^k assuming V goes from the voxel to the camera.
        # Here, V is from the camera to the voxel so we get (1+NdotV)^k due to orientation change.
        r1 = 1.0 + NdotV
        r2 = r1*r1
        r3 = r2*r1
        r4 = r2*r2
        r5 = r4*r1

        embedding_0[lookup_coord.z][lookup_coord.y][lookup_coord.x] = wp.vec4h(wp.vec4(0.0, 0.0, r5, r4))
        embedding_1[lookup_coord.z][lookup_coord.y][lookup_coord.x] = wp.vec4h(wp.vec4(r3, r2, r1, 1.0))


@wp.kernel
def sparseProbesToDenseTensor_kernel(
    sh_coeffs: wp.int32,
    block_descriptors_lvl1: wp.array1d(dtype=wp.vec4i),
    packed_angular_features: wp.array3d(dtype=wp.vec4h),
    out_tensor: wp.array4d(dtype=wp.vec4h)):

    tid = wp.tid()
    coarse_block_index = tid / 128
    desc = block_descriptors_lvl1[coarse_block_index] 

    if desc.w != 1:
        return
    
    packed_angular_features_half_dims = packed_angular_features.shape[1] // 2
    X = coarse_block_index % packed_angular_features_half_dims
    Y = coarse_block_index / packed_angular_features_half_dims

    Z = (tid % 128) / 8
    corner = tid % 8
    x = corner % 2
    y = (corner / 2) % 2
    z = corner / 4

    if Z < sh_coeffs:
        val = wp.vec4(packed_angular_features[2*Z+z][2*Y+y][2*X+x])
        out_tensor[Z][desc.z + z][desc.y + y][desc.x + x] = wp.vec4h(val)
