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
def lookupCheckWithLvl(coord: wp.vec3i, voxels_per_side: wp.vec3i,
           occupancy_lvl0 : wp.array3d(dtype=wp.int32),
           occupancy_lvl1 : wp.array3d(dtype=wp.int32),
           compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64),
            inoutFlag_lvl0: wp.array3d(dtype=wp.uint64),
            inoutFlag_lvl1: wp.array3d(dtype=wp.uint64),
            inoutFlag_lvl2: wp.array3d(dtype=wp.uint64)):

    lvl = 0
    lookup_coord = wp.vec3i(-1)
    allocated = False
    inside = False
    if isWithinVolumeBounds(coord, voxels_per_side):
        coarseAncestry = coord / 16
        fineAncestry = mod4(coord / 4)
        localCoord = mod4(coord)
        k = occupancy_lvl0[coarseAncestry.z][coarseAncestry.y][coarseAncestry.x]
        if k >= 0:
            lvl+=1
            c0 = unpackivec3(k) * 4 + fineAncestry
            k = occupancy_lvl1[c0.z][c0.y][c0.x]
            if k >= 0:
                lvl+=1
                c1 = unpackivec3(k)
                lookup_coord = c1 * 4 + localCoord
                allocated = checkMask(compressedOccupancy_lvl2[c1.z][c1.y][c1.x], localCoord)
                inside = checkMask(inoutFlag_lvl2[c1.z][c1.y][c1.x], localCoord)
                if allocated:
                    lvl+=1
            else:
                inside = checkMask(inoutFlag_lvl1[c0.z//4][c0.y//4][c0.x//4], fineAncestry)
        else:
            inside = checkMask(inoutFlag_lvl0[coarseAncestry.z//4][coarseAncestry.y//4][coarseAncestry.x//4], mod4(coarseAncestry))

    return lookup_coord, allocated, lvl, inside

@wp.kernel
def volume_slice_kernel(
    voxels_per_side: wp.vec3i,
    axis: wp.int32,
    slice_position: wp.int32,
    type: wp.int32,
    block_descriptors_lvl2: wp.array1d(dtype=wp.vec4i),
    smoothedTSDF: wp.array3d(dtype=wp.float16),
    normals: wp.array3d(dtype=wp.vec4h),
    custom_data: wp.array3d(dtype=wp.vec4h),
    out_image: wp.array2d(dtype=wp.vec4), 
    occupancy_lvl0 : wp.array3d(dtype=wp.int32),
    occupancy_lvl1 : wp.array3d(dtype=wp.int32),
    compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64),
    inoutFlag_lvl0: wp.array3d(dtype=wp.uint64),
    inoutFlag_lvl1: wp.array3d(dtype=wp.uint64),
    inoutFlag_lvl2: wp.array3d(dtype=wp.uint64)):
    """
    Takes a 2D slice of the sparse voxel grid.
    We run one thread for each pixel of the slice.
    """

    # Compute the coordinates of the pixel in the 2D slice
    # We use tiles of 16x16 threads.
    Sy = out_image.shape[0]
    Sx = out_image.shape[1]
    Nx, Ny = (Sx + 15) / 16, (Sy + 15) / 16

    tid = wp.tid()
    tile = tid / 256

    Tx, Ty = tile % Nx, tile / Nx
    tx, ty = tid % 16, (tid / 16) % 16

    # 2D coordinates in the slice
    u, v = Tx * 16 + tx, Ty * 16 + ty

    if u >= Sx or v >= Sy:
        return # Out of bounds
    
    # The 3rd coordinate of the slice is supplied as an argument.
    coords = wp.vec3i(-1, -1, -1)
    if axis == 0: # slice along X
        coords = wp.vec3i(slice_position, u, v)
    elif axis == 1: # slice along Y
        coords = wp.vec3i(u, slice_position, v)
    else: # slice along Z
        coords = wp.vec3i(u, v, slice_position)

    # Now that we have a 3D coordinate in the volume, 
    # we do a lookup to find out if the voxel at the queried location exists.
    # We also retrieve the level at which we looked in the sparse structure 
    # and whether the query point is inside or outside of the implicit surface
    lookup_coord, allocated, lvl, inside = lookupCheckWithLvl(coords, voxels_per_side, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2, inoutFlag_lvl0, inoutFlag_lvl1, inoutFlag_lvl2)

    if not allocated:
        s = wp.float32(lvl) / 3.0 # lvl is 0, 1 or 2. We map it to a color so that we can visualize the hierarchy
        if not inside:
            out_image[v][u] = wp.vec4(s, s, s, 1.0)
        else:
            # Alter the color if we are inside of the implicit surface, also for visualization
            out_image[v][u] = wp.vec4(1.0, s, s, 1.0)
        return
    
    if type == 0: # Output the tsdf as a color
        tsdf = wp.float32(smoothedTSDF[lookup_coord.z][lookup_coord.y][lookup_coord.x])
        out_image[v][u] = wp.vec4(wp.max(tsdf, 0.0), 0.0, wp.max(-tsdf, 0.0), 1.0)
    elif type == 1: # Output the normal as a color
        normal = wp.vec4(normals[lookup_coord.z][lookup_coord.y][lookup_coord.x])
        out_image[v][u] = wp.vec4(normal.x * 0.5 + 0.5,
                                normal.y * 0.5 + 0.5,
                                normal.z * 0.5 + 0.5, 1.0)
    elif type == 2: # Directly interpret the supplied attribute as a color.
        data = wp.vec4(custom_data[lookup_coord.z][lookup_coord.y][lookup_coord.x])
        out_image[v][u] = wp.vec4(data)
    else:
        out_image[v][u] = wp.vec4(1.0)
