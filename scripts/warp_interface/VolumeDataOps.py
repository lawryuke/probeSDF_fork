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

import warp as wp

@wp.func
def mod4(c: wp.vec3i):
    return wp.vec3i(wp.bit_and(c.x, 3), wp.bit_and(c.y, 3), wp.bit_and(c.z, 3))

@wp.func
def mod16(c: wp.vec3i):
    return wp.vec3i(wp.bit_and(c.x, 15), wp.bit_and(c.y, 15), wp.bit_and(c.z, 15))

@wp.func
def isWithinVolumeBounds(coord: wp.vec3i, voxels_per_side: wp.vec3i):
    return  coord.x >= 0 and coord.x < voxels_per_side.x and coord.y >= 0 and coord.y < voxels_per_side.y and coord.z >= 0 and coord.z < voxels_per_side.z

@wp.func
def linearize(coord: wp.vec3i, size: wp.int32):
    return coord.x + (coord.y + coord.z * size) * size

@wp.func
def linearize(coord: wp.vec3i, size: wp.vec3i):
    return coord.x + (coord.y + coord.z * size.y) * size.x

@wp.func
def checkMask(mask: wp.uint64, subCoords: wp.vec3i): # in [0, 3]
    n = wp.uint64(subCoords.x + subCoords.y * 4 + subCoords.z * 16)
    return wp.int32(wp.rshift(mask, n)) & 1 != 0

@wp.func
def unpackivec3(k : int):
    mask = 1023
    return wp.vec3i(wp.bit_and(wp.rshift(k,  0), mask), 
                    wp.bit_and(wp.rshift(k, 10), mask), 
                    wp.bit_and(wp.rshift(k, 20), mask))

@wp.func
def lookupCheck(coord: wp.vec3i, voxels_per_side: wp.vec3i,
           occupancy_lvl0 : wp.array3d(dtype=wp.int32),
           occupancy_lvl1 : wp.array3d(dtype=wp.int32),
           compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64)):

    if isWithinVolumeBounds(coord, voxels_per_side):
        coarseAncestry = coord / 16
        fineAncestry = mod4(coord / 4)
        k = occupancy_lvl0[coarseAncestry.z][coarseAncestry.y][coarseAncestry.x]
        if k >= 0:
            c = unpackivec3(k) * 4 + fineAncestry
            k = occupancy_lvl1[c.z][c.y][c.x]
            if k >= 0:
                c = unpackivec3(k)
                m = compressedOccupancy_lvl2[c.z][c.y][c.x]
                if checkMask(m, mod4(coord)):
                    lookup_coord = c * 4 + mod4(coord)
                    return lookup_coord, True
    return wp.vec3i(-1), False


@wp.func
def lookupCoarseBlockID(coord: wp.vec3i, voxels_per_side: wp.vec3i,
           occupancy_lvl0 : wp.array3d(dtype=wp.int32),
           occupancy_lvl1 : wp.array3d(dtype=wp.int32),
           compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64)):

    if isWithinVolumeBounds(coord, voxels_per_side):
        coarseAncestry = coord / 16
        fineAncestry = mod4(coord / 4)
        k = occupancy_lvl0[coarseAncestry.z][coarseAncestry.y][coarseAncestry.x]
        if k >= 0:
            coarseBlockID = linearize(unpackivec3(k), occupancy_lvl1.shape[0] / 4)
            c = unpackivec3(k) * 4 + fineAncestry
            k = occupancy_lvl1[c.z][c.y][c.x]
            if k >= 0:
                c = unpackivec3(k)
                m = compressedOccupancy_lvl2[c.z][c.y][c.x]
                if checkMask(m, mod4(coord)):
                    lookup_coord = c * 4 + mod4(coord)
                    return lookup_coord, coarseBlockID, True
    return wp.vec3i(-1), -1, False

@wp.func
def lookupTSDF(coord: wp.vec3i, voxels_per_side: wp.vec3i,
        smoothedTSDF: wp.array3d(dtype=wp.float16),
        occupancy_lvl0 : wp.array3d(dtype=wp.int32),
        occupancy_lvl1 : wp.array3d(dtype=wp.int32),
        compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64)):

    lookup_coord, ok = lookupCheck(coord, voxels_per_side, occupancy_lvl0, occupancy_lvl1,
                compressedOccupancy_lvl2)
    
    if ok:
        return lookup_coord, wp.float32(smoothedTSDF[lookup_coord.z][lookup_coord.y][lookup_coord.x]), True
    else:
        return wp.vec3i(-1), 0.0, False
    

@wp.func
def finiteDiffs(b0: wp.bool, b1: wp.bool, b2: wp.bool, 
                f0: wp.float32, f1: wp.float32, f2: wp.float32):
    f = wp.float(0.0)
    if b0 and b1 and b2:
        f = f1 - f2
    elif b0 and b1:
        f = (f1 - f0) * 2.0
    elif b0 and b2:
        f = (f0 - f2) * 2.0
    else:
        return f, False
    return f, True
