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

# wp.config.mode = "debug"
# wp.config.verify_cuda = True

@wp.func
def rshift(c: wp.vec3ui, s: wp.uint32):
    return wp.vec3ui(c.x >> s, c.y >> s, c.z >> s)

@wp.func
def rshift(c: wp.vec3i, s: wp.int32):
    return wp.vec3i(c.x >> s, c.y >> s, c.z >> s)

@wp.func
def div(a: wp.vec3, b: wp.vec3):
    return wp.vec3(a.x / b.x, a.y / b.y, a.z / b.z)

@wp.func
def mod4(c: wp.vec3i):
    """ Returns c % 4 """
    return wp.vec3i(wp.bit_and(c.x, 3), wp.bit_and(c.y, 3), wp.bit_and(c.z, 3))

@wp.func
def mod16(c: wp.vec3i):
    """ Returns c % 16 """
    return wp.vec3i(wp.bit_and(c.x, 15), wp.bit_and(c.y, 15), wp.bit_and(c.z, 15))

@wp.func
def isWithinVolumeBounds(coord: wp.vec3i, voxels_per_side: wp.vec3i):
    """ Checks if the voxel coordinate in inside the bounds of the grid """
    return  coord.x >= 0 and coord.x < voxels_per_side.x and coord.y >= 0 and coord.y < voxels_per_side.y and coord.z >= 0 and coord.z < voxels_per_side.z

@wp.func
def linearize(coord: wp.vec3i, size: wp.int32):
    """ Coils the 3D coordinate into a linear index.
        coord lives in a 3D volume with side length size.
    """
    return coord.x + (coord.y + coord.z * size) * size

@wp.func
def linearize(coord: wp.vec3i, size: wp.vec3i):
    """ Coils the 3D coordinate into a linear index.
        coord lives in a 3D volume with side lengths size.
    """
    return coord.x + (coord.y + coord.z * size.y) * size.x

@wp.func
def unlinearize(k: wp.int32, size: wp.vec3i):
    """ Uncoil the 1D coordinate into a 3D coordinate.
        The returned coordinate lives in a 3D volume with side lengths size.
    """
    x = k % size.x
    y = (k / size.x) % size.y
    z = (k / size.x) / size.y
    return wp.vec3i(x, y, z)

@wp.func
def fetchMask(masks: wp.array3d(dtype=wp.uint64), coord: wp.vec3i):
    return masks[coord.z][coord.y][coord.x]

@wp.func
def fetchOccupancy(occupancy: wp.array3d(dtype=wp.int32), coord: wp.vec3i):
    return occupancy[coord.z][coord.y][coord.x]

@wp.func
def fetchNeighbors(neighbors: wp.array3d(dtype=wp.vec4i), coord: wp.vec3i):
    return neighbors[coord.z][coord.y][coord.x]

@wp.func
def checkMask(mask: wp.uint64, subCoords: wp.vec3i): # in [0, 3]
    """ Tests if the bit indexed by subCoords is set. """
    n = wp.uint64(linearize(subCoords, 4))
    return (wp.rshift(mask, n) & wp.uint64(1)) != wp.uint64(0)

@wp.func
def unpackivec3(k : int):
    """ Splits k into 3 groups of ten bits. """
    mask = 1023
    return wp.vec3i(wp.bit_and(wp.rshift(k,  0), mask), 
                    wp.bit_and(wp.rshift(k, 10), mask), 
                    wp.bit_and(wp.rshift(k, 20), mask))

@wp.func
def packivec3(c: wp.vec3i):
    k = (c.z & 1023) << 20
    k = k | ((c.y & 1023) << 10)
    k = k | (c.x & 1023)
    return k

@wp.func
def lookupCheck(coord: wp.vec3i, voxels_per_side: wp.vec3i,
           occupancy_lvl0 : wp.array3d(dtype=wp.int32),
           occupancy_lvl1 : wp.array3d(dtype=wp.int32),
           compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64)):
    """
    Tests if the voxel at coord exists or not.
    If the voxel exists, returns its 3D index in the voxel tensor, which can be used to retrieve attributes such as TSDF, normal vector, etc...
    Returns a tuple (lookup_coord: vec3i, exists: bool).
    """

    if isWithinVolumeBounds(coord, voxels_per_side): # Test if we are within the bounding box of the volume
        coarseAncestry = coord / 16
        fineAncestry = mod4(coord / 4)
        # sample the occupancy texture at the top level of the sparse structure
        k = occupancy_lvl0[coarseAncestry.z][coarseAncestry.y][coarseAncestry.x]
        if k >= 0: # Test if the pointer is valid
            # Convert the pointer to a 3D offset in the occupancy texture of the second level in the sparse structure.
            c = unpackivec3(k) * 4 + fineAncestry
            k = occupancy_lvl1[c.z][c.y][c.x]
            if k >= 0: # Test if the pointer is valid
                # Convert the pointer to a 3D offset in the third level in the sparse structure.
                c = unpackivec3(k)
                # before that, we have to check if the voxel actually exists by testing the bitmask
                if checkMask(compressedOccupancy_lvl2[c.z][c.y][c.x], mod4(coord)):
                    # Actual 3D offset in the third level, 
                    # can be used to index into all the attribute tensors 
                    # (tsdf, normal, spatial and angular features).
                    lookup_coord = c * 4 + mod4(coord) 
                    return lookup_coord, True
    return wp.vec3i(-1), False


@wp.func
def lookupCoarseBlockID(coord: wp.vec3i, voxels_per_side: wp.vec3i,
           occupancy_lvl0 : wp.array3d(dtype=wp.int32),
           occupancy_lvl1 : wp.array3d(dtype=wp.int32),
           compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64)):
    """
    Tests if the voxel at coord exists or not.
    If the voxel exists, returns its 3D index in the voxel tensor, which can be used to retrieve attributes such as TSDF, normal vector, etc...
    Additionally returns the index of the coarse block (16^3) this voxel lives in.
    The coarse block ID is useful to sample the tri-plane representation and the probes since they are stored at a coarser resolution than the voxels.
    Returns a tuple (lookup_coord: vec3i, coarseBlockID: int, exists: bool).
    """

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
    """
    Tests if the voxel at coord exists or not.
    If the voxel exists, returns the TSDF of that voxel and its 3D index in the voxel tensor, 
    which can be used to retrieve attributes such as the normal vector.
    Returns a tuple (lookup_coord: vec3i, tsdf: float, exists: bool).
    """
    lookup_coord, ok = lookupCheck(coord, voxels_per_side, occupancy_lvl0, occupancy_lvl1,
                compressedOccupancy_lvl2)
    
    if ok:
        return lookup_coord, wp.float32(smoothedTSDF[lookup_coord.z][lookup_coord.y][lookup_coord.x]), True
    else:
        return wp.vec3i(-1), 0.0, False
    

@wp.func
def finiteDiffs(b0: wp.bool, b1: wp.bool, b2: wp.bool, 
                f0: wp.float32, f1: wp.float32, f2: wp.float32):
    """
    Helper method to compute finite differences.
    Switches between centered, forward and backward finite differences in case one neighbor is missing.
    """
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
