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
def lookupColor(p: wp.vec3i, voxels_per_side: wp.vec3i,
            voxel_colors: wp.array3d(dtype=wp.vec4h),
            occupancy_lvl0 : wp.array3d(dtype=wp.int32),
            occupancy_lvl1 : wp.array3d(dtype=wp.int32),
            compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64)):
    lookup_coord, ok = lookupCheck(p, voxels_per_side, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    if ok:
        return wp.vec4(voxel_colors[lookup_coord.z][lookup_coord.y][lookup_coord.x])
    else:
        return wp.vec4(0.0)

@wp.kernel
def extractVertexColors_kernel(
    voxels_per_side: wp.vec3i,
    voxel_size: wp.float32,
    minCorner: wp.vec3,
    vertices: wp.array1d(dtype=wp.vec4),
    vertex_colors: wp.array1d(dtype=wp.vec4h),
    voxel_colors: wp.array3d(dtype=wp.vec4h),
    occupancy_lvl0 : wp.array3d(dtype=wp.int32),
    occupancy_lvl1 : wp.array3d(dtype=wp.int32),
    compressedOccupancy_lvl2: wp.array3d(dtype=wp.uint64)):

    tid = wp.tid()

    vert = vertices[tid]

    p = (wp.vec3(vert.x, vert.y, vert.z) - minCorner) * (1.0 / voxel_size) - wp.vec3(0.5)
    floor_p = wp.vec3(wp.floor(p.x), wp.floor(p.y), wp.floor(p.z))
    frac = p - floor_p
    int_p = wp.vec3i(floor_p)

    v000 = lookupColor(int_p+wp.vec3i(0,0,0), voxels_per_side, voxel_colors, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    v001 = lookupColor(int_p+wp.vec3i(1,0,0), voxels_per_side, voxel_colors, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    v010 = lookupColor(int_p+wp.vec3i(0,1,0), voxels_per_side, voxel_colors, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    v011 = lookupColor(int_p+wp.vec3i(1,1,0), voxels_per_side, voxel_colors, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    v100 = lookupColor(int_p+wp.vec3i(0,0,1), voxels_per_side, voxel_colors, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    v101 = lookupColor(int_p+wp.vec3i(1,0,1), voxels_per_side, voxel_colors, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    v110 = lookupColor(int_p+wp.vec3i(0,1,1), voxels_per_side, voxel_colors, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)
    v111 = lookupColor(int_p+wp.vec3i(1,1,1), voxels_per_side, voxel_colors, occupancy_lvl0, occupancy_lvl1, compressedOccupancy_lvl2)

    v00 = wp.lerp(v000, v001, frac.x)
    v01 = wp.lerp(v010, v011, frac.x)

    v10 = wp.lerp(v100, v101, frac.x)
    v11 = wp.lerp(v110, v111, frac.x)

    v0 = wp.lerp(v00, v01, frac.y)
    v1 = wp.lerp(v10, v11, frac.y)

    val = wp.lerp(v0, v1, frac.z)
    val = wp.max(wp.min(val, wp.vec4(1.0)), wp.vec4(0.0))
    val.w = 1.0
    vertex_colors[tid] = wp.vec4h(val)