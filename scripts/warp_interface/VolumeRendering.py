from VolumeDataOps import *

PROJECTION_OPENCV = 1
PROJECTION_FOURDVIEW = 2

@wp.func
def toNDC(
    Pixel: wp.vec2,
    projection_model: int,
    K: wp.vec4,
    distortion: wp.vec4,
    undistort: wp.bool):
    """ Compute normalized device coordinates (in [-1, +1]^2) from pixel coordinates.
        If undistort is True, the input pixel coordinates will be undistorted.
    """
    fx, fy, cx, cy = K.x, K.y, K.z, K.w
    if projection_model == PROJECTION_FOURDVIEW:
        # Undistort first, then convert to NDC.
        k1, k2, cx_dist, cy_dist = distortion.x, distortion.y, distortion.z, distortion.w
        if undistort:
            dx = Pixel.x - cx_dist
            dy = Pixel.y - cy_dist
            # rd: radius with distortion
            # rd: undistorted radius
            # rd = ru * (1 + k1 * ru2 + k2 * ru4)
            rd = wp.sqrt(dx*dx + dy*dy) / 1000.0
            ru = rd
            for _ in range(10): # Newton's method
                ru2 = ru*ru
                ru4 = ru2*ru2
                f = ru * (1.0 + k1*ru2 + k2*ru4) - rd
                fprime = 1.0 + 3.0*k1*ru2 + 5.0*k2*ru4
                ru -= f / fprime
            Pixel = wp.vec2(cx_dist, cy_dist) + wp.vec2(dx, dy) * ru / max(rd, 1.0E-6) # Avoid division by zero
        return wp.vec2((Pixel.x - cx) / fx, (Pixel.y - cy) / fy)
    elif projection_model == PROJECTION_OPENCV:
        # Convert to NDC first, then undistort
        k1, k2 = distortion.x, distortion.y
        NDC = wp.vec2((Pixel.x - cx) / fx, (Pixel.y - cy) / fy)
        if undistort:
            rDist = wp.sqrt(NDC.x*NDC.x + NDC.y*NDC.y)
            r = rDist
            for _ in range(10): # Newton's method
                r2 = r*r
                f = r * ( 1.0 + r2 * (k1 + r2 * k2)  ) - rDist
                fprime = 1.0 + r2 * (3.0 * k1 + r2 * 5.0 * k2)
                r -= f / fprime
            s = r / max(rDist, 1.0E-6)
            NDC *= s
        return NDC
    else:
        return wp.vec2(0.0)

@wp.func
def toGridCoord(coord: wp.vec3, minCorner: wp.vec3, voxel_size: wp.float32):
    return (coord - minCorner) * (1.0 / voxel_size)

@wp.func
def rayVSbox(base: wp.vec3, ray_inv: wp.vec3, minCorner: wp.vec3, maxCorner: wp.vec3):
    tx1 = (minCorner.x - base.x) * ray_inv.x
    tx2 = (maxCorner.x - base.x) * ray_inv.x

    tmin = min(tx1, tx2)
    tmax = max(tx1, tx2)

    ty1 = (minCorner.y - base.y) * ray_inv.y
    ty2 = (maxCorner.y - base.y) * ray_inv.y

    tmin = max(tmin, min(ty1, ty2))
    tmax = min(tmax, max(ty1, ty2))

    tz1 = (minCorner.z - base.z) * ray_inv.z
    tz2 = (maxCorner.z - base.z) * ray_inv.z

    tmin = max(tmin, min(tz1, tz2))
    tmax = min(tmax, max(tz1, tz2))

    tmin = max(0.0, tmin)
    return tmax >= tmin, tmin, tmax

@wp.func
def nextGridIntersection(
        start: wp.vec3,
        ray: wp.vec3,
        shift_c: wp.vec3i,
        scale: wp.float32,
        t_next: wp.float32,
        MIN_STEP_SIZE: wp.float32):
    eps = 0.001 + 0.5
    next_boundary = wp.vec3(0.0)

    if ray.x >= 0.0:
        next_boundary.x = wp.float32(shift_c.x) + scale + eps
    else:
        next_boundary.x = wp.float32(shift_c.x) - eps
    if ray.y >= 0.0:
        next_boundary.y = wp.float32(shift_c.y) + scale + eps
    else:
        next_boundary.y = wp.float32(shift_c.y) - eps
    if ray.z >= 0.0:
        next_boundary.z = wp.float32(shift_c.z) + scale + eps
    else:
        next_boundary.z = wp.float32(shift_c.z) - eps

    next_intersections = div(next_boundary - start, ray)
    t_next = max(min(next_intersections.x, min(next_intersections.y, next_intersections.z)), t_next + MIN_STEP_SIZE)
    return t_next


@wp.func
def testOccupancy(
        start: wp.vec3,
        ray: wp.vec3,
        cell_coord: wp.vec3i,
        t: wp.float32,
        MIN_STEP_SIZE: wp.float32,
        occupancy_lvl0 : wp.array3d(dtype=wp.int32),
        occupancy_lvl1 : wp.array3d(dtype=wp.int32),
        compressedOccupancy_lvl0: wp.array3d(dtype=wp.uint64),
        compressedOccupancy_lvl1: wp.array3d(dtype=wp.uint64),
        compressedOccupancy_interpolation: wp.array3d(dtype=wp.uint64)):

    S = compressedOccupancy_lvl0.shape[0]

    cell_coord_s0 = rshift(cell_coord, 0)
    cell_coord_s2 = rshift(cell_coord, 2)
    cell_coord_s4 = rshift(cell_coord, 4)
    cell_coord_s6 = rshift(cell_coord, 6)

    if cell_coord_s6.x >= S or cell_coord_s6.y >= S or cell_coord_s6.z >= S:
        t_next = nextGridIntersection(start, ray, cell_coord_s6 * 64, 64.0, t, MIN_STEP_SIZE)
        return False, t_next, wp.vec3i(-1)

    compressedOccupancy0 = fetchMask(compressedOccupancy_lvl0, cell_coord_s6)
    if compressedOccupancy0 == wp.uint64(0):
        t_next = nextGridIntersection(start, ray, cell_coord_s6 * 64, 64.0, t, MIN_STEP_SIZE)
        return False, t_next, wp.vec3i(-1)

    if not checkMask(compressedOccupancy0, mod4(cell_coord_s4)):
        t_next = nextGridIntersection(start, ray, cell_coord_s4 * 16, 16.0, t, MIN_STEP_SIZE)
        return False, t_next, wp.vec3i(-1)

    atlasCoords0 = fetchOccupancy(occupancy_lvl0, cell_coord_s4)
    compressedOccupancy1 = fetchMask(compressedOccupancy_lvl1, unpackivec3(atlasCoords0))

    if not checkMask(compressedOccupancy1, mod4(cell_coord_s2)):
        t_next = nextGridIntersection(start, ray, cell_coord_s2 * 4, 4.0, t, MIN_STEP_SIZE)
        return False, t_next, wp.vec3i(-1)

    fineAtlasCoords = unpackivec3(atlasCoords0) * 4 + mod4(cell_coord_s2)
    atlasCoords1 = fetchOccupancy(occupancy_lvl1, fineAtlasCoords)
    compressedOccupancy2 = fetchMask(compressedOccupancy_interpolation, unpackivec3(atlasCoords1))

    if not checkMask(compressedOccupancy2, mod4(cell_coord_s0)):
        t_next = nextGridIntersection(start, ray, cell_coord_s0 * 1, 1.0, t, MIN_STEP_SIZE)
        return False, t_next, wp.vec3i(-1)
    
    return True, t_next, fineAtlasCoords

@wp.func
def fetchVoxel(voxels : wp.array3d(dtype=wp.vec4h), c: wp.vec3i):
    return wp.vec4(voxels[c.z][c.y][c.x])

@wp.func
def sampleVolume(
    fineAtlasCoords: wp.vec3i, 
    cell_coords: wp.vec3i,
    frac: wp.vec3,
    voxels : wp.array3d(dtype=wp.vec4h),
    neighbors1 : wp.array3d(dtype=wp.vec4i),
    neighbors2 : wp.array3d(dtype=wp.vec4i)):

    c0 = fetchNeighbors(neighbors1, fineAtlasCoords)
    c1 = fetchNeighbors(neighbors2, fineAtlasCoords)
    subcoords = mod4(cell_coords)
    suffix = packivec3(subcoords)

    fx, fy, fz = subcoords.x==3, subcoords.y==3, subcoords.z==3

    if not fx:
        c0.y = c0.x
        c0.w = c0.z
        c1.y = c1.x
        c1.w = c1.z

    if not fy:
        c0.z = c0.x
        c0.w = c0.y
        c1.z = c1.x
        c1.w = c1.y
        
    if not fz:
        c1 = c0
    
    AtlasCoords0 = (c0.x << 2) | ((suffix +       0) & 3148803)
    AtlasCoords1 = (c0.y << 2) | ((suffix +       1) & 3148803)
    AtlasCoords2 = (c0.z << 2) | ((suffix +    1024) & 3148803)
    AtlasCoords3 = (c0.w << 2) | ((suffix +    1025) & 3148803)
    AtlasCoords4 = (c1.x << 2) | ((suffix + 1048576) & 3148803)
    AtlasCoords5 = (c1.y << 2) | ((suffix + 1048577) & 3148803)
    AtlasCoords6 = (c1.z << 2) | ((suffix + 1049600) & 3148803)
    AtlasCoords7 = (c1.w << 2) | ((suffix + 1049601) & 3148803)

    v000 = fetchVoxel(voxels, unpackivec3(AtlasCoords0))
    v001 = fetchVoxel(voxels, unpackivec3(AtlasCoords1))
    v010 = fetchVoxel(voxels, unpackivec3(AtlasCoords2))
    v011 = fetchVoxel(voxels, unpackivec3(AtlasCoords3))
    v100 = fetchVoxel(voxels, unpackivec3(AtlasCoords4))
    v101 = fetchVoxel(voxels, unpackivec3(AtlasCoords5))
    v110 = fetchVoxel(voxels, unpackivec3(AtlasCoords6))
    v111 = fetchVoxel(voxels, unpackivec3(AtlasCoords7))

    # Trilinear interpolation
    v00 = wp.lerp(v000, v001, frac.x)
    v01 = wp.lerp(v010, v011, frac.x)
    v10 = wp.lerp(v100, v101, frac.x)
    v11 = wp.lerp(v110, v111, frac.x)
    v0 = wp.lerp(v00, v01, frac.y)
    v1 = wp.lerp(v10, v11, frac.y)
    value = wp.lerp(v0, v1, frac.z)

    tsdf = value.w
    color = wp.vec3(value.x, value.y, value.z)
    return tsdf, color

@wp.func 
def accumulateAndStep(
    tsdf: wp.float32,
    color: wp.vec3,
    previous_tsdf: wp.float32,
    t: wp.float32, dt: wp.float32,
    density: wp.float32,
    TSDFInverseSlope: wp.float32,
    MIN_STEP_SIZE: wp.float32,
    MAX_STEP_SIZE: wp.float32,
    TransmittanceStep: wp.float32,
    Tpartial: wp.float32,
    Cpartial: wp.vec3):

    alpha = 1.0
    if previous_tsdf > tsdf:
        a, b = wp.exp(-tsdf * density), wp.exp(-previous_tsdf * density)
        alpha = (1.0 + b) / (1.0 + a)
    weight = (1.0 - alpha) * Tpartial
    NdotV = wp.clamp(2.0 * (previous_tsdf - tsdf) / dt * TSDFInverseSlope, 0.01, 1.0)

    dt = MAX_STEP_SIZE
    if Tpartial > TransmittanceStep:
        target_alpha = 1.0 - TransmittanceStep / Tpartial
        target_tsdf = -1.0 / density * wp.log((1.0 + wp.exp(-density * tsdf)) / target_alpha - 1.0)
        delta_tsdf =  tsdf - target_tsdf
        dt = delta_tsdf * TSDFInverseSlope * 2.0 / NdotV
        dt = wp.clamp(dt, MIN_STEP_SIZE, MAX_STEP_SIZE)

    t += dt
    Cpartial += color * weight
    Tpartial *= alpha
    previous_tsdf = tsdf
    return Cpartial, Tpartial, previous_tsdf, t, dt

@wp.kernel
def volumeRendering_kernel(
        K: wp.vec4,
        R: wp.mat33f,
        T: wp.vec3,
        LOD: wp.int32,
        projection_model: wp.int32,
        distortion: wp.vec4,
        undistort: wp.bool,
        volumeMinCorner: wp.vec3,
        voxel_size: wp.float32,
        voxels_per_side: wp.vec3i,
        min_transmittance: wp.float32,
        density: wp.float32,
        TSDFInverseSlope: wp.float32,
        MIN_STEP_SIZE: wp.float32,
        MAX_STEP_SIZE: wp.float32,
        TransmittanceStep: wp.float32,
        voxels: wp.array3d(dtype=wp.vec4h),
        occupancy_lvl0 : wp.array3d(dtype=wp.int32),
        occupancy_lvl1 : wp.array3d(dtype=wp.int32),
        compressedOccupancy_lvl0: wp.array3d(dtype=wp.uint64),
        compressedOccupancy_lvl1: wp.array3d(dtype=wp.uint64),
        compressedOccupancy_interpolation: wp.array3d(dtype=wp.uint64),
        neighbors1 : wp.array3d(dtype=wp.vec4i),
        neighbors2 : wp.array3d(dtype=wp.vec4i),
        image_out: wp.array2d(dtype=wp.vec4)):
    
    # We render the image in tiles of 8x8 pixels.
    height, width  = image_out.shape[0], image_out.shape[1]
    # Number of tiles along the width and height of the image
    tiles_height = (height + 7) / 8
    tiles_width = (width + 7) / 8

    # Uncoil the thread id into 2D tiled coordinates
    tid = wp.tid()
    u, v = (tid % 8), (tid / 8) % 8
    U, V = (tid / 64) % tiles_width, (tid / 64) / tiles_width

    # Image coordinates
    x, y = u + U*8, v + V*8

    if x >= width or y >= height:
        return
    
    scaled_xy = wp.vec2(wp.float32(x)+0.5, wp.float32(y)+0.5) * wp.float32(1 << LOD)
    NDC = toNDC(scaled_xy, projection_model, K, distortion, undistort)
    ray = wp.normalize(wp.transpose(R) @ wp.vec3(NDC.x, NDC.y, 1.0))
    camCenter = -wp.transpose(R) @ T

    start = toGridCoord(camCenter, volumeMinCorner, voxel_size)
    minCorner = wp.vec3(1.0)
    maxCorner = wp.vec3(voxels_per_side) - wp.vec3(1.0)

    intersect, tmin, tmax = rayVSbox(start, 1.0 / ray, minCorner, maxCorner)

    dt = wp.float32(MAX_STEP_SIZE)
    previous_tsdf = wp.float32(-1.0)
    Tpartial = wp.float32(1.0)
    Cpartial = wp.vec3(0.0)

    iterations_count, samples_count = wp.int32(0), wp.int32(0)

    if intersect:
        t = tmin
        while t < tmax:
            grid_pos = start + ray * t
            grid_pos_offset = grid_pos - wp.vec3(0.5)
            cell_coords = wp.vec3i(grid_pos_offset)

            should_sample, t_next, fineAtlasCoords = testOccupancy(start, ray, cell_coords, t, MIN_STEP_SIZE,
                        occupancy_lvl0, occupancy_lvl1, 
                        compressedOccupancy_lvl0, compressedOccupancy_lvl1, compressedOccupancy_interpolation)
            fract_coords = grid_pos_offset - wp.vec3(cell_coords)

            if should_sample:
                samples_count += 1
                tsdf, color = sampleVolume(fineAtlasCoords, cell_coords, fract_coords, voxels, neighbors1, neighbors2)
                Cpartial, Tpartial, previous_tsdf, t_next, dt = accumulateAndStep(tsdf, color, previous_tsdf, t, dt, 
                                                        density, TSDFInverseSlope, MIN_STEP_SIZE, MAX_STEP_SIZE, 
                                                        TransmittanceStep, Tpartial, Cpartial)
            
            # t += 0.5
            t = t_next
            iterations_count += 1

            if Tpartial <= min_transmittance:
                Tpartial = 0.0
                break

            if iterations_count > 4000:
                # Ouput some visual information showing something was wrong and 
                # that the number of iterations was too large
                wp.printf("Max iterations hit for pixel (%d, %d) !\n", x, y)
                Cpartial = wp.vec3(1.0) - Cpartial
                break
    
    image_out[y][x] = wp.vec4(Cpartial.x, Cpartial.y, Cpartial.z, Tpartial)

@wp.func
def getFineTileAtlasCoords(node_p: wp.vec3i,
        voxels_per_side: wp.vec3i,
        occupancy_lvl0 : wp.array3d(dtype=wp.int32),
        occupancy_lvl1 : wp.array3d(dtype=wp.int32)):
    k = -1
    bounds = wp.vec3i((voxels_per_side.x + 3)//4, 
                      (voxels_per_side.y + 3)//4, 
                      (voxels_per_side.z + 3)//4)
    
    if isWithinVolumeBounds(node_p, bounds):
        coarseAncestry = rshift(node_p, 2)
        fineAncestry = mod4(node_p)
        k = occupancy_lvl0[coarseAncestry.z][coarseAncestry.y][coarseAncestry.x]
        if k >= 0:
            c = unpackivec3(k) * 4 + fineAncestry
            k = occupancy_lvl1[c.z][c.y][c.x]
    return k

@wp.kernel
def computeTileNeighbors_kernel(        
    voxels_per_side: wp.vec3i,
    block_descriptors_lvl1: wp.array1d(dtype=wp.vec4i),
    occupancy_lvl0 : wp.array3d(dtype=wp.int32),
    occupancy_lvl1 : wp.array3d(dtype=wp.int32),
    neighbors1 : wp.array3d(dtype=wp.vec4i),
    neighbors2 : wp.array3d(dtype=wp.vec4i)):
    """
    Compute the 8 nearest neighbors for each voxel block.
    """

    tid = wp.tid()
    block_id = tid // 64

    block = block_descriptors_lvl1[block_id]
    if block.w != 1: # Check if the coarse block is allocated
        return
    
    local_coords = wp.vec3i(tid % 4, (tid // 4) % 4, (tid // 16) % 4)
    base_coords = wp.vec3i(block.x, block.y, block.z) * 4 + local_coords

    k0 = getFineTileAtlasCoords(base_coords + wp.vec3i(0,0,0), voxels_per_side, occupancy_lvl0, occupancy_lvl1)
    k1 = getFineTileAtlasCoords(base_coords + wp.vec3i(1,0,0), voxels_per_side, occupancy_lvl0, occupancy_lvl1)
    k2 = getFineTileAtlasCoords(base_coords + wp.vec3i(0,1,0), voxels_per_side, occupancy_lvl0, occupancy_lvl1)
    k3 = getFineTileAtlasCoords(base_coords + wp.vec3i(1,1,0), voxels_per_side, occupancy_lvl0, occupancy_lvl1)
    k4 = getFineTileAtlasCoords(base_coords + wp.vec3i(0,0,1), voxels_per_side, occupancy_lvl0, occupancy_lvl1)
    k5 = getFineTileAtlasCoords(base_coords + wp.vec3i(1,0,1), voxels_per_side, occupancy_lvl0, occupancy_lvl1)
    k6 = getFineTileAtlasCoords(base_coords + wp.vec3i(0,1,1), voxels_per_side, occupancy_lvl0, occupancy_lvl1)
    k7 = getFineTileAtlasCoords(base_coords + wp.vec3i(1,1,1), voxels_per_side, occupancy_lvl0, occupancy_lvl1)

    shape = neighbors1.shape[0]//4
    c = unlinearize(block_id, wp.vec3i(shape)) * 4 + local_coords
    neighbors1[c.z][c.y][c.x] = wp.vec4i(k0, k1, k2, k3)
    neighbors2[c.z][c.y][c.x] = wp.vec4i(k4, k5, k6, k7)

@wp.func
def applyCurve(x: wp.float32,
               curve: wp.array1d(dtype=wp.vec3),
               channel: wp.int32):
    CURVE_POINTS = 32
    p = wp.clamp(x * wp.float32(CURVE_POINTS-1), 0.0, wp.float32(CURVE_POINTS-1) - 0.001)
    index = wp.int32(p)
    f = p - wp.float32(index)
    y = curve[index][channel] * (1.0 - f) + curve[index+1][channel] * f
    return y

@wp.kernel
def colorCorrection_kernel(
    curve: wp.array1d(dtype=wp.vec3),
    image_out: wp.array2d(dtype=wp.vec4)):
    # We render the image in tiles of 8x8 pixels.
    height, width  = image_out.shape[0], image_out.shape[1]
    # Number of tiles along the width and height of the image
    tiles_height = (height + 7) / 8
    tiles_width = (width + 7) / 8

    # Uncoil the thread id into 2D tiled coordinates
    tid = wp.tid()
    u, v = (tid % 8), (tid / 8) % 8
    U, V = (tid / 64) % tiles_width, (tid / 64) / tiles_width

    # Image coordinates
    x, y = u + U*8, v + V*8

    if x >= width or y >= height:
        return
    
    pixel = image_out[y][x]
    pixel.x = applyCurve(pixel.x, curve, 0)
    pixel.y = applyCurve(pixel.y, curve, 1)
    pixel.z = applyCurve(pixel.z, curve, 2)
    image_out[y][x] = pixel