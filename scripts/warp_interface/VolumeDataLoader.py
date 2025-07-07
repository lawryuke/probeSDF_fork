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

"""
    This module provides a python interface to read the binary files
    written by the reconstruction algorithm (e.g. vol_0.zip).
    Example usage is shown in ExampleMain.py.

    Available functionalities include:
    - Direct access to the underlying data structures, SDF values, features, etc...
    - Mesh extraction with marching cubes, mesh exporting.
    - Computation of the normal vectors.
    - Computation of the spatial features.
    - Interpolation of the spherical harmonic probes.
    - Spherical harmonic basis evaluation.
    - Color prediction with the neural network.
    - Slicing of the volume along a user defined axis-aligned plane for convenient visualization.

    Because of the sparse structure, these operations are difficult to express with tensor-based pytorch operators.
    Instead, we implement them using warp (https://github.com/NVIDIA/warp), in python.
    The resulting functions (annotated with @wp.kernel) are compiled as GPU kernels
    during the first execution of the code, and cached afterwards. 
    Compilation typically takes several seconds for each kernel but reloading a previously compiled kernel is much quicker. 
    These should be equivalent to their cuda counterpart implemented in the main codebase, although slower 
    due to limitations of the warp framework. For instance, shared memory, textures / surfaces and warp-level intrinsics
    are currently not available in the warp framework.

"""

import struct
from typing import NamedTuple
from typing import Tuple, List
from zipfile import ZipFile
import numpy as np
from numpy.typing import NDArray
import torch
import warp as wp
import VolumeDataOps
from Convolution import convolveTSDF_kernel
from Normals import computeNormals_kernel
from Slice import volume_slice_kernel
from MarchingCubes import marchingCubes_kernel, makeMarchingCubesLUT
from SpatialFeatures import computeSpatialFeatures_kernel, sparseTriplanesToDenseTensor_kernel
from AngularFeatures import interpolateProbes_kernel, evalSHBasis_kernel, incidenceAngleEmbedding_kernel, sparseProbesToDenseTensor_kernel
from VertexColors import extractVertexColors_kernel
from VolumeRendering import computeTileNeighbors_kernel, volumeRendering_kernel, colorCorrection_kernel
import trimesh

#define GL_NEAREST 0x2600
#define GL_LINEAR 0x2601
#define GL_NEAREST_MIPMAP_NEAREST 0x2700
#define GL_LINEAR_MIPMAP_NEAREST 0x2701
#define GL_NEAREST_MIPMAP_LINEAR 0x2702
#define GL_LINEAR_MIPMAP_LINEAR 0x2703
#define GL_TEXTURE_MAG_FILTER 0x2800
#define GL_TEXTURE_MIN_FILTER 0x2801
#define GL_REPEAT 0x2901
#define GL_CLAMP_TO_EDGE 0x812F
#define GL_CLAMP_TO_BORDER 0x812D
#define GL_BYTE 0x1400
#define GL_UNSIGNED_BYTE 0x1401
#define GL_SHORT 0x1402
#define GL_UNSIGNED_SHORT 0x1403
#define GL_INT 0x1404
#define GL_UNSIGNED_INT 0x1405
#define GL_FLOAT 0x1406
#define GL_HALF_FLOAT 0x140B

DEVICE = "cuda"

class SceneParams(NamedTuple):
    """
    Set of parameters roughly corresponding to the scene_config.txt file taken as input for the reconstruction. 
    """
    beginID: int # first frame of the sequence (inclusive)
    endID: int # last frame of the sequence (inclusive)
    timestamp: int # current frame
    minCorner: Tuple[float, float, float] # world space coords of the min corner of the bounding box
    voxelSize: float # size of a voxel multiplied by 1000.
    extent: Tuple[float, float, float] # size of the bounding box in world space
    tsdfCutoff: float # cutoff for dynamic voxel allocation during training
    step_size: float # min step size for volume rendering, relative to the size of a voxel
    currentLOD: int # 0 is highest resolution, increasing values denote lower resolutions
    currentIteration: int # current training iteration when data was exported
    sigma: float # sigma value to convolve the TSDF
    limitMultiplier: float # dynamic voxel allocation parameter
    # Basically the s-parameter of NeuS for volume rendering, one value for each level of detail, up to 8 levels of detail.
    densities: Tuple[float, float, float, float, float, float, float, float] 
    # Rotation, translation and scale to be applied on the cameras to place them in the reference frame of the scene's bounding box
    SceneScale: float
    RotationEuler: Tuple[float, float, float]
    Translation : Tuple[float, float, float]
    ScaleMatrix : Tuple # Additional transform applied on the mesh at export time
    exposure: float #unused

class EncodingData(NamedTuple):
    """
    Other parameters more closely related to the appearance parameterization.
    """
    imagePyramidLevels : int # Number of levels of detail
    segmentationPyramidLevel : int # level of detail at which the foreground / background segmentation is computed. Only appplies if visual hull is computed.
    PROJECTION_MODEL : int # 1 is OpenCV, 2 is 4DViews
    MLP_SURFACE_FEATURES : int # Dimensionality of the spatial features, up to 12.
    MLP_ANGULAR_FEATURES : int # Dimensionality of the angular features, up to 12.
    ANGULAR_FEATURES_SH_ORDER : int # Square this to have the number of spherical harmonic coefficients

class BlockDescriptorLevel(NamedTuple):
    """
        Corresponds to one level in the sparse structure. 
        There are 3 such levels in total, regardless of the grid resolution.
        Let lvl be the level in the sparse structure (0, 1 or 2).
        lvl == 0 is the top one and lvl == 2 is the bottom one containing the voxels. 

        Here is a brief description of the main fields:
        
        - compressedOccupancy is an N x N x N array of uint64. 
        Each uint64 is summarizing the allocation states of a 4x4x4 block of voxels (if lvl==2) / children blocks (if lvl < 2), 
        where a bit set to 1 denotes an allocated voxel / child block. 

        - inoutFlags is an N x N x N array of uint64. 
        Each uint64 is summarizing the outside / inside states of a 4x4x4 block of voxels (if lvl==2) / children blocks (if lvl < 2), 
        where a bit set to 1 denotes a child block inside of the implicit surface. 
        A bit set to 0 denotes a child block outside of the implicit surface.
        These flags can be used to find out if a query point is inside or outside of the implicit surface, 
        even in regions far from the zero level set.
        The bit is set to 0 for allocated voxels so the sign of the TSDF should be tested to determine if they are inside or outside.

        - occupancy is a 4N x 4N x 4N array of int32. 
        compressedOccupancy and inoutFlags are compressed versions of what is encoded in occupancy.
        Each entry in this array is a pointer to a child block in the next level of the sparse structure. 
        Note that occupancy does not exist for lvl == 2 since it is the last one.
        However, compressedOccupancy and inoutFlags do exist for lvl == 2 and encode the status of the voxels themselves.

        Let p one of these pointers. A value of -1 is used for unallocated children blocks.
        A value of p >= 0 corresponds to an allocated child block, which is also consistent with what is encoded in compressedOccupancy.
        If p >= 0, the 32-bit pointer can be decoded to a 3D offset in the next level as follows:
            x = (p >>  0) & 1023
            y = (p >> 10) & 1023
            z = (p >> 20) & 1023
        The (x,y,z) values are packed in 3 groups of 10 bits inside of p.
        Refer to VolumeDataOps.py for detailed examples of lookups and queries in the sparse structure. 

        - blocks is an array of block descriptors, with each descriptor being 4 int32 values tightly packed as (x, y, z, status). 
        Note that blocks is empty for lvl == 0 since occupancy refers to a block in the next level.
        The status field is 1 if the block is allocated (i.e. currently in use).
        The coordinates of the lower corner of the block in the scene, expressed in voxel units is
        (x, y, z) * 16 if lvl == 1
        (x, y, z) *  4 if lvl == 2

        - free_blocks_array is an array of int32. It is a stack containing the indices of the unused blocks (those for which status != 1).
        Note that free_blocks_array is empty for lvl == 0 since occupancy refers to a block in the next level.
        
        - capacity is the number of blocks in blocks, which is also equal to len(free_blocks_array).

        - compressedOccupancyTextureSide is the side length of compressed occupancy, i.e. N in the description above.

    """
    compressedOccupancy: NDArray
    inoutFlags: NDArray
    occupancy: NDArray
    blocks: NDArray 
    free_blocks_array: NDArray
    capacity: int
    compressedOccupancyTextureSide: int 

class ByteBuff:
    """ A simple class to extract data from the binary zip files written by the reconstruction algorithm. """
    def __init__(self, bytes):
        self.bytes = bytes
        self.offset = 0

    def unpack(self, fmt):
        s = struct.calcsize(fmt)
        r = struct.unpack(fmt, self.bytes[self.offset : self.offset + s])
        self.offset += s
        return r
    
    def readBuffer(self, dtype):
        size, elementSize, flags, useCudaGL_interop = self.unpack('NNi?xxx')
        if self.offset % 16 != 0:
            n = 16 - (self.offset % 16)
            self.offset += n
        totalBytes = size * elementSize
        array = np.frombuffer(self.bytes[self.offset : self.offset + totalBytes], dtype=dtype)
        array = torch.tensor(array, requires_grad=False, device=DEVICE)
        self.offset += totalBytes
        return array
    
    def readTexture3D(self, dtype):
        width, height, depth, internalFormat, format, \
            type, useCudaGLinterop, minFilter, \
                magFilter, wrapMode, buff_size = self.unpack('iiiiii?xxxiiiq')
        if self.offset % 16 != 0:
            n = 16 - (self.offset % 16)
            self.offset += n
        array = np.frombuffer(self.bytes[self.offset : self.offset + buff_size], dtype=dtype)
        array = array.reshape((depth, height, width, -1))
        if array.shape[3] == 1:
            array = array.reshape((depth, height, width))
        array = torch.tensor(array, requires_grad=False, device=DEVICE)
        self.offset += buff_size
        return array

    @staticmethod
    def extract_zip(input_zip):
        input_zip=ZipFile(input_zip)
        return {name: input_zip.read(name) for name in input_zip.namelist()}

class VolumeData:
    """ 
    All of the data contained in a binary zip file written by the reconstruction algorithm is exposed here.

    The reconstruction algorithm packs most of the data in 3D textures for efficient lookups.
    Since the warp framework does not expose texture / surface primitives, we use 3D arrays instead.
    The memory layout is less cache friendly but we can keep the python re-implementation of the 
    lookup functions very close to the cuda ones.   

    Because a cuda texture only contains up to 4 channels, we split the features into "bands" of 4 channels.
    Up to 3 features bands are supported (i.e. 12-dimensional features) both for the spatial and angular features.
    For most cases, 4-dimensional features are sufficient and can be packed in a single rgba texture.

    All of the parameters (tsdf, features, normal vectors, mlp weights) are trained and stored with the float16 datatype.
    Trainable parameters (tsdf, features, mlp weights) also rely on a float32 copy during training so that small gradients do not underflow. 

    """
    scene_params: SceneParams
    encodingData: EncodingData
    levels: Tuple[BlockDescriptorLevel, BlockDescriptorLevel, BlockDescriptorLevel] # Sparse structure with 3 levels
    rawTSDF: NDArray # raw TSDF, before convolution
    tsdf: NDArray # TSDF after convolution
    normals: NDArray # Per voxel normal vector
    compressedOccupancyInterpolation: NDArray # bitfield with 1 if a voxel can be interpolated, 0 otherwise. Used during volume rendering.
    voxels_per_side: Tuple[int, int, int] # number of voxels along x, y and z
    voxelSize: float # size of a voxel

    spatial_feature_bands: int
    features: Tuple[NDArray, NDArray, NDArray] # Tri-planar features. Up to 3 feature bands, each band is an array of f16vec4

    angular_feature_bands: int
    angular_features: Tuple[NDArray, NDArray, NDArray] # Up to 3 feature bands, each band is an array of f16vec4
    packed_angular_features: Tuple[NDArray, NDArray, NDArray] # Same as above but packed in a 3D texture for interpolation

    # MLP weight matrices
    A: NDArray # 32 x 32
    B: NDArray # 32 x 32
    C: NDArray # 3 x 32

    NBCams: int # number of cameras for training
    color_correction_curves: List[NDArray] # RGB correction curves, [NBCams x 32 x 3], 32 points, 3 channels
    camera_latent_codes: List[NDArray]  # [NBCams x 64], replaces the last column of A and B.

    # The 8 nearest voxel blocks, for each voxel block, split in two groups of 4.
    neighbors1: NDArray 
    neighbors2: NDArray

    def __init__(self, path):
        bytes = ByteBuff.extract_zip(path)["vol.bin"]
        buff = ByteBuff(bytes)

        beginID, endID, timestamp = buff.unpack('iii')
        minCorner = buff.unpack('fff')
        voxelSize, = buff.unpack('f')
        extent = buff.unpack('fff')
        tsdfCutoff, step_size, currentLOD, currentIteration, sigma, limitMultiplier = buff.unpack('ffiiff')
        densities = buff.unpack('ffffffff')

        # SceneReferenceFrame
        SceneScale, = buff.unpack('f')
        RotationEuler = buff.unpack('fff')
        Translation = buff.unpack('fff')
        ScaleMatrix = (buff.unpack('ffff'),buff.unpack('ffff'),buff.unpack('ffff'),buff.unpack('ffff'))
        exposure, = buff.unpack('f')

        self.scene_params = SceneParams(beginID, endID, timestamp, minCorner, voxelSize, extent, tsdfCutoff,
                                   step_size, currentLOD, currentIteration, sigma, limitMultiplier, 
                                   densities, SceneScale, RotationEuler, Translation, 
                                   ScaleMatrix, exposure)
        
        self.encodingData = EncodingData(*buff.unpack('iiiiii'))

        makeCube = lambda b, s: b.reshape((s,s,s))

        levels = []
        for i in range(3):
            compressedOccupancy = buff.readBuffer(np.uint64)
            inoutFlags = buff.readBuffer(np.uint64)
            occupancy, blocks, free_blocks_array = None, None, None
            if i != 2:
                occupancy = buff.readTexture3D(np.int32)
            if i != 0:
                blocks = buff.readBuffer(np.int32)
                blocks = blocks.reshape((-1, 4))
                free_blocks_array = buff.readBuffer(np.int32)
            
            capacity, compressedOccupancyTextureSide = buff.unpack('ii')
            compressedOccupancy = makeCube(compressedOccupancy, compressedOccupancyTextureSide)
            inoutFlags = makeCube(inoutFlags, compressedOccupancyTextureSide)
            level = BlockDescriptorLevel(compressedOccupancy, inoutFlags, occupancy, blocks, free_blocks_array, capacity, compressedOccupancyTextureSide)
            levels.append(level)

        self.levels = tuple(levels)
        self.rawTSDF = buff.readTexture3D(dtype=np.half)
        self.compressedOccupancyInterpolation = buff.readBuffer(np.uint64)
        self.compressedOccupancyInterpolation = makeCube(self.compressedOccupancyInterpolation, self.levels[2].compressedOccupancyTextureSide)

        self.voxels_per_side = buff.unpack('iii')
        self.voxelSize, = buff.unpack('f')

        # Number of free blocks at each of the 3 levels
        free_blocks_count_buffer = buff.readBuffer(np.int32)
        free_blocks_count_vector = buff.unpack('iii')

        feature_bands = (self.encodingData.MLP_SURFACE_FEATURES + 3) // 4
        features = [buff.readBuffer(np.half).reshape((-1, 4)) for _ in range(feature_bands)]

        self.spatial_feature_bands = feature_bands
        self.features = tuple(features)

        feature_bands = (self.encodingData.MLP_ANGULAR_FEATURES + 3) // 4
        angular_features = [
            {"features16f" : buff.readBuffer(np.half).reshape((-1, 4)), 
             "packed_features16f" : buff.readTexture3D(np.half)}
              for _ in range(feature_bands)]
        
        self.angular_feature_bands = feature_bands
        self.angular_features = tuple([angular_features[i]["features16f"] for i in range(feature_bands)])
        self.packed_angular_features = tuple([angular_features[i]["packed_features16f"] for i in range(feature_bands)])

        # mix of several datatypes
        mlp_buffer = buff.readBuffer(np.float32)

        self.A = mlp_buffer[0:1024].reshape(32,32)
        self.B = mlp_buffer[1024:2048].reshape(32,32)
        self.C = mlp_buffer[2048:2048+3*32].reshape(3,32)

        color_correct_buffer = buff.readBuffer(np.float32)
        camera_latent_codes_buffer = buff.readBuffer(np.float32)

        self.NBCams = color_correct_buffer.shape[0] // (3 * 32 * 6)
        #  RGB curves with 32 points
        self.color_correction_curves = [
                color_correct_buffer[3 * 32 * 6 * i + 3*32 : 3 * 32 * 6 * i + 3*32 + 3*32].reshape((32,3))
                for i in range(self.NBCams) 
            ]
        
        self.camera_latent_codes = [
            camera_latent_codes_buffer[i * 4*64 + 0 : i * 4*64 + 64]
            for i in range(self.NBCams)
        ]

        # wp.config.print_launches = True
        # wp.config.verbose = False
        # wp.config.verbose_warnings = True

        print(f"Loaded volumetric data from {path}")
        print(f"Level 0: coarse occupancy grid: {self.levels[0].occupancy.shape}")
        print(f"Level 1: fine occupancy grid: {self.levels[1].occupancy.shape} | Allocated coarse blocks: {self.levels[1].capacity}")
        print(f"Level 2: voxel atlas: {self.rawTSDF.shape} | Allocated voxel blocks: {self.levels[2].capacity}")

        self.MarchingCubesLUT = None
        self.convolveTSDF()
        self.computeNormals()
        self.computeVoxelBlockNeighbors()

    def convolveTSDF(self):
        """ 
        Apply a 5x5x5 gaussian kernel on the raw TSDF to produce smoother version used for mesh extraction and volume rendering. 
        This function is automatically called by the constructor. 
        """
        self.tsdf = torch.zeros_like(self.rawTSDF)
        weights = self.getGaussianWeights()
        num_blocks = self.levels[2].capacity
        num_voxels = num_blocks * 64

        self.convolution_offsets = [[i, j, k] for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)]
        self.convolution_offsets = np.array(self.convolution_offsets, dtype=np.int32)
        self.convolution_offsets = torch.tensor(self.convolution_offsets, dtype=torch.int32, device=DEVICE, requires_grad=False)


        with wp.ScopedTimer("convolveTSDF_kernel", synchronize=True):
            wp.launch(kernel=convolveTSDF_kernel, dim=num_voxels, block_dim=64, 
                inputs=[
                    self.voxels_per_side, weights, 
                    self.levels[2].blocks, self.rawTSDF, self.tsdf,
                    self.levels[0].occupancy, self.levels[1].occupancy,
                    self.levels[2].compressedOccupancy,
                    self.convolution_offsets
                ], record_tape=False)
        
    def computeNormals(self):
        """
        Computes normal vectors with finite differences of the smoothed TSDF.
        A mix of centered / forward / backward differences are used so that voxels with missing neighbors still have a well-defined normal.
        This function is automatically called by the constructor. 
        """
        lvl = self.levels[2]
        num_blocks = lvl.capacity
        num_voxels = num_blocks * 64
        width, height, depth = self.tsdf.shape
        self.normals = torch.zeros((depth, width, height, 4), dtype=torch.float16, requires_grad=False, device=DEVICE)

        with wp.ScopedTimer("computeNormals_kernel", synchronize=True):
            wp.launch(kernel=computeNormals_kernel, dim=num_voxels, block_dim=64, 
                inputs=[
                    self.voxels_per_side, 
                    self.levels[2].blocks, self.tsdf, self.normals,
                    self.levels[0].occupancy, self.levels[1].occupancy,
                    self.levels[2].compressedOccupancy
                ], record_tape=False)
            
    def computeVoxelBlockNeighbors(self):
        """
        Pre-compute the 8 nearest neighbors for each voxel block.
        """
        width, height, depth = self.levels[1].occupancy.shape
        self.neighbors1 = torch.zeros((depth, width, height, 4), dtype=torch.int32, requires_grad=False, device=DEVICE)
        self.neighbors2 = torch.zeros((depth, width, height, 4), dtype=torch.int32, requires_grad=False, device=DEVICE)

        num_coarse_blocks = self.levels[1].capacity
        with wp.ScopedTimer("computeTileNeighbors_kernel", synchronize=True):
            wp.launch(kernel=computeTileNeighbors_kernel, dim=num_coarse_blocks * 64, block_dim=64,
                    inputs=[    
                        self.voxels_per_side,
                        self.levels[1].blocks,
                        self.levels[0].occupancy,
                        self.levels[1].occupancy,
                        self.neighbors1,
                        self.neighbors2
                    ], record_tape=False)

            
    def marchingCubes(self, expected_vertices=0, max_vertices = 20000000):
        """
            Applies the marching cube algorithm on the sparse grid.
            Only a list of vertices is returned. 
            Triangle faces can be constructed by taking the vertices by groups of 3. 
        """
        if self.MarchingCubesLUT is None:
            self.MarchingCubesLUT = makeMarchingCubesLUT()

        # make sure max_vertices > 0
        max_vertices = max(max_vertices, 1000) // 3 * 3
        # make sure expected_vertices <= max_vertices
        expected_vertices = max(min(expected_vertices, max_vertices), 0) // 3 * 3

        lvl = self.levels[2]
        num_blocks = lvl.capacity
        num_voxels = num_blocks * 64

        vertex_counter = torch.zeros(1, dtype=torch.int32, device="cuda")

        vertex_count = min(max(expected_vertices, 1000), max_vertices)
        vertices = torch.zeros(vertex_count * 4, dtype=torch.float32, device="cuda").reshape((-1, 4))

        transform = self.getSceneTransform()

        while True:
            
            with wp.ScopedTimer("marchingCubes_kernel", synchronize=True):
                wp.launch(kernel=marchingCubes_kernel, dim=num_voxels, block_dim=64, 
                    inputs=[
                        self.scene_params.minCorner,
                        self.voxelSize,
                        transform,
                        vertex_counter,
                        vertices,
                        self.voxels_per_side, 
                        self.levels[2].blocks, self.tsdf,
                        self.levels[0].occupancy, self.levels[1].occupancy,
                        self.levels[2].compressedOccupancy,
                        self.MarchingCubesLUT
                    ], record_tape=False)
                
            wp.synchronize_device() # Need to synchronize to read the number of vertices
            total_vertices = vertex_counter.item()

            if total_vertices > vertex_count and vertex_count < max_vertices:
                vertex_count = min(total_vertices, max_vertices)
                vertex_counter = torch.zeros(1, dtype=torch.int32, device="cuda")
                vertices = torch.zeros(vertex_count * 4, dtype=torch.float32, device="cuda").reshape((-1, 4))
                print(f"Expected vertices was too low ({expected_vertices} vs {total_vertices}), retrying with a larger buffer.")
            else:
                break

        total_vertices = vertex_counter.item()
        vertex_count = min(total_vertices, max_vertices)
        return vertices[:vertex_count,:] # slice the tensor to remove unused entries
    
    def saveMesh(self, vertices, path, vertex_colors=None):
        """
        Saves the mesh using trimesh. Duplicated vertices will be removed here.
        Per-vertex colors can be optionally supplied.
        """
        scaleMat = self.getScaleMatrix()
        scaleMat = torch.tensor(scaleMat, device=DEVICE, requires_grad=False)

        vertices = vertices @ scaleMat.T
        vertices = vertices[:, :3]
        vertices = vertices.cpu().numpy()

        if vertex_colors is not None:
            vertex_colors = vertex_colors * 255.0
            vertex_colors = vertex_colors.to(dtype=torch.uint8).cpu().numpy()

        faces = np.arange(vertices.shape[0]).reshape((-1, 3))

        print("Creating trimesh mesh instance...")
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=True)
        print("Exporting mesh to", path, "...")
        mesh.export(path, encoding='binary', include_attributes=True)
        # mesh.show()
        print("Done.")

    
    def take_slice(self, axis, slice_position, type="normal", custom_data=None):
        """
        Takes a planar slice of the volume, perpendicular to the given axis.
        axis: 0 for X, 1 for Y, 2 for Z
        slice_position: position of the slice, in [0, N-1] with N the number of voxels along the chosen axis.
        type: One of {"tsdf", "normal", "custom"}
        custom_data: An array with same dimensionality as the normal vectors tensor, with dtype==float16.
        returns tensor of size (W, H, 4) that can be interpreted as an image.
        """
        types = {"tsdf":0, "normal":1, "custom":2}
        type = types[type]
        
        W, H = [(self.voxels_per_side[1], self.voxels_per_side[2]),
         (self.voxels_per_side[0], self.voxels_per_side[2]),
         (self.voxels_per_side[0], self.voxels_per_side[1])][axis]

        num_tiles = ((W + 15) // 16) * ((H + 15) // 16)

        if custom_data is None:
            custom_data = self.normals

        out_image = torch.zeros((H, W, 4), dtype=torch.float32, device=DEVICE, requires_grad=False)

        wp.launch(kernel=volume_slice_kernel, dim=num_tiles*256, block_dim=256, 
            inputs=[
                self.voxels_per_side, 
                axis,
                slice_position,
                type,
                self.levels[2].blocks, self.tsdf, self.normals, custom_data,
                out_image,
                self.levels[0].occupancy, self.levels[1].occupancy,
                self.levels[2].compressedOccupancy,
                self.levels[0].inoutFlags,
                self.levels[1].inoutFlags,
                self.levels[2].inoutFlags
            ], record_tape=False)
        
        out_image = torch.clamp(out_image, 0.0, 1.0) * 255
        out_image = out_image.to(torch.uint8)
        return out_image

    def getGaussianWeights(self):
        sigma = self.scene_params.sigma
        w0 = np.exp(-0.5 * pow(0 / sigma, float(2.0)))
        w1 = np.exp(-0.5 * pow(1 / sigma, float(2.0)))
        w2 = np.exp(-0.5 * pow(2 / sigma, float(2.0)))

        eps = 1.0E-3
        w0 = eps if w0 < eps else w0
        w1 = eps if w1 < eps else w1
        w2 = eps if w2 < eps else w2

        normalization = 1.0 / (w0 + 2*w1 + 2*w2)
        w0 *= normalization
        w1 *= normalization
        w2 *= normalization

        return w0, w1, w2

   
    def computeSpatialFeatures(self):
        """
        Computes spatial features for each voxel by taking the outer product of the 3 feature planes stored in the mid-level tiles.
        """
        num_blocks = self.levels[2].capacity
        num_voxels = num_blocks * 64

        spatial_features = []

        width, height, depth = self.tsdf.shape
        with wp.ScopedTimer("computeSpatialFeatures_kernel", synchronize=True):
            for i in range(self.spatial_feature_bands):
                spatial_feature_band = torch.zeros((depth, width, height, 4), dtype=torch.float16, requires_grad=False, device=DEVICE)
                wp.launch(kernel=computeSpatialFeatures_kernel, dim=num_voxels, block_dim=64, 
                    inputs=[
                        self.voxels_per_side, 
                        self.levels[2].blocks, self.features[i], spatial_feature_band,
                        self.levels[0].occupancy, self.levels[1].occupancy,
                        self.levels[2].compressedOccupancy
                    ], record_tape=False)
                spatial_features.append(spatial_feature_band)
        
        return tuple(spatial_features) # return the feature bands as a tuple
    
    def interpolateProbes(self):
        """
        Interpolates the probes at the location of the voxels.
        """
        num_blocks = self.levels[2].capacity
        num_voxels = num_blocks * 64

        interpolated_sh_coeffs_bands = []

        sh_order = self.encodingData.ANGULAR_FEATURES_SH_ORDER
        sh_coeffs = sh_order * sh_order 
        width, height, depth = self.tsdf.shape
        with wp.ScopedTimer("interpolateProbes_kernel", synchronize=True):
            for i in range(self.angular_feature_bands):
                interpolated_sh_coeffs = torch.zeros((sh_coeffs, depth, width, height, 4), dtype=torch.float16, requires_grad=False, device=DEVICE)
                wp.launch(kernel=interpolateProbes_kernel, dim=num_voxels, block_dim=64, 
                    inputs=[
                        sh_coeffs,
                        self.voxels_per_side, 
                        self.levels[2].blocks, self.packed_angular_features[i], interpolated_sh_coeffs,
                        self.levels[0].occupancy, self.levels[1].occupancy,
                        self.levels[2].compressedOccupancy
                    ], record_tape=False)
                interpolated_sh_coeffs_bands.append(interpolated_sh_coeffs)
        
        return tuple(interpolated_sh_coeffs_bands)
    
    
    def evalSHBasis(self, interpolated_sh_coeffs, cameraPos: wp.vec3 = None):
        """
        Evaluate the SH basis, using the reflected vector or the normal vector.
        If cameraPos == None: use the normal vector
        Else: use the reflected vector
        """
        num_blocks = self.levels[2].capacity
        num_voxels = num_blocks * 64

        angular_feature_bands = []

        useNormalVec = cameraPos == None
        if useNormalVec:
            cameraPos = wp.vec3(0.0)

        sh_order = self.encodingData.ANGULAR_FEATURES_SH_ORDER
        sh_coeffs = sh_order * sh_order 
        width, height, depth = self.tsdf.shape
        with wp.ScopedTimer("evalSHBasis_kernel", synchronize=True):
            for i in range(self.angular_feature_bands):
                angular_features = torch.zeros((depth, width, height, 4), dtype=torch.float16, requires_grad=False, device=DEVICE)
                wp.launch(kernel=evalSHBasis_kernel, dim=num_voxels, block_dim=64, 
                    inputs=[
                        sh_coeffs, cameraPos, useNormalVec,
                        self.voxelSize, self.scene_params.minCorner, self.voxels_per_side, 
                        self.levels[2].blocks, interpolated_sh_coeffs[i], self.normals, 
                        angular_features,
                        self.levels[0].occupancy, self.levels[1].occupancy,
                        self.levels[2].compressedOccupancy
                    ], record_tape=False)
                angular_feature_bands.append(angular_features)
        
        print("Finished computing angular features.")
        return tuple(angular_feature_bands)
    
    def computeIncidenceAngleEmbedding(self, cameraPos: wp.vec3 = None):
        """
        Compute the positional encoding of the angle of incidence.
        If cameraPos is None, define the angle to be zero, 
        which is the same as disabling the Fresnel term.
        """
        num_blocks = self.levels[2].capacity
        num_voxels = num_blocks * 64

        useNormalVec = cameraPos == None
        if useNormalVec:
            cameraPos = wp.vec3(0.0)

        width, height, depth = self.tsdf.shape
        with wp.ScopedTimer("incidenceAngleEmbedding_kernel", synchronize=True):
            embedding_0 = torch.zeros((depth, width, height, 4), dtype=torch.float16, requires_grad=False, device=DEVICE)
            embedding_1 = torch.zeros((depth, width, height, 4), dtype=torch.float16, requires_grad=False, device=DEVICE)
            wp.launch(kernel=incidenceAngleEmbedding_kernel, dim=num_voxels, block_dim=64, 
                inputs=[
                    cameraPos, useNormalVec,
                    self.voxelSize, self.scene_params.minCorner, self.voxels_per_side, 
                    self.levels[2].blocks, self.normals, 
                    embedding_0, embedding_1,
                    self.levels[0].occupancy, self.levels[1].occupancy,
                    self.levels[2].compressedOccupancy
                ], record_tape=False)
    
        return (embedding_0, embedding_1)
    

    
    def predictColors(self, spatial_features, angular_features, incidenceAngleEmbedding,
                      latent_code_index = -1):
        """
        Applies the MLP on the given features to produce per-voxel colors.
        latent_code_index: set this value to use the latent code of that camera. 
        A value of -1 indicates that no latent codes should be used.
        """
        width, height, depth = self.tsdf.shape

        X = torch.zeros((depth, width, height, 32), dtype=torch.float16, requires_grad=False, device=DEVICE)
        for i in range(self.spatial_feature_bands):
            X[:,:,:, 4*i : 4*(i+1)] = spatial_features[i]
        for i in range(self.angular_feature_bands):
            X[:,:,:, 12 + 4*i : 12 + 4*(i+1)] = angular_features[i]

        X[:,:,:, 24 : 28] = incidenceAngleEmbedding[0]
        X[:,:,:, 28 : 32] = incidenceAngleEmbedding[1]

        X = X.reshape((-1, 32))

        A, B = self.A, self.B
        if latent_code_index >= 0:
            # Replace the last column of A and B with their respective latent codes
            a = self.camera_latent_codes[latent_code_index][:32]
            b = self.camera_latent_codes[latent_code_index][32:]
            A[:,31] = a
            B[:,31] = b
            
        A = A.to(dtype=torch.float16)
        B = B.to(dtype=torch.float16)

        # transform C to be [4 x 32] instead of [3 x 32], 
        # so that we can give the resulting tensor to the slice function
        C = torch.zeros((4, 32), dtype=torch.float32, requires_grad=False, device=DEVICE)
        C[:3,:] = self.C
        C = C.to(dtype=torch.float16)

        with wp.ScopedTimer("Color prediction MLP", synchronize=True):
            X = torch.relu(X @ A.T)
            X = torch.relu(X @ B.T)
            W = torch.sigmoid(X @ C.T)
        
        W = W.reshape((depth, width, height, 4))
        W[:,:,:,3] = self.tsdf

        return W

    def extractVertexColors(self, vertices, voxel_colors):
        """
        Extract per-vertex colors by interpolating the color field.
        """
        num_vertices = vertices.shape[0]
        vertex_colors = torch.zeros((num_vertices, 4), dtype=torch.float16, device=DEVICE)

        transform = np.linalg.inv(self.getSceneTransform())

        with wp.ScopedTimer("extractVertexColors_kernel", synchronize=True):
            wp.launch(kernel=extractVertexColors_kernel, dim=num_vertices, block_dim=256, 
                inputs=[
                    transform,
                    self.voxels_per_side, 
                    self.voxelSize, self.scene_params.minCorner, 
                    vertices, vertex_colors, voxel_colors,
                    self.levels[0].occupancy, self.levels[1].occupancy,
                    self.levels[2].compressedOccupancy
                ], record_tape=False)

        return vertex_colors
    

    def getDenseProbeTensor(self):
        """
        Converts the sparse SH probes to a dense representation.
        returns a tensor with shape (sh_coeffs, D+1, H+1, W+1, C) with C the dimensionality of the angular features.
        D, H, W correspond to the depth, height and width of the scene divided by 16 and rounded up.
        We add + 1 to the dimensions to account for interpolation (e.g. a 2x2x2 grid has 3x3x3 corners). 
        """

        width, height, depth = (self.voxels_per_side[0] + 15) // 16, (self.voxels_per_side[1] + 15) // 16, (self.voxels_per_side[2] + 15) // 16

        sh_order = self.encodingData.ANGULAR_FEATURES_SH_ORDER
        sh_coeffs = sh_order * sh_order 

        out_tensors = []
        num_coarse_blocks = self.levels[1].capacity

        with wp.ScopedTimer("sparseProbesToDenseTensor_kernel", synchronize=True):
            for i in range(self.angular_feature_bands):
                out_tensor = torch.zeros((sh_coeffs, depth+1, height+1, width+1, 4), dtype=torch.float16, requires_grad=False, device=DEVICE)
                wp.launch(kernel=sparseProbesToDenseTensor_kernel, dim=num_coarse_blocks*128, block_dim=128, 
                    inputs=[
                        sh_coeffs, 
                        self.levels[1].blocks,
                        self.packed_angular_features[i],
                        out_tensor
                    ], record_tape=False)
                out_tensors.append(out_tensor)

        out_tensors = torch.cat(out_tensors, 4)
        return out_tensors


    def getDenseTriPlaneTensor(self):
        """
        Converts the sparse tri-plane factorization to a dense representations.
        returns a tensor with shape (3, D, H, W, 16, 16, C) with C the dimensionality of the spatial features.
        D, H, W correspond to the depth, height and width of the scene divided by 16 and rounded up.
        See "getSpatialFeatureFromDenseTriplane()" to understand how to index this tensor.
        """
        width, height, depth = (self.voxels_per_side[0] + 15) // 16, (self.voxels_per_side[1] + 15) // 16, (self.voxels_per_side[2] + 15) // 16

        out_tensors = []
        num_coarse_blocks = self.levels[1].capacity

        with wp.ScopedTimer("sparseTriplanesToDenseTensor_kernel", synchronize=True):
            for i in range(self.spatial_feature_bands):
                # We have to merge some dimensions as one since Warp only supports up to 5d tensors.
                out_tensor = torch.zeros((3, depth*height*width, 256, 4), dtype=torch.float16, requires_grad=False, device=DEVICE)
                wp.launch(kernel=sparseTriplanesToDenseTensor_kernel, dim=num_coarse_blocks*256, block_dim=256, 
                    inputs=[
                        self.voxels_per_side, 
                        num_coarse_blocks,
                        self.levels[1].blocks,
                        self.features[i],
                        out_tensor
                    ], record_tape=False)
                out_tensor = out_tensor.reshape((3, depth, height, width, 16, 16, 4))
                out_tensors.append(out_tensor)

        out_tensors = torch.cat(out_tensors, 6)
        return out_tensors
    
    def getSpatialFeatureFromDenseTriplane(self, denseTriplane, coords: wp.vec3i):
        """
        This function shows how to index the dense tri-plane tensor.
        coords: a voxel coordinate in the [0, voxels_per_side[ interval.
        """
        coarse_coords = wp.vec3i(coords.x // 16, coords.y // 16, coords.z // 16)
        local_coords = wp.vec3i(coords.x % 16, coords.y % 16, coords.z % 16)

        # The planes are: yz | zx | xy
        f0 = denseTriplane[0][coarse_coords.z][coarse_coords.y][coarse_coords.x][local_coords.z][local_coords.y]
        f1 = denseTriplane[1][coarse_coords.z][coarse_coords.y][coarse_coords.x][local_coords.x][local_coords.z]
        f2 = denseTriplane[2][coarse_coords.z][coarse_coords.y][coarse_coords.x][local_coords.y][local_coords.x]

        # Component-wise multiplication of the features
        f = f0 * f1 * f2
        return f
    
    def eulerAngleXZY(self, t1, t2, t3):
        # copy/paste of the equivalent glm function
        c1 = np.cos(t1)
        s1 = np.sin(t1)
        c2 = np.cos(t2)
        s2 = np.sin(t2)
        c3 = np.cos(t3)
        s3 = np.sin(t3)
        res = np.zeros((4,4), dtype=np.float32)
        res[0][0] = c2 * c3
        res[0][1] = s1 * s3 + c1 * c3 * s2
        res[0][2] = c3 * s1 * s2 - c1 * s3
        res[0][3] = 0.0
        res[1][0] =-s2
        res[1][1] = c1 * c2
        res[1][2] = c2 * s1
        res[1][3] = 0.0
        res[2][0] = c2 * s3
        res[2][1] = c1 * s2 * s3 - c3 * s1
        res[2][2] = c1 * c3 + s1 * s2 *s3
        res[2][3] = 0.0
        res[3][0] = 0.0
        res[3][1] = 0.0
        res[3][2] = 0.0
        res[3][3] = 1.0
        return res.T # need to transpose since glm is column major.

    def getSceneRotation(self):
        r = self.scene_params.RotationEuler
        transform = self.eulerAngleXZY(np.radians(r[0]), np.radians(r[1]), np.radians(r[2]))
        return transform[:3,:3]
    
    def getSceneTranslation(self):
        return np.array(self.scene_params.Translation)
    
    def getSceneScale(self):
        return self.scene_params.SceneScale

    def getSceneTransform(self):
        """
        The return matrix transforms a point in the reference frame of the reconstruction volume 
        to the reference frame of the cameras' calibration. 
        """
        s = self.scene_params.SceneScale
        r = self.scene_params.RotationEuler
        t = self.scene_params.Translation
        transform = self.eulerAngleXZY(np.radians(r[0]), np.radians(r[1]), np.radians(r[2]))
        transform = transform * s
        transform[0][3] = t[0]
        transform[1][3] = t[1]
        transform[2][3] = t[2]
        transform[3][3] = 1.0
        return transform
    
    def convertCoordFromCalibToScene(self, x, y, z):
        """
        Convert a coordinate from the reference frame of the calibration data
        to the reference frame of the reconstruction volume.
        """
        transform = self.getSceneTransform()
        inv = np.linalg.inv(transform)
        res = inv @ np.array([x, y, z, 1.0]).T
        res = res.flatten()
        return res[0], res[1], res[2] 
    
    def getScaleMatrix(self):
        """ Returns the transform defined at export time (used for DTU). """
        return np.array(self.scene_params.ScaleMatrix, dtype=np.float32).T

    def volumeRendering(self,
        width, height,
        K: wp.vec4,
        R: wp.mat33f,
        T: wp.vec3,
        distortion: wp.vec4,
        voxels: NDArray,
        color_correction_camera=-1,
        LOD=0,
        undistort=True):
        """
        Renders an image by marching in the volume.
        K: Tuple (fx, fy, cx, cy)
        R: camera rotation matrix
        T: camera translation vector
        distortion: Tuple (k1, k2, 0, 0) if the distortion model is opencv, or (k1, k2, cx_dist, cy_dist) if the distortion model is 4dviews.
        voxels: per-voxel colors as predicted by the "predictColors" function. The 4th component contains the tsdf.
        color_correction_camera: Index the camera to be used for color correction.
        LOD: render an image at a lower resolution corresponding to the given LOD.
        """

        S2 = self.getSceneScale()
        T2 = self.getSceneTranslation()
        R2 = self.getSceneRotation()

        T = (T + R.dot(T2)) / S2
        R = R @ R2

        density = self.scene_params.densities[self.scene_params.currentLOD]
        MIN_STEP_SIZE = self.scene_params.step_size
        MAX_STEP_SIZE = 0.85
        TransmittanceStep = 0.2
        TSDFInverseSlope = 4.0
        min_transmittance = 1.0E-3

        width = width // int(2**LOD)
        height = height // int(2**LOD)

        num_pixel_tiles = ((width + 7) // 8) * ((height + 7) // 8)
        image_out = torch.zeros((height, width, 4), dtype=torch.float32, device=DEVICE, requires_grad=False)

        with wp.ScopedTimer("volumeRendering_kernel", synchronize=True):
            wp.launch(kernel=volumeRendering_kernel, dim=num_pixel_tiles * 64, block_dim=64, 
                inputs=[
                    K, R, T, LOD,
                    self.encodingData.PROJECTION_MODEL,
                    distortion,
                    undistort,
                    self.scene_params.minCorner,
                    self.voxelSize,
                    self.voxels_per_side,
                    min_transmittance,
                    density,
                    TSDFInverseSlope,
                    MIN_STEP_SIZE,
                    MAX_STEP_SIZE,
                    TransmittanceStep,
                    voxels,
                    self.levels[0].occupancy,
                    self.levels[1].occupancy,
                    self.levels[0].compressedOccupancy,
                    self.levels[1].compressedOccupancy,
                    self.compressedOccupancyInterpolation,
                    self.neighbors1,
                    self.neighbors2,
                    image_out
                    ], record_tape=False)
            
        if color_correction_camera >= 0:
            curve = self.color_correction_curves[color_correction_camera]

            with wp.ScopedTimer("colorCorrection_kernel", synchronize=True):
                wp.launch(kernel=colorCorrection_kernel, dim=num_pixel_tiles * 64, block_dim=64, 
                    inputs=[curve, image_out], record_tape=False)

        return image_out