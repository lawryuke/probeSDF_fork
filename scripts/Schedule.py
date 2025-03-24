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

import json
import numpy as np
import ctypes
from texttable import Texttable
import latextable

"""
    The reconstruction algorithm requires several inputs: 
    - An xml camera calibration file
    - An xml sequence file
    - A json schedule file 
    - A txt configuration file.

    - Camera calibration file:
        This xml file contains the intrinsic and extrinsic parameters of the cameras.
        Note: up to 512 cameras are supported.
        The format is the following:

        <CalibrationResult>
            # replace with the actual number of cameras, the last two fields are unused, keep them as it is here.
            <Information nbCamera="68" units="mm" up="+z"/> 
            # camera id, can start at zero or one. The width and height can be different for each camera.
            <Camera id="1" width="2048" height="2048"> 
                # 3x3 intrinsics matrix: built from fx, fy, cx, cy. Skew is not allowed.
                <K>fx 0.0 cx 0.0 fy cy 0.0 0.0 1.0</K> 
                # Distortion polynomial using the opencv model:
                # Only k1 and k2 are supported, the rest must be zero. Leave everything to zero if there is no distortion.
                <Distortion model="opencv" K1="0.0" K2="0.0" P1="0.0" P2="0.0" K3="0.0"/> 
                <R>1.0 0.0 0.0 0.0 1.0 0.0 0.0 0.0 1.0</R> # 3x3 rotation matrix
                <T>0.0 0.0 0.0</T> # Translation vector.
            </Camera>
            ...  # repeat for all the cameras
        </CalibrationResult>

        We use the opencv convention for the calibration, in which the 3x4 projection matrix is given by K @ [R T].
        The pixel coordinates (u, v) are given by (u, v, 1).T ~ K @ [R T] @ (x, y, z, 1).T
        ~ denotes equality up to a scale factor (the depth).
        
        (0, 0) is the top left corner. 
        (width, 0) is the top right corner.
        (0, height) is the bottom left corner.
        (width, height) is the bottom right corner.

        The center of the top left pixel is (0.5, 0.5).

    Sequence file:
        The xml sequence file contains information about the sequence of images to be reconstructed:
        the number of frames, the paths for the images and their masks, etc...

        The framerate field is not used but should be kept as it is, even for static reconstructions. 
        beginId and endId correspond to the numbers of the first and last frames (inclusive).
        The path and mask_path fields correspond to the file path to the images folder of the given camera.
        The image path of the i-th camera at frame t is "cameras[i].path + '/' + cameras[i].fileNameFormat.format(t)"
        The mask path of the i-th camera at frame t is "cameras[i].mask_path + '/' + cameras[i].maskFileNameFormat.format(t)"

        <Video>
        <Information nbCamera="68" fps="30" beginId="0" endId="100"/> 
        <Camera id="1" path="/path/to/rgb001" fileNameFormat="%03d.png" mask_path="/path/to/mask001" maskFileNameFormat="%03d.png"/>
        <Camera id="2" path="/path/to/rgb002" fileNameFormat="%03d.png" mask_path="/path/to/mask002" maskFileNameFormat="%03d.png"/>
        <Camera id="3" path="/path/to/rgb003" fileNameFormat="%03d.png" mask_path="/path/to/mask003" maskFileNameFormat="%03d.png"/>
        ... # repeat for all the cameras
        </Video>

        For a static reconstruction, set both beginId and endId to zero.
        All the images and masks can be grouped in their respective folders like so:

        <Video>
        <Information nbCamera="68" fps="30" beginId="0" endId="0"/> 
        <Camera id="1" path="/path/to/rgbs" fileNameFormat="000.png" mask_path="/path/to/masks" maskFileNameFormat="000.png"/>
        <Camera id="2" path="/path/to/rgbs" fileNameFormat="001.png" mask_path="/path/to/masks" maskFileNameFormat="001.png"/>
        <Camera id="3" path="/path/to/rgbs" fileNameFormat="002.png" mask_path="/path/to/masks" maskFileNameFormat="002.png"/>
        ... # repeat for all the cameras
        </Video>

        The path and mask_path variables can be relative to the folder containing the xml sequence file, or absolute.
        The mask_path and maskFileNameFormat can be omitted when using background images or when the input images have already been masked.

    The json schedule file:
        This file contains all the hyperparameters and their scheduling. 
        Refer to the documentation of the 'HyperParamsSchedule' class below for more information.

    The txt configuration file:
        This file contains information about the location of the schedule, calibration and sequence files.
        It also contains hyperparameters that are constant during the optimization (e.g. number of features)
        as well as the size and location of the reconstruction volume.
        An output folder "dest_path" must also be specified to write the results of the reconstruction.
        Refer to the documentation below for more information.

    Outputs:
        For each level of detail i (0 is the highest resolution, num_lods-1 is the lowest resolution):
            - The meshes will be optionally written to "dest_path/LODi/mesh_{t}.ply" in a binary ply format.
            - The volumetric data will be optionally written to "dest_path/LODi/vol_{t}.zip".
            - Volume renders of the scene will be optionally written to "dest_path/LODi/renders/cameras[k].fileNameFormat.format(t)". 
        In the above, t is the id of the frame and k is the k-th camera (only the cameras marked as test cameras will be selected to generate the renderings). 
        Volume renders are always written as pngs even if the input image is a jpeg.

    Refer to run_dtu.py, run_BlendedMVS.py and run_actorshq.py to learn how to generate calibration and sequence files from other dataformats.

"""


class SceneConfig:
    """
        Class encapsulating parameters that will stay fixed for a given sequence.
    """

    def __init__(self, num_lods, 
                 MLP_SURFACE_FEATURES, MLP_ANGULAR_FEATURES, ANGULAR_FEATURES_SH_ORDER,
                 VolumeMinCorner, VolumeExtents, VoxelSize, 
                 SceneRotation, SceneScale, SceneTranslation,
                 activeCameras, testCameras,
                 calib_file, dest_path, sequence_file, schedule_file,
                 UseBackgrounds, backgrounds_dir, SegmentationPyramidLevel,
                 SkipVisualHull, UseMasks, 
                 RemoveGround=False, GroundHeight=0.025, 
                 OptimizeColorCorrection=True,
                 OptimizePerCamLatentCode=False,
                 OptimizeWithinLightSpots=True,
                 EnvmapOptimizeEnvmap=False,
                 EnvmapDepthVoxels=32,
                 EnvmapSHOrder=4,
                 EnvmapFarPlane=20,
                 ExportMeshes=True,
                 ExportVolumetricData=True,
                 ExportRenders=False,
                 FrustumsLength=0.75,
                 BackgroundColor=(0,0,0,1),
                 IgnoreFresnelTerm=False,
                 TrainBackgroundShadowMaps=False
                 ):
        """

        Defines a set of parameters for the scene to be reconstructed.

        The cameras can be transformed by SceneRotation, SceneScale and SceneTranslation to better position the region of interest inside the reconstruction volume.
        The main reason for this transform is to center, scale and rotate the scene in such a way that it can easily be visualized.
        Note that the meshes will be exported in the original reference frame of the cameras (the transformations specified here are only used for visualization and training).
        The exported mesh can be transformed to another reference frame at export time by defining a rigid transform in the set_scale_mat() funtion of this class.
        The reconstruction code uses the opengl convention to display the cameras: +Y going up.

        The various file paths can be made relative to this scene config file.

        Important notes on the usage of masks and backgrounds:
            Neural surface reconstruction is typically supervised with binary image masks that define which
            part of the image contains the object of interest, and which part should be ignored (i.e. the background).
            Some approaches can deal with complete images by training a separate nerf to explain the background.
            This is not the case here so masks are required.
            One of the conclusion of our previous paper "Millimetric Humans" is that masks often impact the reconstruction negatively.
            They contain false positives (pixels incorrectly labeled as foreground) or false negatives (pixels incorrectly labeled as background).
            These segmentation errors perturb the silhouette which impacts the geometry.
            ProbeSDF and Millimetric Humans are sensitive to these errors since the voxels are very small.
            Other approaches like Voxurf are more robust since they use bigger voxels and are able to average the noise.
            This issue can be circumvented by using background images instead of masks (more on this below).
            The general rule is that it is important to have accurate inputs to achieve good reconstructions:
            - The cameras must be well-calibrated.
            - Motion blur and defocus blur should be minimized.
            - The masks should be as accurate as possible.
            - The cameras should be placed at similar distances from the surface.
            The reason for the last point is that ProbeSDF encodes all the voxels at the same resolution (at a given level of detail).
            Adding close-up views or far away images will lead to over-sampling or under-sampling of
            the voxel grid which is undesirable for performance and reconstruction quality reasons.
            Such a situation would be better addressed with a multi-resolution grid but we leave this for future works.
            Ideally, the voxels should project to an area slighty bigger than that of a pixel.
            Coarser levels of detail are supervised with images downscaled by a power of two,
            to preserve the size ratio between the voxels and the pixels.

        Using background images:
            The preferred inputs for our method are complete images paired with background images.
            Background images can easily be obtained in a multi-camera setup by recording one frame when nobody is in the room.
            In practice, a few frames can be averaged to remove sensor noise in the background image.
            The complete image must be nearly identical to the background image except for the pixels onto which the person appears.
            This way, the background and the foreground will be disentangled automatically by the differentiable rendering optimization.
            Any discrepancy between the images and the background images will be explained by the reconstruction.
            It is thus important that nothing else changes between the recording of the backgrounds and the filming of the person.
            In order to use backgrounds, set the "UseBackgrounds" option to true and specify a folder for the background images ("backgrounds_dir").
            The background images must be named "cam-{ID}.png" with ID the ID of the camera specified in the xml calibration file.
            A conservative segmentation of the images will be performed when background images are used, based on a threshold on pixel differences.
            The segmentation is applied at the level of detail specified by the "SegmentationPyramidLevel" option (use 1 or 2 for good results).
            This segmentation cannot be performed reliably if the person's clothes look similar to the background image, so masks should be provided in that case.

        Visual hull initialization:
            The volume can be initialized with a coarse visual hull (disable this by setting "SkipVisualHull" to true).
            This visual hull is obtained using the coarse segmentation computed from the background images.
            Do not use the visual hull initialization when you use masks since this will mess with the alpha channel.
            An ellipsoid is used otherwise to initialize the SDF.

        Using masks:
            If background images cannot be obtained (in the wild capture) or
            that they can't be trusted for segmentation (too similar to the foreground),
            then masks can be used to guide the reconstructions. Of course, "UseBackgrounds" must be set to false in this case.
            There are two possibilities:

            1. Pre-masked images.
                You remove the background yourself and replace it with a constant color (black or white for instance) in the input images.
                In this situation, set "UseMasks" to false and make sure that "BackgroundColor" corresponds to color of the constant background.
                For instance, set BackgroundColor=(1,1,1,1) for white and BackgroundColor=(0,0,0,1) for black.
                The supervision will be implicit (as with actual background images) and it works well in most cases.
                The constant color should be as different as possible from the colors of the input images for best results.

            2. Separate images and masks.
                You have a set of complete images and a set of binary masks (DTU and BlendedMVS for instance).
                Set "UseMasks" to true and define a path for the masks in the xml sequence file.
                Define BackgroundColor to be whatever you want so that it is different from the colors of the input images.
                When loading the data, the pixels for which the mask is zero (<128/255) will be replaced by the background color.
                Pixels for which the mask is one (>128/255) will be kept the same.

            In both cases, the background color will implicitly supervise the presence or absence of the object.
            The more different the background color, the better the supervision.

            Explicit supervision with masks:
                An explicit supervision is possible if the background color is too similar to the object,
                this is also useful to accelerate convergence during the first level of detail.
                This supervision will be computed from the alpha component of the inputs images.
                In situation 1 described above, the alpha component will be taken as it is from the images.
                In situation 2, the alpha component of the image will obtained from the first channel of the binary mask, after applying a 5x5 box blur on top of it.
                Two regularizations are available:
                - MaskReg : the transmittance should be zero in the mask and one outside. This is only effective in regions that are not fully opaque nor transparent.
                - MaskCarvingReg : The tsdf should be > 0 for all samples of a ray outside the mask. This helps to carve even if the transmittance in zero.
                Both of these regularizations tend to introduce artifacts so its best to disable them once the surface has converged a bit.

        Important notes on the envmap parameters:
            Optimizing an envmap is an experimental feature not fully implemented yet. 
            Do not attempt to use it.

        Choosing the number of levels of detail:
            The number of levels of detail should be chosen so that the general shape of the object can still be
            recovered at the coarsest resolution. Here are a few examples:
            DTU: 1600x1200 images, 5 LODs
            BlendedMVS: 768x576 images, 5 LODs
            MVMannequins: 2048x2048 images, 5 LODs
            ActorsHQ: 4088x2990 images, 7 LODs

        Number of features:
            Using 4 surface features (also called spatial features in the paper), 4 angular features and a spherical harmonic order of 4 (16 SH coefficients) is sufficient for most situations.
            You can experiment with more features ((8,8,4) configuration) once everything is set up properly to see if it improves the results.

        Per-camera corrections:
            Optimizing color correction curves is enabled by default since there are always slight variations in exposures between the cameras.
            Optimizing per camera latent codes is useful if more important variations occur (transient shadows or important exposure variations on DTU or BlendedMVS).
            The VolumetricRenderer can be used to inspect what the colors looks like when using the correction curves or latent codes of any camera.

        activeCameras and testCameras:
            These two lists of cameras specify a subset of the cameras given in the calibration file, for training and evaluation purposes.
            The mapping is based on their order of appearance in the calibration file, independently of their specified id.
            Active cameras have a bright red wireframe outline in the GUI, disabled cameras are darker.

        Units:
            The units for the reconstruction volume (VolumeMinCorner and VolumeExtents) and cameras translation (the translation vector in the calibration) are expected to be in meters
            whereas the size of the voxels (VoxelSize) is in millimeters.
            These units are indicative, the reconstruction code itself doesn't care about the units but they should be coherent.
            Just remember that there is a built in factor of 1/1000 on the voxel size.
            The voxel size is specified at the highest resolution (0th level of detail).

        Args:
            num_lods (int): number of levels of detail to use in the coarse-to-fine scheme. The images will be downscaled by a power of two to match the current level of detail of the voxel grid. Make sure that the number of levels of detail matches with the size of the images. For instance, 5 levels of detail with 2048^2 images means that the lowest resolution in the pyramid will be 128^2. Note that the images need not be square or a power of two and that each camera may have a different size.
            MLP_SURFACE_FEATURES (int): number of surface features to use, can be 4,8 or 12. Non-multiples of 4 are supported but are not recommended since the features are allocated by groups of 4. Must be > 0.
            MLP_ANGULAR_FEATURES (int): number of angular features to use, can be 4,8 or 12. Non-multiples of 4 are supported but are not recommended since the features are allocated by groups of 4. Must be > 0.
            ANGULAR_FEATURES_SH_ORDER (int) : A spherical harmonic (SH) basis is trained for each 16^3 voxel tile corner to account for the presence of reflections in the environment. An SH basis has N^2 coefficients with N being the order. Must be 1, 2, 3 or 4.
            VolumeMinCorner (vec3): Min corner of the reconstruction volume in meters. For instance (-2, -2, -2).
            VolumeExtents (vec3): Size of the reconstruction volume along each axis in meters. For instance (4, 4, 4).
            VoxelSize (float): Size of a voxel in millimeters.
                For instance 1.0, which gives a grid of resolution 2000^3 at the 0th level of detail (the final one) when using an extent of 4m for the reconstruction volume.
                You must take care to choose a voxel size such that the average projected area of a voxel roughly matches the size of a pixel.
                This will of course depend on the resolution and position of the cameras.
                Cameras undersampling the grid (i.e. too far away or voxels are too small) will lead to dot-like artifacts as well as poor convergence.
                Cameras oversampling the grid (i.e. too close or the voxels are too big) will lead to blurriness since the voxels will not be small enough to represent pixel-level details.
                The speed of the reconstruction will be suboptimal either way due to poor cache coherence or contention on global memory atomics.
            SceneRotation (vec3): Vector of Euler angles in degrees to rotate the cameras. The scene should be rotated so that the up vector aligns with the positive Y axis.
            SceneScale (float): Scaling factor to apply to the cameras. The scene should be scaled so that the reconstruction volume is neither too big nor too small, a good rule of thumb is that the volume extents should be in the interval > 1.0 and < 10.0.
            SceneTranslation (vec3): Translation vector to apply to the cameras. The scene should be translated so that the reconstruction volume is roughly centered.
            activeCameras (List[int]): A list of the cameras that will be used during training. Note that disabled cameras will be loaded and will participate in the computation of the visual hull. To entirely remove a camera, you should remove it from the xml calibration file instead.
            testCameras (List[int]): A list of the cameras that will be used for testing.
            calib_file (string): Path to the xml calibration file.
            dest_path (string): Path to the export folder
            sequence_file (string): Path to the xml sequence file summarizing the images' locations (and the masks locations, optionally).
            schedule_file (string): Path to the json schedule file.
            UseBackgrounds (bool): If True, background images will be loaded from the background directory.
            backgrounds_dir (string): Path to the directory containing the background images.
            SegmentationPyramidLevel (int): A conservative segmentation of the images will be performed when background images are used. The segmentation is based on a threshold on pixel differences applied at the given image level of detail.
            SkipVisualHull (bool): The volume is initialized from the visual hull of the segmented images. Disable this if you don't provide masks or backgrounds. In such case, the volume will be initialized with an ellipsoid centered in the reconstruction volume.
            UseMasks (bool): If True, mask images will be loaded from the mask directory specified in the xml sequence file.
            RemoveGround (bool, optional): The meshes will be cut at a given height before being exported as an attempt to remove the reconstructed shadows. Defaults to False.
            GroundHeight (float, optional): Height along the Y axis at which the meshes will be cut. The bottom part will be removed and the top part is kept. Note that the meshes will not necessarily be watertight after the cut. Defaults to 0.0.
            OptimizeColorCorrection (bool, optional): Per-camera and per-channel color correction curves will be optimized to account for variations in sensor exposure which is important for smooth and stable convergence. This however does not apply on synthetic data. Defaults to True.
            OptimizePerCamLatentCode (bool, optional): Train per-camera bias vectors in the color prediction MLP, useful if the scene contains non physical changes in appearance such as transient shadows.
            OptimizeWithinLightSpots (bool, optional): The location and size of the light spots visible in the images can be provided in the calibration file. If False, all rays falling within the areas of the light spots will be ignored. Defaults to True.
            EnvmapOptimizeEnvmap (bool, optional): True to optimize a set of 6 frustums encoding the environment around the main scene. This can be used as a workaround in case backgrounds and masks are not available, or are not of sufficient quality. The visual hull initialization must also be skipped. The scene bounding box need not be cubic. Each frustum will have a size ratio derived from the scene's bounding box.
            EnvmapDepthVoxels (int, optional): Number of voxels along the depth direction at the lowest level of detail.
            EnvmapSHOrder (int, optional): A spherical harmonic (SH) basis is trained for each 16^3 voxel tile corner to account for the presence of reflections in the environment. An SH basis has N^2 coefficients with N being the order. Note that this value is separate from the one used for the angular features of the main scene. Must be >=1 and <=4.
            EnvmapFarPlane (float, optional): Far plane, corresponds to the length of the envmap frustums. The near planes correspond to the scene's bounding box.
            ExportMeshes (bool, optional): Whether meshes should be exported. All levels of detail will be exported. Defaults to True.
            ExportVolumetricData (bool, optional): Whether the reconstructed volumetric data should be exported for later visualization and processing. All levels of detail will be exported. Defaults to True.
            ExportRenders (bool, optional): Images of the scene will be rendered and exported from the viewpoint of the test cameras. All levels of detail will be exported. Defaults to False.
            FrustumsLength (float, optional): Length of the rendered frustums (only used for visualization).
            BackgroundColor (List[float]): If no background images are available, the background color will be taken to be this value.
            IgnoreFresnelTerm (bool, optional): Disable the Fresnel term (the embedding of the angle of incidence given to the neural network)
            TrainBackgroundShadowMaps (bool, optional): Background image might slightly differ from foreground images due to shadows. This parameter can help account with this by training low-resolution darkening masks applied on top of the backgrounds. .
        """
        
        self.num_lods = num_lods
        self.MLP_SURFACE_FEATURES = MLP_SURFACE_FEATURES
        self.MLP_ANGULAR_FEATURES = MLP_ANGULAR_FEATURES
        self.ANGULAR_FEATURES_SH_ORDER = ANGULAR_FEATURES_SH_ORDER
        self.VolumeMinCorner = np.array(VolumeMinCorner, dtype=np.float32)
        self.VolumeExtents = np.array(VolumeExtents, dtype=np.float32)
        self.VoxelSize = VoxelSize
        self.SceneRotation = np.array(SceneRotation, dtype=np.float32)
        self.SceneTranslation = np.array(SceneTranslation, dtype=np.float32)
        self.SceneScale = SceneScale
        self.activeCameras = self.make_camera_bitfield(activeCameras)
        self.testCameras = self.make_camera_bitfield(testCameras)
        self.calib_file = calib_file
        self.dest_path = dest_path
        self.sequence_file = sequence_file
        self.schedule_file = schedule_file
        self.UseBackgrounds = UseBackgrounds
        self.backgrounds_dir = backgrounds_dir
        self.SegmentationPyramidLevel = SegmentationPyramidLevel
        self.UseMasks = UseMasks
        self.SkipVisualHull = SkipVisualHull
        self.RemoveGround = RemoveGround
        self.GroundHeight = GroundHeight
        self.OptimizeColorCorrection = OptimizeColorCorrection
        self.OptimizePerCamLatentCode = OptimizePerCamLatentCode
        self.OptimizeWithinLightSpots = OptimizeWithinLightSpots
        self.EnvmapOptimizeEnvmap = EnvmapOptimizeEnvmap
        self.EnvmapDepthVoxels = EnvmapDepthVoxels
        self.EnvmapSHOrder = EnvmapSHOrder
        self.EnvmapFarPlane = EnvmapFarPlane
        self.ExportMeshes = ExportMeshes
        self.ExportVolumetricData = ExportVolumetricData
        self.ExportRenders = ExportRenders
        self.FrustumsLength = FrustumsLength
        self.BackgroundColor = BackgroundColor
        self.IgnoreFresnelTerm = IgnoreFresnelTerm
        self.TrainBackgroundShadowMaps = TrainBackgroundShadowMaps
        self.scaleMat = np.eye(4)

    def specialize(self, calib_file, dest_path, sequence_file, backgrounds_dir, schedule_file):
        """ Define the paths to the other configuration files and optional background folder.
        dest_path is the path to the folder into which the meshes, volumetric data and renders will be exported.
        """
        self.calib_file = calib_file
        self.dest_path = dest_path
        self.sequence_file = sequence_file
        self.backgrounds_dir = backgrounds_dir
        self.schedule_file = schedule_file

    def make_camera_bitfield(self, cameras_idx):
        """ Converts a list of ints into a bitfield."""
        bitfield = [0 for _ in range(16)]
        for i in cameras_idx:
            bitfield[i // 32] |= 1 << (i % 32)
        for i in range(16):
            bitfield[i] = ctypes.c_int32(bitfield[i]).value
        return bitfield
    
    def set_scale_mat(self, mat):
        self.scaleMat = mat

    def write(self, path):
        self.write_path = path
        f = open(path, "w")

        f.write(f"DifferentialRendering#activeCameras0 ivec4 {self.activeCameras[0]} {self.activeCameras[1]} {self.activeCameras[2]} {self.activeCameras[3]}\n")
        f.write(f"DifferentialRendering#activeCameras1 ivec4 {self.activeCameras[4]} {self.activeCameras[5]} {self.activeCameras[6]} {self.activeCameras[7]}\n")
        f.write(f"DifferentialRendering#activeCameras2 ivec4 {self.activeCameras[8]} {self.activeCameras[9]} {self.activeCameras[10]} {self.activeCameras[11]}\n")
        f.write(f"DifferentialRendering#activeCameras3 ivec4 {self.activeCameras[12]} {self.activeCameras[13]} {self.activeCameras[14]} {self.activeCameras[15]}\n")

        f.write(f"DifferentialRendering#testCameras0 ivec4 {self.testCameras[0]} {self.testCameras[1]} {self.testCameras[2]} {self.testCameras[3]}\n")
        f.write(f"DifferentialRendering#testCameras1 ivec4 {self.testCameras[4]} {self.testCameras[5]} {self.testCameras[6]} {self.testCameras[7]}\n")
        f.write(f"DifferentialRendering#testCameras2 ivec4 {self.testCameras[8]} {self.testCameras[9]} {self.testCameras[10]} {self.testCameras[11]}\n")
        f.write(f"DifferentialRendering#testCameras3 ivec4 {self.testCameras[12]} {self.testCameras[13]} {self.testCameras[14]} {self.testCameras[15]}\n")

        f.write("ReconstructionVolume#VolumeExtent vec3 {} {} {}\n".format(*self.VolumeExtents))
        f.write("ReconstructionVolume#VolumeMinCorner vec3 {} {} {}\n".format(*self.VolumeMinCorner))
        f.write(f"ReconstructionVolume#VoxelSize float {self.VoxelSize}\n")
        f.write("SceneReferenceFrame#SceneRotation vec3 {} {} {}\n".format(*self.SceneRotation))
        f.write(f"SceneReferenceFrame#SceneScale float {self.SceneScale}\n")
        f.write("SceneReferenceFrame#SceneTranslation vec3 {} {} {}\n".format(*self.SceneTranslation))
        f.write(f"SceneReferenceFrame#FrustumsLength float {self.FrustumsLength}\n")

        f.write(f"SceneReferenceFrame#ScaleMatrixRow0 vec4 {self.scaleMat[0][0]} {self.scaleMat[0][1]} {self.scaleMat[0][2]} {self.scaleMat[0][3]}\n")
        f.write(f"SceneReferenceFrame#ScaleMatrixRow1 vec4 {self.scaleMat[1][0]} {self.scaleMat[1][1]} {self.scaleMat[1][2]} {self.scaleMat[1][3]}\n")
        f.write(f"SceneReferenceFrame#ScaleMatrixRow2 vec4 {self.scaleMat[2][0]} {self.scaleMat[2][1]} {self.scaleMat[2][2]} {self.scaleMat[2][3]}\n")
        f.write(f"SceneReferenceFrame#ScaleMatrixRow3 vec4 {self.scaleMat[3][0]} {self.scaleMat[3][1]} {self.scaleMat[3][2]} {self.scaleMat[3][3]}\n")

        f.write(f"Window#CalibrationFile string {self.calib_file}\n")
        f.write(f"Window#ExportDir string {self.dest_path}\n")
        f.write(f"Window#SequenceFile string {self.sequence_file}\n")
        f.write(f"Window#ScheduleFile string {self.schedule_file}\n")

        f.write(f"Window#UseBackgrounds bool {int(self.UseBackgrounds)}\n")
        f.write(f"Window#TrainBackgroundShadowMaps bool {int(self.TrainBackgroundShadowMaps)}\n")
        f.write(f"Window#BackgroundsDir string {self.backgrounds_dir}\n")
        f.write(f"Window#BackgroundColor vec4 {self.BackgroundColor[0]} {self.BackgroundColor[1]} {self.BackgroundColor[2]} {self.BackgroundColor[3]}\n")
        
        f.write(f"Window#imagePyramidLevels int {self.num_lods}\n")
        f.write(f"Window#segmentationPyramidLevel int {self.SegmentationPyramidLevel}\n")
        f.write(f"Window#MLP_SURFACE_FEATURES int {self.MLP_SURFACE_FEATURES}\n")
        f.write(f"Window#MLP_ANGULAR_FEATURES int {self.MLP_ANGULAR_FEATURES}\n")
        f.write(f"Window#ANGULAR_FEATURES_SH_ORDER int {self.ANGULAR_FEATURES_SH_ORDER}\n")
        
        f.write(f"Window#UseMasks bool {int(self.UseMasks)}\n")
        f.write(f"Window#SkipVisualHull bool {int(self.SkipVisualHull)}\n")
        f.write(f"ReconstructionVolume#RemoveGround bool {int(self.RemoveGround)}\n")
        f.write(f"ReconstructionVolume#GroundHeight float {self.GroundHeight}\n")

        f.write(f"DifferentialRendering#OptimizeColorCorrection bool {int(self.OptimizeColorCorrection)}\n")
        f.write(f"DifferentialRendering#OptimizePerCamLatentCode bool {int(self.OptimizePerCamLatentCode)}\n")
        f.write(f"DifferentialRendering#OptimizeWithinLightSpots bool {int(self.OptimizeWithinLightSpots)}\n")
        f.write(f"DifferentialRendering#IgnoreFresnelTerm bool {int(self.IgnoreFresnelTerm)}\n")
        

        f.write(f"Envmap#OptimizeEnvmap bool {int(self.EnvmapOptimizeEnvmap)}\n")
        f.write(f"Envmap#DepthVoxels int {self.EnvmapDepthVoxels}\n")
        f.write(f"Envmap#SHOrder int {self.EnvmapSHOrder}\n")
        f.write(f"Envmap#FarPlane float {self.EnvmapFarPlane}\n")

        f.write(f"Window#ExportMeshes bool {int(self.ExportMeshes)}\n")
        f.write(f"Window#ExportVolumetricData bool {int(self.ExportVolumetricData)}\n")
        f.write(f"Window#ExportRenders bool {int(self.ExportRenders)}\n")



        


class HyperParamsSchedule:
    """
        Class encapsulating parameters that can change throughout the optimization.
        The parameters can be modified for each level of detail. 
        Subsequent levels of detail will inherit the parameters defined in the earlier levels of detail, 
        unless new values are specified.
        The coarsest level of detail is the (N-1)st. The highest-resolution level of detail is the 0th one.
    """

    def __init__(self, num_lods,
                 LearningRate, Beta1, Beta2, 
                 MLPLearningRate, MLPbeta1, MLPbeta2,
                 PhotometricLossWeight, PhotometricLossEpsilon, EikonalReg, TSDFSmoothingReg, FeaturesLaplacianReg, 
                 ColorSmoothingReg, SmoothNormalReg, 
                 AngularFeaturesSpatialSmoothness, AngularFeaturesAngularSmoothness,
                 EnvmapSmoothness, EnvmapEikonal,
                 ColorCorrectSmoothnessReg, MaskReg, MaskCarvingReg, NonStickReg,
                 BinarizationReg2D, BinarizationReg3D,
                 batch_size, iterations, density, GaussianSigma=1.0, TSDFInverseSlope=4.0, 
                 MinStepSize=0.2, MaxStepSize=0.85, TransmittanceStep=0.1, 
                 AllocationLimit=2.0, OutsideMaskLossWeight=1.0):
        """
        
        Create sets of hyperparameters to use during the optimization.
        All floating-point values can alternatively be specified as a list of values (or 1D numpy array) 
        that will be linearly interpolated during the current level of detail based on the current iteration.

        Notes on PhotometricLossEpsilon:
            This parameter should be raised to avoid exploding photometric gradients on the silhouette if the background is black.
            This is particularly the case on the ActorsHQ dataset, on which the masks are not super accurate.
            A small epsilon value boosts the importance of darker colors compared to a regular l2 loss.
            This is problematic when a black background is combined with inaccurate masks: the inaccuracies on the silhouette will be amplified.
            In that case, you can just use a value of 1.0 for PhotometricLossEpsilon.

        

        Args:
            num_lods (int): Number of levels of details. This must match with the value used for the scene config file.
            LearningRate (float): Learning rate of the tsdf and of the spatial features.
            Beta1 (float): Adam's first momentum.
            Beta2 (float): Adam's second momentum.
            MLPLearningRate (float): Learning rate of the MLP weights, angular features and color correction curves parameters.
            MLPbeta1 (float): Adam's first momentum.
            MLPbeta2 (float): Adam's second momentum.
            PhotometricLossWeight (float): Weight given to the photometric loss.
            PhotometricLossEpsilon (float): Denominator in the photometric loss. Higher values for l2-like and lower value for l1-like behavior.
            EikonalReg (float): Weight of the Eikonal regularization that promotes an sdf-like behavior of the level set.
            TSDFSmoothingReg (float): Weight of the regularization on the tsdf's spatial smoothness.
            FeaturesLaplacianReg (float): Weight of the regularization on the features' spatial smoothness.
            ColorSmoothingReg (float): Weight of the regularization on the predicted colors' spatial smoothness. Smoothing the colors is skipped when a value of zero is used.
            SmoothNormalReg (float): Weight of the regularization on the normals' spatial smoothness.
            AngularFeaturesSpatialSmoothness (float): Spatial smoothness of the angular features
            AngularFeaturesAngularSmoothness (float): Max spherical harmonics order currently enabled. Must be 1,2,3 or 4. A value of 4 indicates that all 16 coefficients will be trained. A value of 1 indicates that only the base coefficient will be trained.
            EnvmapSmoothness (float) : Spatial smoothness of the voxels in the envmap
            EnvmapEikonal (float): Eikonal egularization for the envmap
            ColorCorrectSmoothnessReg (float): Weight of the regularization on the color correction curves' smoothness.
            MaskReg (float): Mask regularization: the transmittance should match one minus the alpha channel of the input images.
            MaskCarvingReg (float): The tsdf should be > 0 for all samples of a ray considered outside the mask.
            NonStickReg (float): Regularization to prevent the tsdf from sticking to the side walls of the reconstruction volume (the tsdf should be > 0 near the walls).
            BinarizationReg2D (float): Promotes the transmittance to be binary.
            BinarizationReg3D (float): Unused.
            batch_size (int): Number of cameras used per iteration. The relative strength of the photmetric loss and of the volume regularizations will be adjusted to take the batch size into account. The batch size cannot exceed 255 cameras.
            iterations (int): Number of training iterations per level of detail. The number of epochs can be computed as (iterations * batch_size / cameras).
            density (float): Controls the spread of the gaussian-like function used for volume rendering. High values denote a tighter footprint. A range of 10 to 40 is recommended.
            GaussianSigma (float, optional): The tsdf and the colors are convolved by a gaussian kernel in order to promote smoothness. A value in the range [.8, 1.2] should be used for best results. Note that small values of sigma will lead to a poorer regularization. Defaults to 1.0.
            TSDFInverseSlope (float, optional): Inverse slope of the tsdf used in the Eikonal regularization. Defaults to 4.0. The SDF is parametrized in voxel space rather than in world space so that the SDF remains in the interval [-1, +1] (approximately) at all levels of detail. An inverse slope of 4 means that is takes 4 voxels for the SDF to transition from 0 to 1.
            MinStepSize (float, optional): Min step size that can be taken during volume rendering, expressed as a voxel side length. Defaults to 0.1.
            MaxStepSize (float, optional): Max step size that can be taken during volume rendering, expressed as a voxel side length.. Defaults to 1.0.
            TransmittanceStep (float, optional): The ray marching step size is chosen such that the transmittance decreases by a given amount. Small values will lead to a denser sampling. Defaults to 0.2, which corresponds to 5 samples. The actual number of samples is larger since the step size is clamped by the min and max step sizes.
            AllocationLimit (float, optional): Determines the width of the band of allocated voxels around the zero level set. The density is also taken into account. A value of 1 means that voxels for which the SDF is greater than what is necessary for the transmittance to fall below 1.0E-3 will be culled. A larger value is needed in practise. The default value can be kept as is, assuming the Eikonal regularization is strong enough.
            OutsideMaskLossWeight (float, optional): Specific weight applied to rays outside the mask. If -1, the weight is 1-4x(1-x) where x is the alpha component. Defaults to 1 (equal weight inside and outside the mask).
        """

        self.values = set([
                "LearningRate",
                "Beta1",
                "Beta2",
                "MLPLearningRate",
                "MLPbeta1",
                "MLPbeta2",
                "PhotometricLossWeight",
                "PhotometricLossEpsilon",
                "EikonalReg",
                "TSDFSmoothingReg",
                "FeaturesLaplacianReg",
                "ColorSmoothingReg",
                "SmoothNormalReg",
                "AngularFeaturesSpatialSmoothness",
                "AngularFeaturesAngularSmoothness",
                "EnvmapSmoothness",
                "EnvmapEikonal",
                "ColorCorrectSmoothnessReg",
                "MaskReg",
                "MaskCarvingReg",
                "NonStickReg",
                "BinarizationReg2D",
                "BinarizationReg3D",
                "batch_size",
                "iterations",
                "density",
                "GaussianSigma",
                "TSDFInverseSlope",
                "MinStepSize",
                "MaxStepSize",
                "TransmittanceStep",
                "AllocationLimit",
                "OutsideMaskLossWeight"
                ])
        
        self.num_lods = num_lods
        self.schedules = [None] * num_lods
        self.addLOD(num_lods-1, 
                LearningRate = LearningRate,
                Beta1 = Beta1,
                Beta2 = Beta2,
                MLPLearningRate = MLPLearningRate,
                MLPbeta1 = MLPbeta1,
                MLPbeta2 = MLPbeta2,
                PhotometricLossWeight = PhotometricLossWeight,
                PhotometricLossEpsilon = PhotometricLossEpsilon,
                EikonalReg = EikonalReg,
                TSDFSmoothingReg = TSDFSmoothingReg,
                FeaturesLaplacianReg = FeaturesLaplacianReg,
                ColorSmoothingReg = ColorSmoothingReg,
                SmoothNormalReg = SmoothNormalReg,
                AngularFeaturesSpatialSmoothness = AngularFeaturesSpatialSmoothness,
                AngularFeaturesAngularSmoothness = AngularFeaturesAngularSmoothness,
                EnvmapSmoothness = EnvmapSmoothness,
                EnvmapEikonal = EnvmapEikonal,
                ColorCorrectSmoothnessReg = ColorCorrectSmoothnessReg,
                MaskReg = MaskReg,
                MaskCarvingReg = MaskCarvingReg,
                NonStickReg = NonStickReg,
                BinarizationReg2D = BinarizationReg2D,
                BinarizationReg3D = BinarizationReg3D,
                batch_size = batch_size,
                iterations = iterations,
                density = density,
                GaussianSigma = GaussianSigma,
                TSDFInverseSlope = TSDFInverseSlope,
                MinStepSize = MinStepSize,
                MaxStepSize = MaxStepSize,
                TransmittanceStep = TransmittanceStep,
                AllocationLimit = AllocationLimit,
                OutsideMaskLossWeight=OutsideMaskLossWeight)


    def addLOD(self, LOD, **parameters):
        """ Specify the hyperparameters for a new level of detail.
            Omitted hyperparameters will be inherited from previous levels of detail.
        """
        self.schedules[LOD] = parameters
        for k in parameters.keys():
            if k not in self.values:
                raise ValueError(k + " is not a valid parameter.")

    def write(self, path):
        d = dict()
        d["num_lods"] = self.num_lods
        for i in reversed(range(self.num_lods)):
            lod = self.schedules[i]
            if lod is None:
                print("LOD " + lod + " is not defined in the schedule, optimization will stop early")
            for k, v in lod.items():
                if k == "batch_size" or k == "iterations":
                    lod[k] = lod[k]
                else:
                    lod[k] = [round(float(f), 4) for f in np.array(v, dtype=np.float32).flatten()]
                    if len(lod[k]) == 1:
                        lod[k] = lod[k][0]

            d[f"LOD{i}"] = lod

        with open(path, 'w', encoding='utf-8') as f:
            json.dump(d, f, ensure_ascii=False, indent=4)

    def makeTable(self):
        """ Prints a table summarizing the main hyperparameters. """
        regs = {"Learning rate": "LearningRate",
                # "Adam b1": "Beta1",
                # "Adam b2": "Beta2",
                # "Photometric": "PhotometricLossWeight",
                "Eikonal": "EikonalReg",
                "SDF": "TSDFSmoothingReg",
                "Features" : "FeaturesLaplacianReg",
                "Colors": "ColorSmoothingReg",
                "Normals": "SmoothNormalReg",
                "Iterations": "iterations",
                "Density": "density"}

        table = Texttable(0)
        table.set_max_width(0)
        table.set_precision(3)
        table.set_cols_align(["c"] * (1+len(regs)))
        table.header(["LOD", *regs.keys()])
        for LOD in reversed(range(self.num_lods)):
            row = [str(LOD)]
            for k in regs:
                v = regs[k]
                u = LOD
                while v not in self.schedules[u]:
                    u = u + 1
                
                row.append(self.schedules[u][v])
            table.add_row(row)
        print(table.draw())

        print(latextable.draw_latex(table, caption="Main hyperparameters", 
                                drop_columns=[], position="htb", multicolumn_header=[("", 1), ("", 1), ("", 1), ("Smoothing", 4), ("", 1), ("", 1)]))

        print("_____________")


        consts = {
                "Photometric Loss": "PhotometricLossWeight",
                "Adam B1": "Beta1",
                "Adam B2": "Beta2",
                "Batch": "batch_size",
                "Gaussian Sigma": "GaussianSigma",
                "Min step": "MinStepSize",
                "Max step": "MaxStepSize"}
        
        table = Texttable(0)
        table.set_max_width(0)
        table.set_precision(3)
        table.set_cols_align(["c"] * len(consts))
        table.header(consts.keys())
        table.add_row([self.schedules[self.num_lods-1][consts[k]] for k in consts])


        print(table.draw())
        print(latextable.draw_latex(table, caption="Constant hyperparameters", 
                    drop_columns=[], position="htb", multicolumn_header=None))

        print("_____________")