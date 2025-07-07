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

import VolumeDataLoader
import cv2
import numpy as np
import torch
import os

dir = os.path.dirname(os.path.realpath(__file__))
input_path = dir + "/vol_0.zip"
output_path = dir + "/out/"

# Use this to predict colors based on the latent code of a given camera
# Set this value to -1 if the scene was trained without per-camera latent codes
latent_code_index=12 

os.makedirs(output_path, exist_ok=True)

# Read the binary data
data = VolumeDataLoader.VolumeData(input_path)

# Predict per-voxel colors
# All these operations are fused in a single cuda kernel in the main code base.
spatial_features = data.computeSpatialFeatures()
interpolated_sh_coeffs = data.interpolateProbes()
angular_features = data.evalSHBasis(interpolated_sh_coeffs, cameraPos=None)
embedding = data.computeIncidenceAngleEmbedding(cameraPos=None)
voxel_colors = data.predictColors(spatial_features, angular_features, embedding, latent_code_index=latent_code_index)

def renderViewpoint(voxel_colors):
    # fx, fy, cx, cy
    # K, R, T as written in the xml calibration file
    K = np.array([2892.329681003187, 2883.1747881742567, 823.205096540237, 619.0689717913765])
    R = np.array(
        [0.8979907531195801, -0.2933246275384574, 0.32798364317623346,
        0.12880769371164857, 0.8879781795084449, 0.4414785733844331, 
        -0.4207388564803775, -0.3541968599469699, 0.8351786629525989]).reshape((3,3))
    T = np.array([-0.30146868309223535, 0.013531951030110007, 3.2332069368832665])
    distortion = np.array([0,0,0,0]) # k1, k2, 0, 0

    image = data.volumeRendering(1600, 1200, K, R, T, distortion, voxel_colors, 
                                 color_correction_camera=latent_code_index, LOD=0)
    image = torch.clamp(image, 0.0, 1.0) * 255
    image = image.to(torch.uint8)
    image = image.cpu().numpy()
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) # RGB to BGR
    cv2.imwrite(output_path+"render.png", image)

renderViewpoint(voxel_colors)

# Extract a mesh and save it
vertices = data.marchingCubes()
vertex_colors = data.extractVertexColors(vertices, voxel_colors)
data.saveMesh(vertices, output_path+"mesh.ply", vertex_colors=vertex_colors)

# # Take a slice of the volume and save it as an image.
def exportSlice(custom_data, path):
    axis = 1 # Y axis
    out_image = data.take_slice(axis=axis, 
                                slice_position=data.voxels_per_side[axis] // 2, 
                                type="custom", custom_data=custom_data)
    cpu_img = out_image.cpu().numpy()
    cpu_img = cv2.transpose(cpu_img) # 90 degrees rotation
    cpu_img = cv2.cvtColor(cpu_img, cv2.COLOR_BGR2RGB) # RGB to BGR
    cv2.imwrite(path, cpu_img)


A = torch.abs(spatial_features[0])
A = A * 10.0 / (1.0 + A * 10.0)
exportSlice(A, path=output_path+"slice_spatial_features.png")

B = torch.abs(angular_features[0])
exportSlice(B, path=output_path+"slice_angular_features.png")

exportSlice(voxel_colors, path=output_path+"slice_voxel_colors.png")

exportSlice(data.normals * 0.5 + 0.5, path=output_path+"slice_normals.png")


# planeTensor = data.getDenseTriPlaneTensor()
# probeTensor = data.getDenseProbeTensor()