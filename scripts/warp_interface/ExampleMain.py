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
latent_code_index=14 

os.makedirs(output_path, exist_ok=True)

# Read the binary data
data = VolumeDataLoader.VolumeData(input_path)

# Predict per-voxel colors
spatial_features = data.computeSpatialFeatures()
interpolated_sh_coeffs = data.interpolateProbes()
angular_features = data.evalSHBasis(interpolated_sh_coeffs, cameraPos=None)
embedding = data.computeIncidenceAngleEmbedding(cameraPos=None)
voxel_colors = data.predictColors(spatial_features, angular_features, embedding, latent_code_index=latent_code_index)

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