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

import xml.etree.cElementTree as ET
from xml.dom import minidom
import json
import time
import os
import sys
import cv2
import shutil
from texttable import Texttable
import latextable
import numpy as np
import math
import argparse
import subprocess
import multiprocessing
import matplotlib.pyplot as plt
import trimesh
import copy
import colormap
from scipy.linalg import svd
from scipy.spatial.transform import Rotation as scipy_rot
from pysdf import SDF
from tqdm import tqdm
import open3d as o3d

from evalPSNR import computePSNRArrays
from Schedule import HyperParamsSchedule, SceneConfig
import undistort
import SimpleRenderer

script_path = os.path.abspath(os.path.dirname(__file__))

parser = argparse.ArgumentParser(
                    prog='Run MVMannequins.py',
                    description=
"""
This program runs the reconstruction algorithm and the evaluation code on the MVMannequin dataset.
Use --help or -h to print a description of the different options.
Options annotated with by a '[PREPROCESS]' are only meant to be used with 'MultiViewRaw' data.
Make sure to read this script for further instructions about running the baselines used for evaluation in the paper.

""",
                    epilog='', formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument('buildPath', type=str, help="Path to the build folder. Something like '/.../millimetrichumans/Release' ")
parser.add_argument('datasetPath', type=str, help="Path to the folder containing the ground truth mannequin scans.\nSomething like '/.../MVMannequinDataset/MultiViewPreProcessed' or '/.../MVMannequinDataset/MultiViewRaw' if you want to do the preprocessing with the --setup_images option.")
parser.add_argument('gtPath', type=str, help="Path to the folder containing the mannequin sequences.\nSomething like '/.../MVMannequinDataset/Scans'")


parser.add_argument('-setup_images', dest='setup_images', action='store_true', help='[PREPROCESS] Average and undistort the images as a preprocessing step and compute masked images.', default=False)

parser.add_argument('-run_ours', dest='run_ours', action='store_true', help="")
parser.add_argument('-run_ablations', dest='run_ablations', action='store_true', help="")
parser.add_argument('-run_additional_ablations', dest='run_additional_ablations', action='store_true', help="")
parser.add_argument('-run_ours_masked', dest='run_ours_masked', action='store_true', help="")
parser.add_argument('-run_neus2', dest='run_neus2', action='store_true', help="")

parser.add_argument('-run_colmap_sparse', dest='run_colmap_sparse', action='store_true', help="", default=False)
parser.add_argument('-run_colmap_dense', dest='run_colmap_dense', action='store_true', help="colmap's sparse reconstruction must have been run first", default=False)
parser.add_argument('-run_gaussian_splatting', dest='run_gaussian_splatting', action='store_true', help="colmap's sparse reconstruction must have been run first", default=False)
parser.add_argument('-run_2d_gaussian_splatting', dest='run_2d_gaussian_splatting', action='store_true', help="colmap's sparse reconstruction must have been run first", default=False)
parser.add_argument('-run_gaussian_opacity_fields', dest='run_gaussian_opacity_fields', action='store_true', help="colmap's sparse reconstruction must have been run first", default=False)

parser.add_argument('-eval_chamfer', dest='eval_chamfer', action='store_true', help="")
parser.add_argument('-create_psnr_eval_masks', dest='create_psnr_eval_masks', action='store_true', help="This will regenerate the evaluation masks before computing the psnr. All baselines and the chamfer eval must have been run before this.")
parser.add_argument('-eval_psnr', dest='eval_psnr', action='store_true', help="")

parser.add_argument('-eval_ours', dest='eval_ours', action='store_true', help="")
parser.add_argument('-eval_ours_ablations', dest='eval_ours_ablations', action='store_true', help="")
parser.add_argument('-eval_ours_additional_ablations', dest='eval_ours_additional_ablations', action='store_true', help="")
parser.add_argument('-eval_ours_lods', dest='eval_ours_lods', action='store_true', help="")
parser.add_argument('-eval_ours_masked', dest='eval_ours_masked', action='store_true', help="")

parser.add_argument('-eval_neus2', dest='eval_neus2', action='store_true', help="")
parser.add_argument('-eval_realitycapture', dest='eval_realitycapture', action='store_true', help="")

parser.add_argument('-eval_voxurf', dest='eval_voxurf', action='store_true', help="")

parser.add_argument('-eval_colmap', dest='eval_colmap', action='store_true', help="")
parser.add_argument('-eval_3dgs', dest='eval_3dgs', action='store_true', help="")
parser.add_argument('-eval_2dgs', dest='eval_2dgs', action='store_true', help="")
parser.add_argument('-eval_gaussian_opacity_fields', dest='eval_gaussian_opacity_fields', action='store_true', help="")


parser.add_argument('-gen_tables', dest='gen_tables', action='store_true', help="Generate tables. Eval must have been called on all methods.")

args = parser.parse_args()

# Tested with a worksation with 48 threads, 125GB RAM and an rtx a6000 with 48GB VRAM
# Adapt to your use case
EVAL_CHAMFER_THREADS = 14 # Don't go too high or it can run out of RAM
GEN_EVAL_MASKS_THREADS = 24 # ~2GB VRAM per thread
EVAL_IMAGE_METRICS_THREADS = 15 # ~3GB VRAM needed per thread)

HEATMAP_THRESHOLD = 15 # The heatmaps for the geometric errors will max out at this threshold (in mm)
GROUND_CUTOFF_THRESHOLD = 0.05 # Vertices near the ground are ignored (value in meters). The ground is slightly above zero in the calibration's reference frame.

####### Instructions for colmap
# Colmap's path or executable, needed to run colmap's sparse and dense reconstructions
# Note: the gaussian splatting baselines need colmap's sparse reconstructions.
# which means you need to use -run_colmap_sparse before you run the gaussian splatting baselines.
# you can also use -run_colmap_dense if you want to run the dense reconstructions.
colmap_exe = "colmap"

####### Instructions for NeuS2
# Copy the provided file "baselines/run_neus2_customized.py" into neus2's script directory (place it next to the run.py script)
# Then, replace by its path on your machine here:
run_neus2_script_path = os.path.expanduser("~/Bureau/NeuS2/scripts/run_neus2_customized.py")
# Next, you will be able to use -run_neus2.

####### Instructions for Voxurf
# Here is a fork "https://github.com/btoussai/Voxurf" containing a data loader and config files for our dataset.
# After installation, you will have to:
# 1) Change the path to your installation of the dataset in the config files configs/mvmannequins_e2e/coarse.py and configs/mvmannequins_e2e/fine.py
# 2) Run Voxurf's reconstruction with run_voxurf_mvmannequins.py
# 3) Change the following path to point to Voxurf's output folder:
voxurf_path = os.path.expanduser("~/Bureau/Voxurf/logs/mvmannequins/workdir")

####### Instructions for the gaussian splatting baselines
# Change to the path to your conda installation, needed to launch code from a subprocess' shell
conda_sh_path = os.path.expanduser("~/miniconda3/etc/profile.d/conda.sh")

####### Instructions for 3D Gaussian splatting
# Note: See the patch provided here "https://github.com/graphdeco-inria/gaussian-splatting/issues/144#issuecomment-1938504456"
# so that the principal point is taken into account.
# You can use this fork directly "https://github.com/btoussai/gaussian-splatting" if you do not want to apply the change yourself.
# Path to your installation of gaussian splatting:
gaussian_splatting_dir = os.path.expanduser("~/Bureau/gaussian-splatting/")
gaussian_splatting_conda_env = "gaussian_splatting" # Name of the conda env

####### Instructions for 2D Gaussian splatting
# Note: you can use the patch provided here "https://github.com/btoussai/2d-gaussian-splatting"
# so that the principal point is taken into account. There is also a moddification to extract the mesh within a given bounding box.
# Path to your installation of 2d gaussian splatting:
twoD_gs_dir = os.path.expanduser("~/Bureau/2d-gaussian-splatting/")
twoD_gs_conda_env = "surfel_splatting" # Name of the conda env


####### Instructions for gaussian opacity fields
# Note: you can use the patch provided here  "https://github.com/autonomousvision/gaussian-opacity-fields/pull/75#issue-2463728570"
# so that the principal point is taken into account.
# Path to your installation of gaussian opacity fields
gaussian_opacity_fields_dir = "~/Bureau/gaussian-opacity-fields/"
gaussian_opacity_fields_conda_env = "gof" # Name of the conda env




# We work with undistorted images since our distortion model is non-standard, 
# and most baselines don't handle distorted images anyway.
UNDISTORTED = True

# List of scenes. kinette is the female mannequin and kino is the male.
# In the general case, each scene is actually a temporal sequence of a moving person, hence the naming.
sequences = [
    # Female mannequin
    "kinette-cos-hx",
    "kinette-hx",
    "kinette-jea-hx",
    "kinette-opt1-hx",
    "kinette-opt2-hx",
    "kinette-opt3-hx",
    "kinette-sho-hx",
    "kinette-tig-hx",
    # Male mannequin
    "kino-cos-hx",
    "kino-hx",
    "kino-jea-hx",
    "kino-opt-hx",
    "kino-sho-hx",
    "kino-tig-hx"
]

#Number of iterations for neus2
neus2_iterations = 15000


build_folder = args.buildPath
dest_path = args.datasetPath + "/"

ablations = [
            (8,8,4), 
            (12,12,4), 
            (4,4,1), 
            (4,4,2), 
            (4,4,3)
            ]

# def transfer_files():
#     print("Transfering files...")
#     methods = ["ours", "voxurf", "neus2", "colmap", "gaussian_splatting", "2d_gaussian_splatting", "gaussian_opacity_fields"]
#     mesh_paths = ["/LOD0/", "/", "/mesh/", "/dense/", None, "/", "/"]
#     render_paths = ["/LOD0/renders/", "/renders/", "/renders/", None, "/train/ours_30000/renders/", "/train/ours_30000/renders/", "/train/ours_30000/test_preds_1/"]
#     for seq in sequences:
#         dst = "/home/btoussai/Bureau/datacube_scans_eval/results/scene_wise/"
#         os.makedirs(dst + seq, exist_ok=True)
#         shutil.copyfile(dest_path + seq + "/ImagesUndistorted" + "/cam-31.png", dst + seq + "/cam-31.png")
#         for method, mesh_path, render_path in zip(methods, mesh_paths, render_paths):
#             os.makedirs(dst + seq + "/" + method, exist_ok=True)
#             if mesh_path is not None:
#                 p = dest_path + seq + "/" + method + mesh_path
#                 shutil.copyfile(p + "gt_mesh_cmap.ply", dst + seq + "/" + method + "/gt_mesh_cmap.ply")
#                 shutil.copyfile(p + "test_mesh_cmap.ply", dst + seq + "/" + method + "/test_mesh_cmap.ply")
#             if render_path is not None:
#                 q = dest_path + seq + "/" + method + render_path
#                 shutil.copyfile(q + "cam-31.png", dst + seq + "/" + method + "/cam-31.png")
#     for method, mesh_path, render_path in zip(methods, mesh_paths, render_paths):
#         dst = "/home/btoussai/Bureau/datacube_scans_eval/results/method_wise/"
#         os.makedirs(dst + method, exist_ok=True)
#         if mesh_path is not None:
#             for seq in sequences:
#                 p = dest_path + seq + "/" + method + mesh_path
#                 shutil.copyfile(p + "gt_mesh_cmap.ply", dst + method + f"/gt_mesh_cmap_{seq}.ply")
#                 shutil.copyfile(p + "test_mesh_cmap.ply", dst + method + f"/test_mesh_cmap_{seq}.ply")
#     exit(0)
# 
# transfer_files()

def average_images(folder, dst):
    """ Average a sequence of images """
    images = []
    for file in os.listdir(folder):
        filename = os.fsdecode(file)
        filename = os.path.splitext(filename)[0]
        images.append(cv2.imread(folder + "/" + filename + ".png"))
    average = np.mean(np.array(images), axis=0)
    cv2.imwrite(dst, average)

def compute_all_averages(folder, dst):
    """ Average the per-camera image sequences """
    pool_args = []
    for file in os.listdir(folder):
        if file == "sequence.xml":
            continue
        camID = int(file[4:7])
        os.makedirs(folder + "/../" + dst, exist_ok = True)
        f = folder + "/" + file
        d = folder + "/../" + dst + "/cam-" + str(camID) + ".png"
        pool_args.append((f, d))
    pool = multiprocessing.Pool()
    pool.starmap(average_images, pool_args)

def undist_averages(srcFolder, dstFolder, calibFile):
    """ Undistort the averaged images (foreground or background) """
    calib = []
    tree = ET.parse(calibFile)
    root = tree.getroot()

    for c in root.findall("Camera"):
        d = c.find("Distortion")
        K = c.find("K").text.split(" ")
        fx, fy, cx, cy = float(K[0]), float(K[4]), float(K[2]), float(K[5])
        k1, k2, cx_dist, cy_dist = float(d.attrib["K1"]), float(d.attrib["K2"]), float(d.attrib["Cx"]), float(d.attrib["Cy"])
        calib.append((fx, fy, cx, cy, k1, k2, cx_dist, cy_dist))

    os.makedirs(dstFolder, exist_ok = True)
    args = []
    for file in os.listdir(srcFolder):
        camID = int(file[4:-4])
        srcPath = srcFolder + "/" + file
        dstPath = dstFolder + "/" + file
        args.append((srcPath, dstPath, calib[camID-1]))

    pool = multiprocessing.Pool()
    pool.map(undistort.undistImage, args)


def writeUndistortedCalib(src, dst):
    """ Write another version of the xml calibration file without the distortion polynomial """
    tree = ET.parse(src)
    root = tree.getroot()

    for c in root.findall("Camera"):
        id = int(c.attrib["id"])
        d = c.find("Distortion")
        d.attrib["K1"] = "0.0"
        d.attrib["K2"] = "0.0"
        K = np.array([float(f) for f in c.find("K").text.split(' ')]).reshape((3,3))
        R = np.array([float(f) for f in c.find("R").text.split(' ')]).reshape((3,3))
        T = np.array([float(f) for f in c.find("T").text.split(' ')]).reshape((3,1))
        P = np.eye(4)
        P[:3,:3] = K @ R
        P[:3,3] = (K @ R @ T)[:,0]

    xmlstr = minidom.parseString(ET.tostring(root)).toprettyxml()
    f = open(dst, "w")
    f.write(xmlstr)
    f.close()

def writeSequence(sequence_file, undistorted, masked):
    """ Write a sequence.xml file summarizing the image paths for all the cameras. """
    Video = ET.Element("Video")
    Information = ET.SubElement(Video, "Information")
    Information.set('nbCamera', str(68))
    Information.set('fps', str(30))
    Information.set('beginId', str(0))
    Information.set('endId', str(0))

    folder = "Images"
    if undistorted:
        folder = "ImagesUndistorted"
    if masked:
        folder = "MaskedImages"

    for i in range(0, 68):
        cameraNode = ET.SubElement(Video, "Camera")
        cameraNode.set("id", str(i+1))
        cameraNode.set("path", folder)
        cameraNode.set("fileNameFormat", "cam-{}.png".format(i+1))
        # cameraNode.set("mask_path", "Masks")
        # cameraNode.set("maskFileNameFormat", "cam-{}.png".format(i+1))

    xmlstr = minidom.parseString(ET.tostring(Video)).toprettyxml(indent="   ")
    f = open(sequence_file, "w")
    f.write(xmlstr)
    f.close()

def getNeus2Transform():
    """ Compute a 4x4 transform so that the mannequin is centered in neus2's reference frame """
    Gx = scipy_rot.from_euler('xyz', angles=(90, 0, 0), degrees=True).as_matrix()
    Gz = scipy_rot.from_euler('xyz', angles=(0, 0, 45), degrees=True).as_matrix()

    G4x4 = np.eye(4)
    G4x4[:3, :3] = (Gz @ Gx)
    G4x4[:3, 3] = (Gz @ Gx) @ np.array([.5, 1, .5])
    return G4x4

def writeNeus2Transforms(calibFile, dst):
    """ Write a transforms.json file for neus2 from the (undistorted) xml calibration file. 
        We use the masked images for neus2 since it does not converge when using the full images + the envmap checkbox
    """
    root = ET.parse(calibFile).getroot()
    G4x4 = getNeus2Transform()

    matrices = []
    for c in root.findall("Camera"):
        K = np.array([float(f) for f in c.find("K").text.split(' ')]).reshape((3,3))
        R = np.array([float(f) for f in c.find("R").text.split(' ')]).reshape((3,3))
        T = np.array([float(f) for f in c.find("T").text.split(' ')]).reshape((3,1))
        M = np.eye(4)
        M[:3,:3] = R
        M[:3, 3] = T.flatten()
        M = M @ G4x4
        M = np.linalg.inv(M)
        K4x4 = np.eye(4)
        K4x4[:3,:3] = K
        K4x4 = K4x4.tolist()
        M = M.tolist()
        matrices.append((K4x4, M))

    transforms = {"from_na": False,
                "w": 2048,
                "h": 2048,
                "aabb_scale": 1,
                "scale": 0.5,
                "offset": [0.5,0.5,0.5],
                "frames": [
                    {
                        "file_path": f"MaskedImages/cam-{i+1}.png",
                        "transform_matrix": matrices[i][1],
                        "intrinsic_matrix": matrices[i][0]
                    } for i in range(68)
                ]}
    
    f = open(dst, 'w', encoding='utf-8')
    json.dump(transforms, f, ensure_ascii=False, indent=4)

def maskImg(i, backgroundsFolder, imagesFolder, maskedImgFolder, masksFolder):
    """ Compute a mask and a masked image from the foreground and background images. 
        We use a simple threshold based on pixel-wise differences followed by a gaussian blur to smooth the decision.
    """
    kernel = np.ones((5,5), np.float32) / 25.0
    bg = np.float32(cv2.imread(backgroundsFolder + f"/cam-{i+1}.png"))
    fg = np.float32(cv2.imread(imagesFolder + f"/cam-{i+1}.png"))
    diffs = np.max(np.abs(bg - fg), axis=2)
    diffs =  np.float32(diffs > 15)
    diffs = cv2.filter2D(diffs, -1, kernel)
    diffs =  np.float32(diffs > 0.75)
    masked = np.uint8(fg * diffs[..., np.newaxis])
    masked = np.concatenate((masked, np.uint8(diffs*255)[..., np.newaxis]), axis=2)
    cv2.imwrite(maskedImgFolder + f"/cam-{i+1}.png", masked)
    cv2.imwrite(masksFolder + f"/cam-{i+1}.png", np.uint8(diffs*255)[..., np.newaxis])

def createMaskedImages(backgroundsFolder, imagesFolder, maskedImgFolder, masksFolder):
    """ Create masks and masked images for all the cameras """
    os.makedirs(maskedImgFolder, exist_ok = True)
    os.makedirs(masksFolder, exist_ok = True)
    args = [(i, backgroundsFolder, imagesFolder, maskedImgFolder, masksFolder) for i in range(68)]
    pool = multiprocessing.Pool()
    pool.starmap(maskImg, args)

def readCalib(calibFile):
    """ Read the xml calibration file (distortion is ignored) """
    calib = []
    tree = ET.parse(calibFile)
    root = tree.getroot()
    for c in root.findall("Camera"):
        id = int(c.attrib["id"])
        w = int(c.attrib["width"])
        h = int(c.attrib["height"])
        d = c.find("Distortion")
        K = np.array([float(f) for f in c.find("K").text.split(" ")]).reshape((3,3))
        R = np.array([float(f) for f in c.find("R").text.split(" ")]).reshape((3,3))
        T = np.array([float(f) for f in c.find("T").text.split(" ")]).reshape((3,1))
        calib.append((id, w, h, K, R, T))
    return calib

def trimMesh(src, dst, transform, minCorner, maxCorner):
    print("Trimming ", src, "...")
    inv = np.linalg.inv(transform)
    mesh = trimesh.load_mesh(src)
    mesh.vertices = (mesh.vertices @ transform[:3,:3].T + transform[:3, 3].reshape((3,1)).T)
    box = trimesh.creation.box(bounds=np.array([minCorner, maxCorner]))
    result = mesh.slice_plane(box.facets_origin, -box.facets_normal)
    result.vertices = (result.vertices @ inv[:3,:3].T + inv[:3, 3].reshape((3,1)).T)
    bin = trimesh.exchange.ply.export_ply(result, encoding='binary')
    output_file = open(dst, "wb+")
    output_file.write(bin)
    output_file.close()
    # result.show()

def evalChamfer(args):
    """ Compute the geometric metrics between the reference scan and the reconstructed mesh.
        An initial transform is applied on both meshes before computing a more precise alignment with trimesh's icp.
        The initial transform for the reference scan has been computed ahead of time using cloudcompare's icp to have a decent alignment right away.
        The vertices coordinates are expressed in meters after the initial transform is applied.
        We remove the vertices near the ground since the reconstructions tend to be noisy due to shadows (foreground/background inconsistences)
        or inconsistent masks (same reason).
        We compute point-to-mesh distances (and both ways), that are robust to the varying amount of vertices between the baselines.
        We save the metrics, the distances and the final transform, as well as accuracy and precision plots.
    """
    gtMeshPath, gtMeshTransform, testMeshPath, testMeshTransform, dstPath, sequence = args

    proc = multiprocessing.current_process()
    worker_id = 0 if len(proc._identity)==0 else proc._identity[0]
    progress_bar = tqdm(iterable=None, desc=f"Worker {worker_id}", position=worker_id, leave=False, total=16)

    # print("Loading gt mesh: {gtMeshPath}..")
    gt_mesh = trimesh.load_mesh(gtMeshPath)
    gt_mesh.vertices = (gt_mesh.vertices @ gtMeshTransform[:3,:3].T + gtMeshTransform[:3, 3].reshape((3,1)).T)
    gt_mesh = gt_mesh.slice_plane((0,0,GROUND_CUTOFF_THRESHOLD), (0,0,1))
    progress_bar.update()

    # print(f"Loading test mesh: {testMeshPath}..")
    test_mesh = trimesh.load_mesh(testMeshPath)
    test_mesh.vertices = (test_mesh.vertices @ testMeshTransform[:3,:3].T + testMeshTransform[:3, 3].reshape((3,1)).T)
    test_mesh = test_mesh.slice_plane((0,0,GROUND_CUTOFF_THRESHOLD), (0,0,1))
    progress_bar.update()

    # print("Computing largest connected component of test mesh...")
    test_mesh = sorted(test_mesh.split(only_watertight=False), key=lambda x : x.vertices.shape[0], reverse=True)[0]
    progress_bar.update()

    loss = o3d.pipelines.registration.TukeyLoss(k=1.0)
    p2l = o3d.pipelines.registration.TransformationEstimationPointToPlane(loss)
    source = o3d.geometry.PointCloud()
    source.points = o3d.utility.Vector3dVector(test_mesh.vertices)
    target = o3d.geometry.PointCloud()
    target.points = o3d.utility.Vector3dVector(gt_mesh.vertices)
    progress_bar.update()
    target.normals = o3d.utility.Vector3dVector(gt_mesh.vertex_normals)
    progress_bar.update()
    reg_p2l = o3d.pipelines.registration.registration_icp(source, target, max_correspondence_distance=0.025, estimation_method=p2l)
    progress_bar.update()

    m = np.linalg.inv(reg_p2l.transformation) # 4x4 transform

    progress_bar.update()
    gt_mesh.apply_transform(m)

    # print("Computing chamfer distances...")
    sdf_gt = SDF(gt_mesh.vertices, gt_mesh.faces)
    progress_bar.update()
    sdf_test = SDF(test_mesh.vertices, test_mesh.faces)
    progress_bar.update()

    dists0 = np.abs(sdf_test(gt_mesh.vertices))  # Completeness
    progress_bar.update()
    dists1 = np.abs(sdf_gt(test_mesh.vertices))  # Accuracy
    progress_bar.update()

    # Just a few values can be very high due to numerical errors, perhaps due to degenerate triangles.
    # We just clamp them.
    dists0[dists0 > 0.1] = 0.1
    dists1[dists1 > 0.1] = 0.1

    cd0 = float(np.mean(dists0))
    cd1 = float(np.mean(dists1))
    progress_bar.update()

    # print("Chamfer dist gt -> test:"+str(cd0))
    # print("Chamfer dist test -> gt:"+str(cd1))

    np.savetxt(dstPath + "cd0", np.array([cd0]))
    np.savetxt(dstPath + "cd1", np.array([cd1]))
    np.save(dstPath + "dists0", np.array([dists0]))
    np.save(dstPath + "dists1", np.array([dists1]))
    np.savetxt(dstPath + "transform", m @ gtMeshTransform)
    progress_bar.update()
    
    # Threshold for the heatmaps
    threshold = HEATMAP_THRESHOLD * 0.001 # Convert to meters

    c = colormap.Colormap()
    jet = c.cmap("jet")

    colors0 = jet(dists0 / threshold)
    gt_mesh.visual = trimesh.visual.color.ColorVisuals(mesh=gt_mesh, vertex_colors=np.uint8(colors0 * 255))
    gt_mesh.export(dstPath + 'gt_mesh_cmap.ply', encoding='binary')

    colors1 = jet(dists1 / threshold)
    test_mesh.visual = trimesh.visual.color.ColorVisuals(mesh=test_mesh, vertex_colors=np.uint8(colors1 * 255))
    test_mesh.export(dstPath + 'test_mesh_cmap.ply', encoding='binary')
    progress_bar.update()

    # We also plot the proportion y of points having an error less than x (in mm)
    # print("Creating error curves:")
    def makeCurve(dists, name, title):
        sortedDists = np.sort(dists)
        x = sortedDists[::10] * 1000
        y = np.arange(len(x)) / len(x)

        plt.clf()
        plt.plot(x, y, label=sequence)
        plt.legend()
        plt.xlim((0.0, 5.0))
        plt.ylim((0.0, 1.0))
        plt.xlabel("Euclidean distance (mm)")
        plt.ylabel("Proportion")
        plt.title("Error curves: " + title)
        plt.savefig(dstPath + name)
    
    makeCurve(dists0, 'gt_mesh_curve.pdf', 'gt to mesh')
    progress_bar.update()
    makeCurve(dists1, 'test_mesh_curve.pdf', 'mesh to gt')
    progress_bar.update()

def generateEvalMasks(gtMeshPath, avgTransform, calibFile, masksPath):
    """ We generate evaluation masks within which the image quality metrics will be computed. 
        To this end, we compute the average alignment transform of the two baselines having the lowest geometric error.
        We reproject the scan into the cameras using the transform and erode the projected silhouette by two pixels.
        The eroding step is important since the baselines using the masked images tend to be much less accurate near the borders of the silhouette,
        which would strongly favour the methods using complete images.
        Similarly to the geometric evaluation, we remove the vertices of the scan near the ground.
    """

    print(f"Loading gt mesh: {gtMeshPath}..")
    gt_mesh = trimesh.load_mesh(gtMeshPath)
    gt_mesh.vertices = (gt_mesh.vertices @ avgTransform[:3,:3].T + avgTransform[:3, 3].reshape((3,1)).T)
    gt_mesh = gt_mesh.slice_plane((0,0,GROUND_CUTOFF_THRESHOLD), (0,0,1))
    calib = readCalib(calibFile)

    # Create evaluation masks using the reprojection of the aligned gt mesh
    os.makedirs(masksPath, exist_ok=True)
    glMesh = SimpleRenderer.SimpleMesh(2048, 2048, gt_mesh.vertices, gt_mesh.faces)
    for i, c in enumerate(calib):
        id, w, h, K, R, T = c
        maskImg = glMesh.render(K, R, T, np.eye(4), (w,h))
        maskImg = (maskImg * 255).astype(np.uint8)
        kernel = np.ones((5, 5), np.uint8) 
        img_erosion = cv2.erode(maskImg, kernel, iterations=1) 
        cv2.imwrite(masksPath + f"cam-{id}.png", img_erosion)
    glMesh.delete()


def evalPSNR(args):
    rendersPath, gtImagesPath, evalMasksPath, dstPath = args
    NCams = 68
    psnrs = [0 for _ in range(NCams)]
    worker_id = multiprocessing.current_process()._identity[0]
    try:
        # print("Eval metrics for", rendersPath)
        for i in tqdm(range(NCams), desc=f"Worker {worker_id}", position=worker_id, leave=False):
            gtImg = cv2.imread(gtImagesPath + f"/cam-{i+1}.png")
            testImg = cv2.imread(rendersPath + f"/cam-{i+1}.png")
            maskImg = cv2.imread(evalMasksPath + f"/cam-{i+1}.png")
            if testImg.shape[:2] != gtImg.shape[:2]:
                testImg = cv2.resize(testImg, (gtImg.shape[1], gtImg.shape[0]))
            psnrs[i] = computePSNRArrays(gtImg, maskImg, testImg, rendersPath + f"/diff-{i+1}.png")

        np.savetxt(dstPath + "psnrs", np.array(psnrs))
    except Exception as e:
        print("Eval metrics error:", e, "while processing", rendersPath)

def do_setup_images():
    # We start by averaging the images taken by each camera to remove some of the sensor noise
    # We also undistort the images since the baselines don't handle distortion.

    for sequence in sequences:
        print(f"Preparing sequence {sequence}...")

        sequence_path = dest_path + sequence

        print("Averaging backgrounds...")
        compute_all_averages(sequence_path + "/FullBackgrounds", "Backgrounds")
        print("Averaging images...")
        compute_all_averages(sequence_path + "/FullImages", "Images")

        if UNDISTORTED:
            print("Undistorting backgrounds...")
            undist_averages(sequence_path + "/Backgrounds", sequence_path + "/BackgroundsUndistorted", sequence_path + "/calibration.xml")
            print("Undistorting images...")
            undist_averages(sequence_path + "/Images", sequence_path + "/ImagesUndistorted", sequence_path + "/calibration.xml")
            writeUndistortedCalib(sequence_path + "/calibration.xml", sequence_path + "/calibration_undistorted.xml")

        if UNDISTORTED:
            writeSequence(sequence_path + "/sequence_undistorted.xml", UNDISTORTED, False)
            createMaskedImages(
                sequence_path  + "/BackgroundsUndistorted", 
                sequence_path + "/ImagesUndistorted", 
                sequence_path + "/MaskedImages", 
                sequence_path + "/Masks")
        else:
            writeSequence(sequence_path + "/sequence.xml", UNDISTORTED, False)
            createMaskedImages(
                sequence_path  + "/Backgrounds", 
                sequence_path + "/Images", 
                sequence_path + "/MaskedImages", 
                sequence_path + "/Masks")
            
        writeSequence(sequence_path + "/sequence_masked.xml", UNDISTORTED, True)

if args.setup_images:
    do_setup_images()


if __name__ == '__main__':

    # We setup the hyperparameters of our method
    activeCameras = [i for i in range(68)] # All
    testCameras = [i for i in range(68)] # All
    MLP_SURFACE_FEATURES = 4
    MLP_ANGULAR_FEATURES = 4
    ANGULAR_FEATURES_SH_ORDER = 4
    NUM_LODS = 5
    VoxelSize = 2.0

    def getSchedule(lod):
        learning_rates = np.array([0.025, 0.01])
        mlp_learning_rates = np.array([0.01])
        regs_schedule = np.array([0.1, 0.05])
        ColorSmoothingReg = 0.0
        SmoothNormalReg = 0.0
        density=np.array([10, 15])
        
        if lod == 4:
            AngularFeaturesAngularSmoothness = 2.0
            iterations = 1500
        elif lod == 3:
            AngularFeaturesAngularSmoothness = 2.0
            iterations = 1500
        elif lod == 2:
            AngularFeaturesAngularSmoothness = 2.0
            iterations = 1500
        elif lod == 1:
            AngularFeaturesAngularSmoothness = 3.0
            iterations = 1500
        elif lod == 0:
            learning_rates = np.array([0.01, 0.001])
            mlp_learning_rates = np.array([0.01, 0.001])
            regs_schedule = np.array([0.025])
            ColorSmoothingReg = regs_schedule
            SmoothNormalReg = 0.25*regs_schedule
            AngularFeaturesAngularSmoothness = 4.0
            iterations = 1000

        S = dict(LearningRate=learning_rates, 
                MLPLearningRate=mlp_learning_rates,
                TSDFSmoothingReg=2.0*regs_schedule, 
                EikonalReg=0.5*regs_schedule, 
                FeaturesLaplacianReg=1.0*regs_schedule, 
                SmoothNormalReg=SmoothNormalReg, 
                ColorSmoothingReg=ColorSmoothingReg,
                AngularFeaturesSpatialSmoothness=4*regs_schedule,
                batch_size=4,
                iterations=iterations,
                density=density,
                AngularFeaturesAngularSmoothness=AngularFeaturesAngularSmoothness)
        return S


    schedule = HyperParamsSchedule(NUM_LODS,
                                Beta1=0.9,
                                Beta2=0.995,
                                MLPbeta1=0.9,
                                MLPbeta2=0.995,
                                PhotometricLossWeight=40.0,
                                PhotometricLossEpsilon=0.025,
                                **getSchedule(4),
                                EnvmapSmoothness=0.0,
                                EnvmapEikonal=0.0,
                                ColorCorrectSmoothnessReg=10.0,
                                MaskReg=0.0,
                                MaskCarvingReg=0.0,
                                NonStickReg=0.0,
                                BinarizationReg2D=0.0,
                                BinarizationReg3D=0.0,
                                GaussianSigma=0.8,
                                MinStepSize=0.2,
                                MaxStepSize=0.85,
                                AllocationLimit=2.0)


    schedule.addLOD(LOD=3, **getSchedule(3), ColorCorrectSmoothnessReg=4.0)
    schedule.addLOD(LOD=2, **getSchedule(2))
    schedule.addLOD(LOD=1, **getSchedule(1))
    schedule.addLOD(LOD=0, **getSchedule(0))

    config = SceneConfig(num_lods=NUM_LODS, 
                         MLP_SURFACE_FEATURES=MLP_SURFACE_FEATURES, 
                         MLP_ANGULAR_FEATURES=MLP_ANGULAR_FEATURES,
                         ANGULAR_FEATURES_SH_ORDER=ANGULAR_FEATURES_SH_ORDER,
                            VolumeMinCorner=(-2.0, -0.25, -2.0), VolumeExtents=(5, 2.5, 5), VoxelSize=VoxelSize, 
                            SceneRotation=(90, 45, 0), SceneScale=1.0, SceneTranslation=(0,0,0),
                            activeCameras=activeCameras, testCameras=testCameras,
                            calib_file=None, dest_path=None, sequence_file=None, schedule_file=None,
                            UseBackgrounds=True, backgrounds_dir=None, SegmentationPyramidLevel=1,
                            SkipVisualHull=False, UseMasks=False, 
                            RemoveGround=True, GroundHeight=0.035, 
                            OptimizeColorCorrection=True,
                            OptimizeWithinLightSpots=True,
                            ExportMeshes=True,
                            ExportVolumetricData=True,
                            ExportRenders=True)

    schedule.makeTable()

    config_no_bg = copy.deepcopy(config)
    schedule_no_bg = copy.deepcopy(schedule)


    config_no_bg.UseBackgrounds = False
    config_no_bg.BackgroundColor = (0,0,0,1)
    schedule_no_bg.schedules[NUM_LODS-1]["MaskCarvingReg"] = 0.0025

    ############  Running the baselines + ablations ####################

    for sequence in sequences:
        print(f"Processing sequence {sequence}...")
        sequence_path = dest_path + sequence

        if UNDISTORTED:
            calib_file = "calibration_undistorted.xml"
            backgrounds_dir = "BackgroundsUndistorted"
            images_dir = "ImagesUndistorted"
            sequence_file = "sequence_undistorted.xml"
            scene_config_file = "scene_config_undistorted.txt"
            writeSequence(sequence_path + "/sequence_undistorted.xml", UNDISTORTED, False)
        else:
            calib_file = "calibration.xml"
            backgrounds_dir = "Backgrounds"
            images_dir = "Images"
            sequence_file = "sequence.xml"
            scene_config_file = "scene_config.txt"
            writeSequence(sequence_path + "/sequence.xml", UNDISTORTED, False)

        writeSequence(sequence_path + "/sequence_masked.xml", UNDISTORTED, True)

        config.MLP_SURFACE_FEATURES, config.MLP_ANGULAR_FEATURES, config.ANGULAR_FEATURES_SH_ORDER = (MLP_SURFACE_FEATURES, MLP_ANGULAR_FEATURES, ANGULAR_FEATURES_SH_ORDER)
        config.specialize(calib_file=calib_file, 
                            dest_path=sequence_path + "/ours", 
                            sequence_file=sequence_file, 
                            backgrounds_dir=backgrounds_dir,
                            schedule_file="schedule.json")
        config.write(sequence_path + "/" + scene_config_file)
        schedule.write(sequence_path + "/schedule.json")
        if args.run_ours:
            proc = subprocess.run([f"{build_folder}/Headless", config.write_path, str(0), str(0)], cwd = script_path + "/../") 

        config_no_bg.specialize(calib_file=calib_file, 
                                dest_path=sequence_path + "/ours_masked", 
                                sequence_file="sequence_masked.xml", 
                                backgrounds_dir=None,
                                schedule_file="schedule_masked.json")
        config_no_bg.write(sequence_path + "/scene_config_masked.txt")
        schedule_no_bg.write(sequence_path + "/schedule_masked.json")
        if args.run_ours_masked:
            proc = subprocess.run([f"{build_folder}/Headless", config_no_bg.write_path, str(0), str(0)], cwd = script_path + "/../") 

        if args.run_ablations:
            for a,b,c in ablations:
                config.MLP_SURFACE_FEATURES, config.MLP_ANGULAR_FEATURES, config.ANGULAR_FEATURES_SH_ORDER = (a,b,c)
                config.specialize(calib_file=calib_file, 
                            dest_path=sequence_path + "/ours_{a},{b},{c}", 
                            sequence_file=sequence_file, 
                            backgrounds_dir=backgrounds_dir,
                            schedule_file="schedule.json")
                config.write(sequence_path + f"/sceneconfig_{a},{b},{c}.txt")
                start = time.time()
                proc = subprocess.run([f"{build_folder}/Headless", config.write_path, str(0), str(0)], cwd = script_path + "/../") 
                elapsed = (time.time() - start)
                print("Total elpased time:", elapsed)
                np.savetxt(config.dest_path + "/time.txt", np.array([elapsed]))


        if args.run_additional_ablations:
            config.MLP_SURFACE_FEATURES, config.MLP_ANGULAR_FEATURES, config.ANGULAR_FEATURES_SH_ORDER = (MLP_SURFACE_FEATURES, MLP_ANGULAR_FEATURES, ANGULAR_FEATURES_SH_ORDER)
            
            config.specialize(calib_file=calib_file, 
                            dest_path=sequence_path + "/ours_no_probes_smoothing", 
                            sequence_file=sequence_file, 
                            backgrounds_dir=backgrounds_dir,
                            schedule_file="schedule_no_probes_smoothing.json")
            config.write(sequence_path + f"/sceneconfig_no_probes_smoothing.txt")

            s = copy.deepcopy(schedule)
            for i in range(NUM_LODS):
                s.schedules[i]["AngularFeaturesSpatialSmoothness"] = 0
            s.write(sequence_path + "/schedule_no_probes_smoothing.json")
            proc = subprocess.run([f"{build_folder}/Headless", config.write_path, str(0), str(0)], cwd = script_path + "/../") 

            config.specialize(calib_file=calib_file, 
                dest_path=sequence_path + "/ours_no_fresnel", 
                sequence_file=sequence_file, 
                backgrounds_dir=backgrounds_dir,
                schedule_file="schedule.json")
            config.IgnoreFresnelTerm = True
            config.write(sequence_path + f"/sceneconfig_no_fresnel.txt")
            config.IgnoreFresnelTerm = False
            proc = subprocess.run([f"{build_folder}/Headless", config.write_path, str(0), str(0)], cwd = script_path + "/../") 



        if args.run_neus2:
            writeNeus2Transforms(sequence_path + "/calibration.xml", sequence_path + "/transforms.json")
            proc = subprocess.run(
                [
                    sys.executable,
                    run_neus2_script_path,
                    "--name",
                    "neus2",
                    "--output_path",
                    sequence_path + "/neus2",
                    "--scene",
                    sequence_path + "/transforms.json",
                    "--network",
                    os.path.dirname(run_neus2_script_path) + "/../configs/nerf/dtu.json",
                    "--save_mesh",
                    "--marching_cubes_res",
                    "1024",
                    "--save_snapshot",
                    "true",
                    "--n_steps",
                    str(neus2_iterations)
                ],
                cwd = os.path.dirname(run_neus2_script_path) + "/../") 
            
        if args.run_colmap_sparse:
            colmap_dir = sequence_path + "/colmap"
            os.makedirs(colmap_dir, exist_ok=True)
            os.makedirs(colmap_dir + "/sparse/", exist_ok=True)
            db = sequence_path + "/colmap/database.db"
            images = sequence_path + "/ImagesUndistorted"
            calib = readCalib(sequence_path + "/calibration_undistorted.xml")
            names = [f"cam-{i+1}.png" for i in range(68)]
            names = sorted(names)
            sorted_ids = [int(s.split('.')[0][4:]) for s in names]
            with open(colmap_dir + "/cameras.txt", "w") as f:
                for i in range(68):
                    id, w, h, K, R, T = calib[sorted_ids[i]-1]
                    f.write(f"{i+1} PINHOLE {w} {h} {K[0][0]} {K[1][1]} {K[0][2]} {K[1][2]}\n")
            with open(colmap_dir + "/images.txt", "w") as f:
                for i in range(68):
                    id, w, h, K, R, T = calib[sorted_ids[i]-1]
                    x, y, z, w = scipy_rot.from_matrix(R).as_quat()
                    f.write(f"{i+1} {w} {x} {y} {z} {T[0][0]} {T[1][0]} {T[2][0]} {i+1} cam-{sorted_ids[i]}.png\n\n")
            with open(colmap_dir + "/points3D.txt", "w") as f:
                pass

            proc = subprocess.run([
                colmap_exe, "feature_extractor",
                "--database_path", db,
                "--image_path", images]) 
            proc = subprocess.run([
                colmap_exe, "exhaustive_matcher",
                "--database_path", db]) 
            proc = subprocess.run([
                colmap_exe, "point_triangulator",
                "--database_path", db,
                "--image_path", images,
                "--input_path", sequence_path + "/colmap",
                "--output_path", sequence_path + "/colmap/sparse/",
                "--Mapper.ba_refine_focal_length", "0",
                "--Mapper.ba_refine_principal_point", "0",
                "--Mapper.ba_refine_extra_params", "0",
                "--Mapper.fix_existing_images", "1"
                ])
            proc = subprocess.run([
                colmap_exe, "model_converter",
                "--input_path", sequence_path + "/colmap/sparse/",
                "--output_path", sequence_path + "/colmap/sparse/model.ply",
                "--output_type", "PLY"]) 
            proc = subprocess.run([
                colmap_exe, "image_undistorter",
                "--image_path", images,
                "--input_path", sequence_path + "/colmap/sparse/",
                "--output_path", sequence_path + "/colmap/dense/",
                "--copy_policy", "copy"]) 
        
        if args.run_colmap_dense:
            proc = subprocess.run([
                colmap_exe, "patch_match_stereo",
                "--workspace_path", sequence_path + "/colmap/dense/",
                "--PatchMatchStereo.max_image_size", "2048",
                "--PatchMatchStereo.geom_consistency", "true"]) 
            proc = subprocess.run([
                colmap_exe, "stereo_fusion",
                "--workspace_path", sequence_path + "/colmap/dense/",
                "--input_type", "geometric",
                "--StereoFusion.mask_path", sequence_path + "Masks/",
                "--output_path", sequence_path + "/colmap/dense/fused.ply"])
            print("running poisson_mesher...")
            proc = subprocess.run([
                colmap_exe, "poisson_mesher",
                "--input_path", sequence_path + "/colmap/dense/fused.ply",
                "--output_path", sequence_path + "/colmap/dense/meshed-poisson.ply"])
            
            trimMesh(
                    sequence_path + "/colmap/dense/meshed-poisson.ply",
                    sequence_path + "/colmap/dense/cropped_meshed-poisson2.ply",
                    np.linalg.inv(getNeus2Transform()),
                    minCorner=(-1, -1, -1),
                    maxCorner=(1, 1, 1)
                )

        if args.run_gaussian_splatting:
            gs_dst_dir = sequence_path + "/gaussian_splatting"
            colmap_dir = sequence_path + "/colmap"
            os.makedirs(colmap_dir + "/sparse/0/", exist_ok=True)
            os.makedirs(gs_dst_dir, exist_ok=True)
            shutil.copyfile(colmap_dir + "/sparse/cameras.bin", colmap_dir + "/sparse/0/cameras.bin")
            shutil.copyfile(colmap_dir + "/sparse/images.bin", colmap_dir + "/sparse/0/images.bin")
            shutil.copyfile(colmap_dir + "/sparse/points3D.bin", colmap_dir + "/sparse/0/points3D.bin")
            
            model_path = sequence_path + "/gaussian_splatting/"
            images_path = sequence_path + "/ImagesUndistorted/"
            source_path = sequence_path + "/colmap/"

            with open(gs_dst_dir + "/shell_cmds.sh", "w") as f:
                f.write(f"cd {gaussian_splatting_dir};\n")
                f.write(f"source {conda_sh_path}; conda activate {gaussian_splatting_conda_env};\n")
                f.write(f"python train.py --source_path {source_path} --images {images_path} -r 1 --model_path {model_path};\n")
                f.write(f"python render.py --source_path {source_path} --images {images_path} -r 1 --model_path {model_path};\n")
            proc = subprocess.run(["/bin/bash", gs_dst_dir + "/shell_cmds.sh"])

        if args.run_2d_gaussian_splatting:
            gs_dst_dir = sequence_path + "/2d_gaussian_splatting"
            colmap_dir = sequence_path + "/colmap"
            os.makedirs(colmap_dir + "/sparse/0/", exist_ok=True)
            os.makedirs(gs_dst_dir, exist_ok=True)
            shutil.copyfile(colmap_dir + "/sparse/cameras.bin", colmap_dir + "/sparse/0/cameras.bin")
            shutil.copyfile(colmap_dir + "/sparse/images.bin", colmap_dir + "/sparse/0/images.bin")
            shutil.copyfile(colmap_dir + "/sparse/points3D.bin", colmap_dir + "/sparse/0/points3D.bin")
            
            model_path = sequence_path + "/2d_gaussian_splatting/"
            images_path = sequence_path + "/ImagesUndistorted/"
            source_path = sequence_path + "/colmap/"

            with open(gs_dst_dir + "/shell_cmds.sh", "w") as f:
                f.write(f"cd {twoD_gs_dir};\n")
                f.write(f"source {conda_sh_path}; conda activate {twoD_gs_conda_env};\n")
                f.write(f"python train.py --source_path {source_path} --images {images_path} -r 1 --model_path {model_path} --depth_ratio 1.0;\n")
                f.write(f"python render.py --source_path {source_path} --images {images_path} -r 1 --model_path {model_path} --mesh_res 1024 --mesh_bbmin 0.2 -0.6 0.0 --mesh_bbmax 1.4 0.6 1.9 --depth_ratio 1.0;\n")

            proc = subprocess.run(["/bin/bash", gs_dst_dir + "/shell_cmds.sh"])
        
        if args.run_gaussian_opacity_fields:
            gof_dst_dir = sequence_path + "/gaussian_opacity_fields"
            colmap_dir = sequence_path + "/colmap"
            os.makedirs(colmap_dir + "/sparse/0/", exist_ok=True)
            os.makedirs(gof_dst_dir, exist_ok=True)
            shutil.copyfile(colmap_dir + "/sparse/cameras.bin", colmap_dir + "/sparse/0/cameras.bin")
            shutil.copyfile(colmap_dir + "/sparse/images.bin", colmap_dir + "/sparse/0/images.bin")
            shutil.copyfile(colmap_dir + "/sparse/points3D.bin", colmap_dir + "/sparse/0/points3D.bin")
            
            model_path = sequence_path + "/gaussian_opacity_fields/"
            images_path = sequence_path + "/ImagesUndistorted/"
            source_path = sequence_path + "/colmap/"

            with open(gof_dst_dir + "/shell_cmds.sh", "w") as f:
                f.write(f"cd {gaussian_opacity_fields_dir};\n")
                f.write(f"source {conda_sh_path}; conda activate {gaussian_opacity_fields_conda_env};\n")
                f.write(f"python train.py --source_path {source_path} --images {images_path} -r 1 --model_path {model_path} --use_decoupled_appearance;\n")
                f.write(f"python render.py --source_path {source_path} --images {images_path} -r 1 --model_path {model_path} --use_decoupled_appearance;\n")
                f.write(f"python extract_mesh.py -r 1 --model_path {model_path} --iteration 30000;\n")

            try:
                print("Attempting to remove old cells.pt file...")
                os.remove(model_path + "test/ours_30000/fusion/cells.pt")
            except FileNotFoundError as e:
                print(e)
            proc = subprocess.run(["/bin/bash", gof_dst_dir + "/shell_cmds.sh"])

            trimMesh(
                    model_path + "/test/ours_30000/fusion/mesh_binary_search_7.ply",
                    model_path + "/test/ours_30000/fusion/trimmed_mesh.ply",
                    np.linalg.inv(getNeus2Transform()),
                    minCorner=(-1, -1, -1),
                    maxCorner=(1, 1, 1)
                )



    ########### Evaluation ##############


    class Method:
        """ A struct to encapsulate where each method writes its outputs """
        def __init__(self, name, dst_dir, mesh_name, render_dir, testMeshTransform, eval_psnr, eval_chamfer) -> None:
            self.name = name
            self.dst_dir = dst_dir
            self.mesh_name = mesh_name
            self.render_dir = render_dir
            self.testMeshTransform = testMeshTransform
            self.eval_psnr = eval_psnr
            self.eval_chamfer = eval_chamfer

    allMethods = {
        "Ours" : Method("Ours", "{}/ours/LOD0/", "mesh_0.ply", "renders/", np.eye(4), True, True),
        "Ours r2" : Method("Ours r2", "{}/ours/LOD1/", "mesh_0.ply", "renders/", np.eye(4), True, True),
        "Ours r4" : Method("Ours r4", "{}/ours/LOD2/", "mesh_0.ply", "renders/", np.eye(4), True, True),
        "Ours r8" : Method("Ours r8", "{}/ours/LOD4/", "mesh_0.ply", "renders/", np.eye(4), True, True),
        "Neus2" : Method("Neus2", "{}/neus2/mesh/", f"{neus2_iterations}.ply", "../renders/", getNeus2Transform(), True, True),
        "Voxurf" : Method("Voxurf", "{}/voxurf/", "mesh.ply", "renders/", np.eye(4), True, True),
        "RealityCapture" : Method("RealityCapture", "realitycapture/{}/", "mesh.ply", "", np.eye(4), False, True),
        "Colmap" : Method("Colmap", "{}/colmap/dense/", "cropped_meshed-poisson.ply", "", np.eye(4), False, True),
        "3DGS" : Method("3DGS", "{}/gaussian_splatting/", "", "train/ours_30000/renders/", np.eye(4), True, False),
        "2DGS" : Method("2DGS", "{}/2d_gaussian_splatting/", "/train/ours_30000/fuse_post.ply", "train/ours_30000/renders/", np.eye(4), True, True),
        "GOF" : Method("GOF", "{}/gaussian_opacity_fields/", "/test/ours_30000/fusion/trimmed_mesh.ply", "train/ours_30000/test_preds_1/", np.eye(4), True, True),
    }

    if args.eval_ours_ablations:
        for a,b,c in ablations:
            s = f"Ours_{a},{b},{c}"
            s2 = f"ours_{a},{b},{c}"
            allMethods[s] = Method(s, "{}/"+s2+"/LOD0/", "mesh_0.ply", "renders/", np.eye(4), True, True)

    if args.eval_ours_additional_ablations:
        allMethods["OursNoProbesSmoothing"] = Method("OursNoProbesSmoothing", "{}/ours_no_probes_smoothing/LOD0/", "mesh_0.ply", "renders/", np.eye(4), True, True)
        allMethods["OursNoFresnel"] = Method("OursNoFresnel", "{}/ours_no_fresnel/LOD0/", "mesh_0.ply", "renders/", np.eye(4), True, True)


    if args.eval_voxurf:
        # Copy the files written by voxurf in a more convenient folder
        m = allMethods["Voxurf"]
        for sequence in sequences:
            srcply = voxurf_path + f"/scan{sequence}/fine/meshes/{sequence}_workdir_final.ply"
            dstply = dest_path + m.dst_dir.format(sequence) + m.mesh_name
            os.makedirs(dest_path + m.dst_dir.format(sequence), exist_ok=True)
            os.makedirs(dest_path + m.dst_dir.format(sequence) + m.render_dir, exist_ok=True)
            shutil.copyfile(srcply, dstply)
            for i in range(68):
                srcrender = voxurf_path + f"/scan{sequence}/fine/render_train_surf_last/render_{i:03d}.png"
                dstrender = dest_path + m.dst_dir.format(sequence) + m.render_dir + f"/cam-{i+1}.png"
                shutil.copyfile(srcrender, dstrender)

    if args.eval_3dgs:
        # rename the renders to match the convention cam-id.png and undo the sorting of the cameras id by colmap
        m = allMethods["3DGS"]
        names = [f"cam-{i+1}.png" for i in range(68)]
        names = sorted(names)
        sorted_ids = [int(s.split('.')[0][4:]) for s in names]
        for sequence in sequences:
            for i in range(68):
                j = sorted_ids[i]-1
                src = dest_path + m.dst_dir.format(sequence) + m.render_dir + f"{i:05d}.png"
                dst = dest_path + m.dst_dir.format(sequence) + m.render_dir + f"cam-{j+1}.png"
                if os.path.exists(src):
                    os.rename(src, dst)

    if args.eval_2dgs:
        # rename the renders to match the convention cam-id.png and undo the sorting of the cameras id by colmap
        m = allMethods["2DGS"]
        names = [f"cam-{i+1}.png" for i in range(68)]
        names = sorted(names)
        sorted_ids = [int(s.split('.')[0][4:]) for s in names]
        for sequence in sequences:
            for i in range(68):
                j = sorted_ids[i]-1
                src = dest_path + m.dst_dir.format(sequence) + m.render_dir + f"{i:05d}.png"
                dst = dest_path + m.dst_dir.format(sequence) + m.render_dir + f"cam-{j+1}.png"
                if os.path.exists(src):
                    os.rename(src, dst)

    if args.eval_gaussian_opacity_fields:
        # rename the renders to match the convention cam-id.png and undo the sorting of the cameras id by colmap
        m = allMethods["GOF"]
        names = [f"cam-{i+1}.png" for i in range(68)]
        names = sorted(names)
        sorted_ids = [int(s.split('.')[0][4:]) for s in names]
        for sequence in sequences:
            for i in range(68):
                j = sorted_ids[i]-1
                src = dest_path + m.dst_dir.format(sequence) + m.render_dir + f"{i:05d}.png"
                dst = dest_path + m.dst_dir.format(sequence) + m.render_dir + f"cam-{j+1}.png"
                if os.path.exists(src):
                    os.rename(src, dst)

    # List of the methods to be evaluated
    eval_subset = [allMethods[x] for x,y in 
                [("Ours", args.eval_ours), 
                    ("Ours r2", args.eval_ours_lods), 
                    ("Ours r4", args.eval_ours_lods), 
                    ("Ours r8", args.eval_ours_lods), 
                    ("Voxurf", args.eval_voxurf), 
                    ("Neus2", args.eval_neus2), 
                    ("RealityCapture", args.eval_realitycapture), 
                    ("Colmap", args.eval_colmap), 
                    ("3DGS", args.eval_3dgs), 
                    ("2DGS", args.eval_2dgs), 
                    ("GOF", args.eval_gaussian_opacity_fields)] 
                if y]


    # Sublist of methods, without the ablations
    eval_subset_no_ablations = [allMethods[x] for x,y in 
                [("Ours", args.eval_ours), 
                ("Voxurf", args.eval_voxurf), 
                ("Neus2", args.eval_neus2), 
                ("RealityCapture", args.eval_realitycapture), 
                ("Colmap", args.eval_colmap), 
                ("3DGS", args.eval_3dgs), 
                ("2DGS", args.eval_2dgs), 
                ("GOF", args.eval_gaussian_opacity_fields)] 
                if y]

    eval_subset_ablations = []

    if args.eval_ours_ablations:
        for a,b,c in ablations:
            eval_subset.append(allMethods[f"Ours_{a},{b},{c}"])
            eval_subset_ablations.append(allMethods[f"Ours_{a},{b},{c}"])
        eval_subset_ablations.append(allMethods["Ours"])

    if args.eval_ours_additional_ablations:
        eval_subset.append(allMethods["OursNoProbesSmoothing"])
        eval_subset.append(allMethods["OursNoFresnel"])
        eval_subset_ablations.append(allMethods["OursNoProbesSmoothing"])
        eval_subset_ablations.append(allMethods["OursNoFresnel"])


    # Sublist of methods, for the ablations
    # eval_subset_ablations = [allMethods[x] for x,y in 
    #             [("Ours", args.eval_ours), 
    #                 ("Ours r2", args.eval_ours_lods), 
    #                 ("Ours r4", args.eval_ours_lods), 
    #                 ("Ours r8", args.eval_ours_lods),
    #                 ("Ours Masked", args.eval_ours_masked)]
    #             if y]


    # We run the geometric errors here, as well as the heatmaps
    if args.eval_chamfer:
        pool_args = []
        for m in eval_subset:
            if not m.eval_chamfer: continue
            print("Evaluating chamfer for method " + m.name + "...")
            for sequence in sequences:
                # print("Evaluating chamfer for sequence " + sequence + "...")    
                dstPath = dest_path + m.dst_dir.format(sequence)
                gtMeshPath = args.gtPath + "/_" + sequence + ".ply"
                gtMeshTransform = np.loadtxt(args.gtPath + "/transform_" + sequence + ".txt")
                testMeshPath = dstPath + m.mesh_name
                calibFile = dest_path + sequence + "/calibration.xml"
                gtImagesPath = dest_path + sequence + "/ImagesUndistorted/"
                rendersPath = dstPath + m.render_dir
                pool_args.append((gtMeshPath, gtMeshTransform, 
                                testMeshPath, m.testMeshTransform,
                                dstPath, sequence))

        if len(pool_args) > 0:
            try:
                multiprocessing.set_start_method('spawn') # spawn, fork (default on Unix), forkserver
            except RuntimeError:
                pass
            ctx = multiprocessing.get_context('spawn')
            lock = ctx.RLock()
            tqdm.set_lock(lock)
            with multiprocessing.Pool(processes=EVAL_CHAMFER_THREADS, initializer=tqdm.set_lock, initargs=(lock,)) as pool:
                pool.map(evalChamfer, pool_args)

    # We compute the evaluation masks here (which are different from the training masks).
    # See generateEvalMasks for an explanation
    if args.create_psnr_eval_masks:
        pool_args = []
        for sequence in sequences:
            print("Creating psnr eval masks for sequence " + sequence + "...")    
            m_ours = np.loadtxt(dest_path + allMethods["Ours"].dst_dir.format(sequence) + "transform")
            m_voxurf = np.loadtxt(dest_path + allMethods["Voxurf"].dst_dir.format(sequence) + "transform")

            # Average the transforms estimated by our method and voxurf 
            m_avg = (m_ours + m_voxurf) * 0.5
            U, s, Vh = svd(m_avg[:3,:3])
            m_avg[:3,:3] = U @ Vh

            avgTransform = m_avg

            gtMeshPath = args.gtPath + "/_" + sequence + ".ply"
            calibFile = dest_path + sequence + "/calibration.xml"
            masksPath = dest_path + sequence + "/EvalMasks/"
            pool_args.append((gtMeshPath, avgTransform, calibFile, masksPath))

        if len(pool_args) > 0:
            with multiprocessing.Pool(processes=GEN_EVAL_MASKS_THREADS) as pool:
                pool.starmap(generateEvalMasks, pool_args)

    # We compute the image metrics here
    if args.eval_psnr:
        pool_args = []
        for m in eval_subset:
            if not m.eval_psnr: continue
            for sequence in sequences:
                print("Evaluating psnr for sequence " + sequence + "...")    
                dstPath = dest_path + m.dst_dir.format(sequence)
                gtImagesPath = dest_path + sequence + "/ImagesUndistorted/"
                evalMasksPath = dest_path + sequence + "/EvalMasks/"
                rendersPath = dstPath + m.render_dir
                pool_args.append((rendersPath, gtImagesPath, evalMasksPath, dstPath))
        
        if len(pool_args) > 0:
            ctx = multiprocessing.get_context('spawn')
            lock = ctx.RLock()
            tqdm.set_lock(lock)
            with multiprocessing.Pool(processes=EVAL_IMAGE_METRICS_THREADS, initializer=tqdm.set_lock, initargs=(lock,)) as pool:
                for _ in tqdm(pool.imap(evalPSNR, pool_args), total=len(pool_args), desc="Total", position=0):
                    pass


    # Generate latex tables and error plots automatically
    if args.gen_tables:
        # Write a color bar that will be used as a legend for the mesh heatmaps
        plt.clf()
        c = colormap.Colormap()
        jet = c.cmap("jet")
        sm = plt.cm.ScalarMappable(cmap=jet, norm=plt.Normalize(vmin=0, vmax=HEATMAP_THRESHOLD))
        sm._A = []
        plt.colorbar(sm)
        ax = plt.gca()
        ax.remove()
        plt.savefig(dest_path + 'chamfer_cmap.pdf',bbox_inches='tight', dpi=300)

        # Load all the metrics
        evalDict = {}
        for m in eval_subset:
            results = {}
            for sequence in sequences:
                dstPath = dest_path + m.dst_dir.format(sequence)
                results[sequence] = {
                    "cd0" : float(np.loadtxt(dstPath + "cd0")) if m.eval_chamfer else None,
                    "cd1" : float(np.loadtxt(dstPath + "cd1")) if m.eval_chamfer else None,
                    "d0" : np.load(dstPath + "dists0.npy") if m.eval_chamfer else None,
                    "d1" : np.load(dstPath + "dists1.npy") if m.eval_chamfer else None,
                    "psnrs" : np.loadtxt(dstPath + "psnrs") if m.eval_psnr else None,
                }
            evalDict[m.name] = results

        metrics_output = open(dest_path + "metrics_output.txt", "w")
        latex_metrics_output = open(dest_path + "latex_metrics_output.txt", "w")

        # Rename the sequences to only contain the cloth type: kinette-cos-hx -> cos
        # It helps to reduce the columns' width in the tables.
        seq_cols = []
        for seq in sequences:
            seq = seq[:-3]
            if seq.startswith("kinette-"):
                seq_cols.append(seq[8:])
            elif seq.startswith("kino-"):
                seq_cols.append(seq[5:])
            else:
                seq_cols.append("naked")

        # Loop over the table to highlight the best row of each column
        def highligh_best_cols(table, rows, low_is_best=True, skip_cols=1):
            R, C = len(rows), len(rows[0]) 
            if R > 1:
                low_is_best = [low_is_best] * C if not isinstance(low_is_best, list) else low_is_best
                for i in range(skip_cols, C):
                    col = [rows[j][i] for j in range(R)]
                    idx = np.argsort(col)
                    if not low_is_best[i]:
                        idx = [*reversed(idx)]
                    
                    best = set([i for i in idx if col[i]==col[idx[0]]])
                    second_best = set([i for i in idx[len(best):] if col[i]==col[idx[len(best)]]])

                    for j in range(R):
                        if j in best:
                            rows[j][i] = "\\textbf{{{:.2f}}}".format(rows[j][i])
                        elif j in second_best:
                            rows[j][i] = "\\underline{{{:.2f}}}".format(rows[j][i])
                        else:
                            rows[j][i] = "{:.2f}".format(rows[j][i])
            
            for j in range(R):
                table.add_row(rows[j])

        # Loop over the table to highlight the best row of each column
        def highligh_best_rows(table, rows, low_is_best=True, skip_cols=1, skip_rows=0):
            R, C = len(rows), len(rows[0]) 
            if C > skip_cols+1:
                low_is_best = [low_is_best] * R if not isinstance(low_is_best, list) else low_is_best
                for j in range(skip_rows, R):
                    col = [rows[j][i] for i in range(skip_cols, C)]
                    idx = np.argsort(col)
                    idx = [i+skip_cols for i in idx if not math.isnan(col[i])]
                    if low_is_best[j]:
                        best, second_best = idx[:2]
                    else:
                        best, second_best = idx[-1], idx[-2]
                    for i in range(skip_cols, C):
                        val = rows[j][i]
                        if math.isnan(val):
                            rows[j][i] = "-"
                        elif i==best:
                            rows[j][i] = "\\textbf{{{:.2f}}}".format(val)
                        elif i==second_best:
                            rows[j][i] = "\\underline{{{:.2f}}}".format(val)
                        else:
                            rows[j][i] = "{:.2f}".format(val)
            for j in range(R):
                table.add_row(rows[j])

        def make_detailed_tables(subset):
            if not subset:
                return
            # Build the detailed tables
            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (1+len(sequences)))
            table.header(["Completeness (mm)", *seq_cols])
            rows = [[m.name, *[evalDict[m.name][sequence]["cd0"]*1000 for sequence in sequences]] for m in subset if m.eval_chamfer]
            highligh_best_cols(table, rows)
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption="Per-scene average completeness (mm)", 
                                        drop_columns=[], position="htb", multicolumn_header=[("", 1), ("kinette", 8), ("kino", 6)]), file=latex_metrics_output)

            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (1+len(sequences)))
            table.header(["Accuracy (mm)", *seq_cols])
            rows = [[m.name, *[evalDict[m.name][sequence]["cd1"]*1000 for sequence in sequences]] for m in subset if m.eval_chamfer]
            highligh_best_cols(table, rows)
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption="Per-scene average accuracy (mm)", 
                                        drop_columns=[], position="htb", multicolumn_header=[("", 1), ("kinette", 8), ("kino", 6)]), file=latex_metrics_output)
            
            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (2+len(sequences)))
            table.header(["Chamfer (mm)", "Mean", *seq_cols])
            rows = [[m.name, 
                     np.mean([(evalDict[m.name][sequence]["cd0"] + evalDict[m.name][sequence]["cd1"])*1000/2 for sequence in sequences]),
                     *[(evalDict[m.name][sequence]["cd0"] + evalDict[m.name][sequence]["cd1"])*1000/2 for sequence in sequences]] for m in subset if m.eval_chamfer]
            highligh_best_cols(table, rows)
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption="Per-scene average accuracy (mm)", 
                                        drop_columns=[], position="htb", multicolumn_header=[("", 1), ("", 1), ("kinette", 8), ("kino", 6)]), file=latex_metrics_output)

            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (2+len(sequences)))
            table.header(["PSNR (db)", "Mean", *seq_cols])
            rows = [[m.name, 
                     np.mean([np.mean(evalDict[m.name][sequence]["psnrs"]) for sequence in sequences]),
                     *[np.mean(evalDict[m.name][sequence]["psnrs"]) for sequence in sequences]] for m in subset if m.eval_psnr]
            highligh_best_cols(table, rows, low_is_best=False)
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption="Per-scene average PSNR", 
                                        drop_columns=[], position="htb", multicolumn_header=[("", 1), ("", 1), ("kinette", 8), ("kino", 6)]), file=latex_metrics_output)

        # Aggregate table containing only the averages
        def aggregate_table(subset, caption):
            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (1+len(subset)))
            table.header(["Metrics", *[m.name for m in subset]])
            rows = []
            rows.append(["Completeness (mm)", "Accuracy (mm)", "PSNR (db)"])
            for m in subset:
                avgCD0 = np.mean([evalDict[m.name][sequence]["cd0"]*1000 for sequence in sequences]) if m.eval_chamfer else math.nan
                avgCD1 = np.mean([evalDict[m.name][sequence]["cd1"]*1000 for sequence in sequences]) if m.eval_chamfer else math.nan
                avgPSNR = np.mean([np.mean(evalDict[m.name][sequence]["psnrs"]) for sequence in sequences]) if m.eval_psnr else math.nan
                rows.append([avgCD0, avgCD1, avgPSNR])
            # transpose table
            rows = list(map(list, zip(*rows)))
            highligh_best_rows(table, rows, low_is_best=[True, True, False])
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption=caption, 
                                        drop_columns=[], position="htb", multicolumn_header=None), file=latex_metrics_output)


        # One table for the baselines and another one for the ablations
        make_detailed_tables(eval_subset_no_ablations)
        aggregate_table(eval_subset_no_ablations, "Aggregated metrics over all scans")
        make_detailed_tables(eval_subset_ablations)
        aggregate_table(eval_subset_ablations, "Ablation metrics")

        # Error curves
        def aggregated_curves(subset, file):
            plt.clf()
            plt.cla()

            fig, (ax1, ax2) = plt.subplots(1,2, figsize=(20,8), sharex=True, sharey=True)

            # Side by side plots
            for m in subset:
                if m.eval_chamfer:
                    allDistances = np.sort(np.concatenate([evalDict[m.name][sequence]["d0"].flatten() for sequence in sequences]))
                    print(f"<1mm completeness: {m.name} : {(allDistances < 0.001).sum() / len(allDistances) * 100:.01f}%")
                    print(f">3mm completeness: {m.name} : {(allDistances > 0.003).sum() / len(allDistances) * 100:.01f}%")
                    x = allDistances[::100] * 1000
                    if m.name == "Ours no color smoothing":
                        style = "dashed"
                    else:
                        style = "solid"
                    ax1.plot(x, np.arange(len(x)) / len(x), label=m.name, linewidth=7.5, linestyle=style)

            for m in subset:
                if m.eval_chamfer:
                    allDistances = np.sort(np.concatenate([evalDict[m.name][sequence]["d1"].flatten() for sequence in sequences]))
                    print(f"<1mm accuracy: {m.name} : {(allDistances < 0.001).sum() / len(allDistances) * 100:.01f}%")
                    print(f">3mm accuracy: {m.name} : {(allDistances > 0.003).sum() / len(allDistances) * 100:.01f}%")
                    x = allDistances[::100] * 1000
                    if m.name == "Ours no color smoothing":
                        style = "dashed"
                    else:
                        style = "solid"
                    ax2.plot(x, np.arange(len(x)) / len(x), label=m.name, linewidth=7.5, linestyle=style)

            plt.xlim((0.0, 5.0))
            plt.ylim((0.0, 1.0))
            ax1.set_xlabel("Completeness (mm)", fontsize=35)
            ax1.set_ylabel("Proportion", fontsize=35)
            ax2.set_xlabel("Accuracy (mm)", fontsize=35)
            legend = ax2.legend(loc="lower right", fontsize=30, labelspacing=0.05, markerfirst=False)
            plt.setp(ax1.spines.values(), linewidth=3.0)
            plt.setp(ax2.spines.values(), linewidth=3.0)
            ax1.tick_params(axis='both', which='major', labelsize=30, width=4, length=10)
            ax2.tick_params(axis='both', which='major', labelsize=30, width=4, length=10)

            fig.tight_layout()
            plt.savefig(dest_path + file + "_side_by_side.pdf", bbox_inches='tight')

            plt.close() # Resets everything

            # Just completeness
            plt.clf()
            plt.cla()
            for m in subset:
                if m.eval_chamfer:
                    allDistances = np.sort(np.concatenate([evalDict[m.name][sequence]["d0"].flatten() for sequence in sequences]))
                    x = allDistances[::100] * 1000
                    plt.plot(x, np.arange(len(x)) / len(x), label=m.name)

            plt.legend()
            plt.xlim((0.0, 5.0))
            plt.ylim((0.0, 1.0))
            plt.xlabel("Euclidean distance (mm)")
            plt.ylabel("Proportion")
            plt.title("Completeness curves")
            plt.savefig(dest_path + file + " (gt -> mesh).pdf")

            # Just accuracy
            plt.clf()
            plt.cla()
            for m in subset:
                if m.eval_chamfer:
                    allDistances = np.sort(np.concatenate([evalDict[m.name][sequence]["d1"].flatten() for sequence in sequences]))
                    x = allDistances[::100] * 1000
                    plt.plot(x, np.arange(len(x)) / len(x), label=m.name)

            plt.legend()
            plt.xlim((0.0, 5.0))
            plt.ylim((0.0, 1.0))
            plt.xlabel("Euclidean distance (mm)")
            plt.ylabel("Proportion")
            plt.title("Accuracy curves")
            plt.savefig(dest_path + file + " (mesh -> gt).pdf")

        aggregated_curves(eval_subset_no_ablations, "aggregated_error_curves")
        aggregated_curves(eval_subset_ablations, "aggregated_error_curves_ablation")

        # For each method, compare the sequences
        for m in eval_subset:
            if m.eval_chamfer:
                plt.clf()
                for sequence in sequences:
                    x = np.sort(evalDict[m.name][sequence]["d1"].flatten())
                    x = x[::100] * 1000
                    plt.plot(x, np.arange(len(x)) / len(x), label=sequence)
                plt.legend()
                plt.xlim((0.0, 5.0))
                plt.ylim((0.0, 1.0))
                plt.xlabel("Euclidean distance (mm)")
                plt.ylabel("Proportion")
                plt.title(f"All accuracy curves: (gt -> mesh) ({m.name})")
                plt.savefig(dest_path + f"all_accuracy_curves_{m.name}.pdf")

        # For each sequence, compare the methods
        for sequence in sequences:
            plt.clf()
            for m in eval_subset:
                if m.eval_chamfer:
                    x = np.sort(evalDict[m.name][sequence]["d1"].flatten())
                    x = x[::100] * 1000
                    plt.plot(x, np.arange(len(x)) / len(x), label=m.name)
            plt.legend()
            plt.xlim((0.0, 5.0))
            plt.ylim((0.0, 1.0))
            plt.xlabel("Euclidean distance (mm)")
            plt.ylabel("Proportion")
            plt.title(f"All accuracy curves: (gt -> mesh) ({sequence})")
            plt.savefig(dest_path + f"{sequence}/aggregated_accuracy_curves_{sequence}.pdf")
