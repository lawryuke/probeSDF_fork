#!/usr/bin/env python3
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



import math
import numpy as np
import xml.etree.cElementTree as ET
from xml.dom import minidom
import os
import cv2
import argparse
import subprocess
import trimesh
import open3d as o3d
import scipy.io as sio
import colormap
from tqdm import tqdm
import multiprocessing
from texttable import Texttable
import latextable
import shutil
import sys
import time
import json
import matplotlib.pyplot as plt

from evalPSNR import computePSNRArrays
from Schedule import SceneConfig, HyperParamsSchedule
from eval_dtu_official import eval_dtu


class Args:
    def __init__(self, entries):
        self.__dict__.update(entries)

# Run and evaluate the reconstruction algorithm on the DTU dataset, downloaded from Voxurf's webpage.
script_path = os.path.abspath(os.path.dirname(__file__))

parser = argparse.ArgumentParser(
                    prog='run_dtu.py',
                    description='',
                    epilog='')

parser.add_argument('buildPath', type=str, help='Path to the build folder.')
parser.add_argument('DTUPath', type=str, help='Path to the dataset folder.')

parser.add_argument('-run_ours', dest='run_ours', action='store_true', help="")
parser.add_argument('-run_ours_ablations', dest='run_ours_ablations', action='store_true', help="")
parser.add_argument('-make_neus2_config_files', dest='make_neus2_config_files', action='store_true', help="")

parser.add_argument('-eval_psnr', dest='eval_psnr', action='store_true', help="")
parser.add_argument('-eval_chamfer', dest='eval_chamfer', action='store_true', help="")

parser.add_argument('-eval_ours', dest='eval_ours', action='store_true', help="")
parser.add_argument('-eval_ours_ablations', dest='eval_ours_ablations', action='store_true', help="")
parser.add_argument('-eval_ours_lods', dest='eval_ours_lods', action='store_true', help="")
parser.add_argument('-eval_voxurf', dest='eval_voxurf', action='store_true', help="")
parser.add_argument('-eval_neus2', dest='eval_neus2', action='store_true', help="")
parser.add_argument('-eval_2dgs', dest='eval_2dgs', action='store_true', help="")
parser.add_argument('-eval_2dgsh', dest='eval_2dgsh', action='store_true', help="")

parser.add_argument('-gen_tables', dest='gen_tables', action='store_true', help="Generate tables. Eval must have been called on all methods.")

args = parser.parse_args()

build_folder = os.path.join(args.buildPath, '')
DTU_PATH = os.path.join(args.DTUPath, '')

voxurf_path = os.path.expanduser("~/Bureau/Voxurf/logs/dtu/workdir")
twodgs_path = os.path.expanduser("~/Bureau/DTU_2DGS") # Preprocessed dtu folder of 2DGS with cropped images


EVAL_CHAMFER_THREADS = 45
EVAL_IMAGE_METRICS_THREADS = 45


np.set_printoptions(suppress=True)

def evalPSNR(args):
    NCams, gtImagesPath, evalMasksPath, rendersPath, dstPath, render_fmt, zero_based_fmt = args

    psnrs = [0 for _ in range(NCams)]
    worker_id = multiprocessing.current_process()._identity[0]
    try:
        # print("Eval metrics for", rendersPath)
        kernel = np.ones((5, 5), np.uint8)
        for i in tqdm(range(NCams), desc=f"Worker {worker_id}", position=worker_id, leave=False):
            gtImg = cv2.imread(gtImagesPath + f"/{i:06d}.png")
            maskImg = cv2.imread(evalMasksPath + f"/{i:03d}.png")
            # Erode the mask since most of the errors are on the borders
            maskImg = cv2.erode(maskImg, kernel) 
            testImg = cv2.imread(rendersPath + render_fmt.format(i if zero_based_fmt else i+1))
            if testImg.shape[:2] != gtImg.shape[:2]:
                testImg = cv2.resize(testImg, (gtImg.shape[1], gtImg.shape[0]))
            psnrs[i] = computePSNRArrays(gtImg, maskImg, testImg, rendersPath + f"/diff-{i}.png")

        np.savetxt(dstPath + "psnrs", np.array(psnrs))
    except Exception as e:
        print("Eval metrics error:", e, "while processing", rendersPath)


width = 1600
height = 1200
BLACK = (0, 0, 0, 1)
WHITE = (1, 1, 1, 1)
BLUE = (0, 0, 1, 1)

scans = [24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122]
nbCams = [49, 49, 49, 49, 49, 49, 49, 64, 64, 64, 64, 64, 64, 64, 64]
bg_colors = [BLUE, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE, BLUE]

ablations = [
            (4,4,4,False), 
            ##  (4,4,4,True),
            (8,8,4,True), 
            (12,12,4,True), 
            (4,4,1,True), 
            (4,4,2,True), 
            (4,4,3,True)
            ]

def decomposeP(P):
    import numpy as np
    M = P[0:3,0:3]
    Q = np.eye(3)[::-1]
    P_b = Q @ M @ M.T @ Q
    K_h = Q @ np.linalg.cholesky(P_b) @ Q
    K = K_h / K_h[2,2]
    A = np.linalg.inv(K) @ M
    l = (1/np.linalg.det(A)) ** (1/3)
    R = l * A
    t = l * np.linalg.inv(K) @ P[0:3,3]
    return K, R, t

def writeCalib(nbCam, dir):
    CalibrationResult = ET.Element("CalibrationResult")
    Information = ET.SubElement(CalibrationResult, "Information")
    Information.set('nbCamera', str(nbCam))
    Information.set('units', "mm")
    Information.set('up', "+z")

    scaleMatrices = []

    matrices = np.load(dir + "/cameras_sphere.npz")
    for i in range(0, nbCam):
        cameraNode = ET.SubElement(CalibrationResult, "Camera")
        cameraNode.set("id", str(i+1))
        cameraNode.set("width", str(width))
        cameraNode.set("height", str(height))

        world_mat = matrices["world_mat_{}".format(i)]
        scale_mat = matrices["scale_mat_{}".format(i)]
        scaleMatrices.append(scale_mat)

        P = (world_mat @ scale_mat)[:3]
        K, R, T = decomposeP(P)

        K[0, 1] = 0 # Skew is not allowed!

        K_Node = ET.SubElement(cameraNode, "K")
        K_Node.text = ' '.join(str(k) for k in np.ravel(K))
        Distortion_Node = ET.SubElement(cameraNode, "Distortion")
        Distortion_Node.set("model", "opencv")
        Distortion_Node.set("K1", str(0.0))
        Distortion_Node.set("K2", str(0.0))
        Distortion_Node.set("P1", str(0.0))
        Distortion_Node.set("P2", str(0.0))
        Distortion_Node.set("K3", str(0.0))

        R_Node = ET.SubElement(cameraNode, "R")
        R_Node.text = ' '.join(str(r) for r in np.ravel(R))
        T_Node = ET.SubElement(cameraNode, "T")
        T_Node.text = ' '.join(str(t) for t in np.ravel(T))


    xmlstr = minidom.parseString(ET.tostring(CalibrationResult)).toprettyxml(indent="   ")
    f = open(dir + "/calib.xml", "w")
    f.write(xmlstr)
    f.close()
    return scaleMatrices

def writeNeus2TransformsAndMaskedImages(scanID, NCams):
    """ Write a transforms.json file for neus2 """
    calibFile = DTU_PATH + f"dtu_scan{scanID}/calib.xml"
    dstFile = DTU_PATH + f"dtu_scan{scanID}/transforms.json"
    root = ET.parse(calibFile).getroot()
    G4x4 = np.eye(4) # getNeus2Transform()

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


    os.makedirs(DTU_PATH + f"dtu_scan{scanID}/masked_image", exist_ok=True)

    # NeuS2 expects to have the masks in the alpha channel
    for i in range(NCams):
        img = cv2.imread(DTU_PATH + f"dtu_scan{scanID}/image/{i:06d}.png")
        mask = cv2.imread(DTU_PATH + f"dtu_scan{scanID}/mask/{i:03d}.png")
        img = np.concatenate((img, mask[:,:,0].reshape((mask.shape[0], mask.shape[1], 1))), axis=2)
        cv2.imwrite(DTU_PATH + f"dtu_scan{scanID}/masked_image/{i:06d}.png", img)

    transforms = {"from_na": False,
                "w": 1600,
                "h": 1200,
                "aabb_scale": 1,
                "scale": 0.5,
                "offset": [0.5,0.5,0.5],
                "frames": [
                    {
                        "file_path": f"masked_image/{i:06d}.png",
                        "transform_matrix": matrices[i][1],
                        "intrinsic_matrix": matrices[i][0]
                    } for i in range(NCams)
                ]}
    
    f = open(dstFile, 'w', encoding='utf-8')
    json.dump(transforms, f, ensure_ascii=True, indent=4)

def applyTransformOnMesh(args):
    src, dst, transform = args
    test_mesh = trimesh.load(src)
    test_mesh.remove_unreferenced_vertices()
    test_mesh.apply_transform(transform)
    test_mesh.export(dst)

def copy2DGS_Outputs(args):
    scanID, NCams, m, output = args
    twodgs_folder = DTU_PATH + m.dst_dir.format(scanID)
    os.makedirs(twodgs_folder, exist_ok=True)
    os.makedirs(twodgs_folder + m.render_dir, exist_ok=True)
    os.makedirs(twodgs_folder + "cropped_image", exist_ok=True)
    os.makedirs(twodgs_folder + "cropped_mask", exist_ok=True)

    srcply = twodgs_path + f"/{output}/scan{scanID}/train/ours_30000/culled_mesh.ply"
    dstply = DTU_PATH + m.dst_dir.format(scanID) + m.mesh_name
    shutil.copyfile(srcply, dstply)

    for i in range(NCams):
        src = cv2.imread(twodgs_path + f"/scan{scanID}/images/{i:04d}.png", cv2.IMREAD_UNCHANGED)
        mask = src[:,:,3]
        gt = src[:,:,:3]
        dst_gt = twodgs_folder + "cropped_image" + f"/{i:06d}.png"
        dst_mask = twodgs_folder + "cropped_mask" + f"/{i:03d}.png"
        cv2.imwrite(dst_gt, gt)
        cv2.imwrite(dst_mask, mask)
        srcrender = twodgs_path + f"/{output}/scan{scanID}/train/ours_30000/renders/{i:05d}.png"
        dstrender = twodgs_folder + m.render_dir + f"/{i:06d}.png"
        shutil.copyfile(srcrender, dstrender)

def writeSequence(nbCam, dir):
    Video = ET.Element("Video")
    Information = ET.SubElement(Video, "Information")
    Information.set('nbCamera', str(nbCam))
    Information.set('fps', "30")
    Information.set('beginId', "0")
    Information.set('endId', "0")

    for i in range(1, nbCam+1):
        cameraNode = ET.SubElement(Video, "Camera")
        cameraNode.set("id", str(i))
        cameraNode.set("path", os.path.abspath(dir + "/image"))
        cameraNode.set("fileNameFormat", "{:06d}.png".format(i-1))
        cameraNode.set("mask_path", os.path.abspath(dir + "/mask"))
        cameraNode.set("maskFileNameFormat", "{:03d}.png".format(i-1))

    xmlstr = minidom.parseString(ET.tostring(Video)).toprettyxml(indent="   ")
    f = open(dir + "/sequence.xml", "w")
    f.write(xmlstr)
    f.close()


def getSchedule(lod):
    learning_rates = np.array([0.025, 0.01])
    mlp_learning_rates = np.array([0.01])
    regs_schedule = np.array([0.025])
    ColorSmoothingReg = 0.0
    density=np.array([10, 15])
    batch_size = 4
    
    if lod == 4:
        learning_rates = np.array([0.025, 0.01])
        regs_schedule = np.array([0.5, 0.05, 0.05])
        density=np.array([5, 15])
        AngularFeaturesAngularSmoothness = 2.0
        iterations = 3000
        batch_size = 8
    elif lod == 3:
        learning_rates = np.array([0.025, 0.01])
        regs_schedule = np.array([0.1, 0.05])
        density=np.array([7.5, 15])
        AngularFeaturesAngularSmoothness = 2.0
        iterations = 3000
        batch_size = 8
    elif lod == 2:
        learning_rates = np.array([0.025, 0.01])
        regs_schedule = np.array([0.1, 0.05])
        density=np.array([7.5, 20])
        AngularFeaturesAngularSmoothness = 3.0
        iterations = 3000
        batch_size = 8
    elif lod == 1:
        learning_rates = np.array([0.025, 0.01])
        regs_schedule = np.array([0.1, 0.05])
        density=np.array([10, 20])
        iterations = 1000
        batch_size = 8
        AngularFeaturesAngularSmoothness = 4.0
    elif lod == 0:
        learning_rates = np.array([0.01, 0.001])
        mlp_learning_rates = np.array([0.01, 0.001])
        regs_schedule = np.array([0.1, 0.05])
        density=np.array([10, 20])
        iterations = 500
        batch_size = 4
        AngularFeaturesAngularSmoothness = 4.0

    GaussianSigma = np.array([2.0, 0.8])

    S = dict(LearningRate=learning_rates, 
            MLPLearningRate=mlp_learning_rates,
            TSDFSmoothingReg=4.0*regs_schedule, 
            EikonalReg=2.0*regs_schedule, 
            FeaturesLaplacianReg=1.0*regs_schedule, 
            SmoothNormalReg=1.0*regs_schedule, 
            ColorSmoothingReg=ColorSmoothingReg,
            AngularFeaturesSpatialSmoothness=4.0*regs_schedule,
            AngularFeaturesAngularSmoothness=AngularFeaturesAngularSmoothness,
            batch_size=batch_size,
            iterations=iterations,
            density=density,
            GaussianSigma=GaussianSigma)
    return S

if __name__ == '__main__':
    excluded_cameras = []
    activeCameras = [i for i in range(64) if not i in excluded_cameras] # All
    testCameras = [i for i in range(64) if not i in excluded_cameras] # All
    MLP_SURFACE_FEATURES = 4
    MLP_ANGULAR_FEATURES = 4
    ANGULAR_FEATURES_SH_ORDER = 4
    NUM_LODS = 5
    VoxelSize = 2.0

    schedule = HyperParamsSchedule(NUM_LODS,
                                Beta1=0.9,
                                Beta2=0.995,
                                MLPbeta1=0.9,
                                MLPbeta2=0.995,
                                PhotometricLossWeight=40.0,
                                PhotometricLossEpsilon=0.01,
                                **getSchedule(4),
                                EnvmapSmoothness=0.0,
                                EnvmapEikonal=0.0,
                                ColorCorrectSmoothnessReg=10.0,
                                MaskReg=0.0,
                                MaskCarvingReg=0.0,
                                NonStickReg=0.0,
                                BinarizationReg2D=0.0,
                                BinarizationReg3D=0.0,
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
                        VolumeMinCorner=(-1, -1, -1), VolumeExtents=(2, 2, 2), VoxelSize=VoxelSize, 
                        SceneRotation=(-120, 0, 0), SceneScale=1.0, SceneTranslation=(0, 0, 0),
                        activeCameras=activeCameras, testCameras=testCameras,
                        calib_file=None, dest_path=None, sequence_file=None, schedule_file=None,
                        UseBackgrounds=False, backgrounds_dir=None, SegmentationPyramidLevel=2,
                        SkipVisualHull=True, UseMasks=True, 
                        RemoveGround=False, GroundHeight=0.0, 
                        OptimizeColorCorrection=True,
                        OptimizePerCamLatentCode=True,
                        OptimizeWithinLightSpots=True,
                        ExportMeshes=True,
                        ExportVolumetricData=True,
                        ExportRenders=True,
                        FrustumsLength=0.5,
                        BackgroundColor=None)

    schedule.makeTable()

    schedule.schedules[NUM_LODS-1]["MaskCarvingReg"] = 0.25

    all_scale_matrices = []
    for scanID, NCams, bgCol in zip(scans, nbCams, bg_colors):
        print("Preparing scan {}...".format(scanID))
        dir = DTU_PATH + "dtu_scan{}".format(scanID)
        scaleMatrices = writeCalib(NCams, dir)
        all_scale_matrices.append(scaleMatrices[0])
        writeSequence(NCams, dir)

        config.MLP_SURFACE_FEATURES, config.MLP_ANGULAR_FEATURES, config.ANGULAR_FEATURES_SH_ORDER = (MLP_SURFACE_FEATURES, MLP_ANGULAR_FEATURES, ANGULAR_FEATURES_SH_ORDER)
        config.OptimizePerCamLatentCode = True
        config.set_scale_mat(scaleMatrices[0])
        config.BackgroundColor = bgCol
        config.specialize(calib_file="calib.xml", 
                        dest_path=dir + "/ours", 
                        sequence_file="sequence.xml", 
                        backgrounds_dir=None,
                        schedule_file="schedule.json")
        config.write(dir + "/sceneconfig.txt")
        schedule.write(dir + "/schedule.json")

        if args.run_ours:
            sceneconfig_path = dir + "/sceneconfig.txt"
            start = time.time()
            proc = subprocess.run([f"{build_folder}/Headless", sceneconfig_path, str(0), str(0)], cwd = script_path + "/../") 
            elapsed = (time.time() - start)
            print("Total elpased time:", elapsed)
            np.savetxt(config.dest_path + "/time.txt", np.array([elapsed]))

        if args.run_ours_ablations:
            for a,b,c,d in ablations:
                config.OptimizePerCamLatentCode = d
                config.MLP_SURFACE_FEATURES, config.MLP_ANGULAR_FEATURES, config.ANGULAR_FEATURES_SH_ORDER = (a,b,c)
                config.dest_path = dir + f"/ours_{a},{b},{c},{d}"
                config.write(dir + f"/sceneconfig_{a},{b},{c},{d}.txt")
                start = time.time()
                proc = subprocess.run([f"{build_folder}/Headless", config.write_path, str(0), str(0)], cwd = script_path + "/../") 
                elapsed = (time.time() - start)
                print("Total elpased time:", elapsed)
                np.savetxt(config.dest_path + "/time.txt", np.array([elapsed]))

        if args.make_neus2_config_files:
            writeNeus2TransformsAndMaskedImages(scanID, NCams)
            

    class Method:
        """ A struct to encapsulate where each method writes its outputs """
        def __init__(self, name, dst_dir, mesh_name, render_dir, render_fmt="{:06d}.png", zero_based_fmt=True, eval_psnr=True, eval_chamfer=True) -> None:
            self.name = name
            self.dst_dir = dst_dir
            self.mesh_name = mesh_name
            self.render_dir = render_dir
            self.render_fmt = render_fmt
            self.zero_based_fmt = zero_based_fmt
            self.eval_psnr = eval_psnr
            self.eval_chamfer = eval_chamfer



    allMethods = {
        "Ours" : Method("Ours", "dtu_scan{}/ours/LOD0/", "mesh_0.ply", "renders/"),
        "Ours r2" : Method("Ours r2", "dtu_scan{}/ours/LOD1/", "mesh_0.ply", "renders/"),
        "Ours r4" : Method("Ours r4", "dtu_scan{}/ours/LOD2/", "mesh_0.ply", "renders/"),
        "Ours r8" : Method("Ours r8", "dtu_scan{}/ours/LOD4/", "mesh_0.ply", "renders/"),
        "Voxurf" : Method("Voxurf", "dtu_scan{}/voxurf/", "mesh.ply", "renders/"),
        "Neus2" : Method("Neus2", "dtu_scan{}/neus2/mesh/", f"mesh.ply", "../renders/", render_fmt="cam-{:d}.png", zero_based_fmt=False),
        "2DGS" : Method("2DGS", "dtu_scan{}/2dgs/", "mesh.ply", "renders/"),
        "2DGSH" : Method("2DGSH", "dtu_scan{}/2dgsh/", "mesh.ply", "renders/")
    }

    if args.eval_ours_ablations:
        for a,b,c,d in ablations:
            allMethods[f"Ours_{a},{b},{c},{d}"] = Method(f"Ours_{a},{b},{c},{d}", "dtu_scan{}/"+f"ours_{a},{b},{c},{d}/LOD0/", "mesh_0.ply", "renders/")

    if args.eval_neus2 and (args.eval_psnr or args.eval_chamfer):
        m = allMethods["Neus2"]
        pool_args = []
        for scanID, transform in zip(scans, all_scale_matrices):
            print("Applying scale matrix on neus2 mesh for scan ", scanID, "...")
            dstPath = DTU_PATH + m.dst_dir.format(scanID)
            pool_args.append((dstPath + "15000.ply", dstPath + m.mesh_name, transform))
        ctx = multiprocessing.get_context('spawn')
        lock = ctx.RLock()
        tqdm.set_lock(lock)
        with multiprocessing.Pool(processes=EVAL_CHAMFER_THREADS, initializer=tqdm.set_lock, initargs=(lock,)) as pool:
            pool.map(applyTransformOnMesh, pool_args)
        print("Done.")

    if args.eval_voxurf and (args.eval_psnr or args.eval_chamfer):
        # Copy the files written by voxurf in a more convenient folder
        m = allMethods["Voxurf"]
        for scanID, NCams in zip(scans, nbCams):
            srcply = voxurf_path + f"/scan{scanID}/fine/meshes/{scanID}_workdir_final.ply"
            dstply = DTU_PATH + m.dst_dir.format(scanID) + m.mesh_name
            os.makedirs(DTU_PATH + m.dst_dir.format(scanID), exist_ok=True)
            os.makedirs(DTU_PATH + m.dst_dir.format(scanID) + m.render_dir, exist_ok=True)
            shutil.copyfile(srcply, dstply)
            for i in range(NCams):
                srcrender = voxurf_path + f"/scan{scanID}/fine/render_train_surf_last/render_{i:03d}.png"
                dstrender = DTU_PATH + m.dst_dir.format(scanID) + m.render_dir + f"/{i:06d}.png"
                shutil.copyfile(srcrender, dstrender)

    if args.eval_2dgs and (args.eval_psnr or args.eval_chamfer):
        m = allMethods["2DGS"]
        pool_args = []
        for scanID, NCams in zip(scans, nbCams):
            print("Copying 2DGS outputs for scan ", scanID, "...")
            pool_args.append((scanID, NCams, m, "output"))

        ctx = multiprocessing.get_context('spawn')
        lock = ctx.RLock()
        tqdm.set_lock(lock)
        with multiprocessing.Pool(processes=EVAL_CHAMFER_THREADS, initializer=tqdm.set_lock, initargs=(lock,)) as pool:
            pool.map(copy2DGS_Outputs, pool_args)
        print("Done.")

    if args.eval_2dgsh and (args.eval_psnr or args.eval_chamfer):
        m = allMethods["2DGSH"]
        pool_args = []
        for scanID, NCams in zip(scans, nbCams):
            print("Copying 2DGS outputs for scan ", scanID, "...")
            pool_args.append((scanID, NCams, m, "output2"))

        ctx = multiprocessing.get_context('spawn')
        lock = ctx.RLock()
        tqdm.set_lock(lock)
        with multiprocessing.Pool(processes=EVAL_CHAMFER_THREADS, initializer=tqdm.set_lock, initargs=(lock,)) as pool:
            pool.map(copy2DGS_Outputs, pool_args)
        print("Done.")


    # List of the methods to be evaluated
    eval_subset = [allMethods[x] for x,y in 
                [("Ours", args.eval_ours), 
                ("Ours r2", args.eval_ours_lods), 
                ("Ours r4", args.eval_ours_lods), 
                ("Ours r8", args.eval_ours_lods), 
                ("Ours_8,8,4,True", args.eval_ours_ablations), 
                ("Voxurf", args.eval_voxurf), 
                ("Neus2", args.eval_neus2),
                ("2DGS", args.eval_2dgs),
                ("2DGSH", args.eval_2dgsh),
                ] 
                if y]
    
    eval_subset_no_ablations = eval_subset.copy()
    eval_subset_ablations = []

    if args.eval_ours_ablations:
        for a,b,c,d in ablations:
            eval_subset.append(allMethods[f"Ours_{a},{b},{c},{d}"])
            eval_subset_ablations.append(allMethods[f"Ours_{a},{b},{c},{d}"])
        eval_subset_ablations.append(allMethods["Ours"])

    if args.eval_chamfer:
        pool_args = []
        for m in eval_subset:
            if not m.eval_chamfer: continue
            print("Evaluating chamfer for method " + m.name + "...")
            for i, (scanID, NCams, bgCol) in enumerate(zip(scans, nbCams, bg_colors)):
                # print("Evaluating chamfer for scan " + scanID + "...")    
                dstPath = DTU_PATH + m.dst_dir.format(scanID)
                testMeshPath = dstPath + m.mesh_name
                # pool_args.append((scanID, testMeshPath, dstPath))

                pool_args.append(Args({
                        "data":testMeshPath, 
                        "scan":scanID,
                        "mode": "mesh",
                        "dataset_dir": DTU_PATH,
                        "vis_out_dir": dstPath,
                        "downsample_density":0.2,
                        "patch_size": 60.0,
                        "max_dist" : 20.0,
                        "visualize_threshold": 10.0,
                        "processes":1
                        }))
                
        if len(pool_args) > 0:
            try:
                multiprocessing.set_start_method('spawn') # spawn, fork (default on Unix), forkserver
            except RuntimeError:
                pass
            ctx = multiprocessing.get_context('spawn')
            lock = ctx.RLock()
            tqdm.set_lock(lock)
            with multiprocessing.Pool(processes=EVAL_CHAMFER_THREADS, initializer=tqdm.set_lock, initargs=(lock,)) as pool:
                pool.map(eval_dtu, pool_args)


    if args.eval_psnr:
        pool_args = []
        for m in eval_subset:
            if not m.eval_psnr: continue
            print("Evaluating psnr for method " + m.name + "...")     
            for scanID, NCams, bgCol in zip(scans, nbCams, bg_colors):
                dstPath = DTU_PATH + m.dst_dir.format(scanID)
                rendersPath = dstPath + m.render_dir

                if m.name=="2DGS":
                    gtImagesPath = DTU_PATH + f"dtu_scan{scanID}/2dgs/cropped_image"
                    evalMasksPath = DTU_PATH + f"dtu_scan{scanID}/2dgs/cropped_mask"
                elif m.name == "2DGSH":
                    gtImagesPath = DTU_PATH + f"dtu_scan{scanID}/2dgsh/cropped_image"
                    evalMasksPath = DTU_PATH + f"dtu_scan{scanID}/2dgsh/cropped_mask"
                else:
                    gtImagesPath = DTU_PATH + f"dtu_scan{scanID}/image"
                    evalMasksPath = DTU_PATH + f"dtu_scan{scanID}/mask"


                pool_args.append((NCams, gtImagesPath, evalMasksPath, rendersPath, dstPath, m.render_fmt, m.zero_based_fmt))

        if len(pool_args) > 0:
            ctx = multiprocessing.get_context('spawn')
            lock = ctx.RLock()
            tqdm.set_lock(lock)
            with multiprocessing.Pool(processes=EVAL_IMAGE_METRICS_THREADS, initializer=tqdm.set_lock, initargs=(lock,)) as pool:
                for _ in tqdm(pool.imap(evalPSNR, pool_args), total=len(pool_args), desc="Total", position=0):
                    pass
    
    if args.gen_tables:

        # Load all the metrics
        evalDict = {}
        for m in eval_subset:
            results = {}
            for scanID, NCams, bgCol in zip(scans, nbCams, bg_colors):
                dstPath = DTU_PATH + m.dst_dir.format(scanID)
                results[scanID] = {
                    "mean_d2s" : float(np.loadtxt(dstPath + "mean_d2s")) if m.eval_chamfer else None,
                    "mean_s2d" : float(np.loadtxt(dstPath + "mean_s2d")) if m.eval_chamfer else None,
                    "dist_d2s" : np.load(dstPath + "dist_d2s.npy") if m.eval_chamfer else None,
                    "dist_s2d" : np.load(dstPath + "dist_s2d.npy") if m.eval_chamfer else None,
                    "psnrs" : np.loadtxt(dstPath + "psnrs") if m.eval_psnr else None,
                }
            evalDict[m.name] = results

        metrics_output = open(DTU_PATH + "metrics_output.txt", "w")
        latex_metrics_output = open(DTU_PATH + "latex_metrics_output.txt", "w")


        # Loop over the table to highlight the best column of each row
        def highligh_best_cols(table, rows, low_is_best=True, skip_cols=1):
            R, C = len(rows), len(rows[0]) 
            if R > 1:
                low_is_best = [low_is_best] * C if not isinstance(low_is_best, list) else low_is_best
                for i in range(skip_cols, C):
                    col = [round(rows[j][i],2) for j in range(R)]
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
            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (1+len(scans)))
            table.header(["Accuracy (mm)", *scans])
            rows = [[m.name, *[evalDict[m.name][scanID]["mean_d2s"] for scanID in scans]] for m in subset if m.eval_chamfer]
            highligh_best_cols(table, rows)
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption="Per-scene average accuracy (mm)", 
                                        drop_columns=[], position="htb"), file=latex_metrics_output)

            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (1+len(scans)))
            table.header(["Completeness (mm)", *scans])
            rows = [[m.name, *[evalDict[m.name][scanID]["mean_s2d"] for scanID in scans]] for m in subset if m.eval_chamfer]
            highligh_best_cols(table, rows)
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption="Per-scene average completeness (mm)", 
                                        drop_columns=[], position="htb"), file=latex_metrics_output)
            
            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (2+len(scans)))
            table.header(["Chamfer (mm)", "Mean", *scans])
            rows = [[m.name, 
                     np.mean([(evalDict[m.name][scanID]["mean_s2d"] + evalDict[m.name][scanID]["mean_d2s"])/2 for scanID in scans]),
                     *[(evalDict[m.name][scanID]["mean_s2d"] + evalDict[m.name][scanID]["mean_d2s"])/2 for scanID in scans]] for m in subset if m.eval_chamfer]
            highligh_best_cols(table, rows)
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption="Per-scene average chamfer (mm)", 
                                        drop_columns=[], position="htb"), file=latex_metrics_output)

            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (2+len(scans)))
            table.header(["PSNR (db)", "Mean", *scans])
            rows = [[m.name, 
                     np.mean([np.mean(evalDict[m.name][scanID]["psnrs"]) for scanID in scans]),
                     *[np.mean(evalDict[m.name][scanID]["psnrs"]) for scanID in scans]] for m in subset if m.eval_psnr]
            highligh_best_cols(table, rows, low_is_best=False)
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption="Per-scene average PSNR", 
                                        drop_columns=[], position="htb"), file=latex_metrics_output)


        # Aggregate table containing only the averages
        def aggregate_table(subset, caption):
            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (1+len(subset)))
            table.header(["Metrics", *[m.name for m in subset]])
            rows = []
            rows.append(["Completeness (mm)", "Accuracy (mm)", "Chamfer (mm)", "PSNR (db)"])
            for m in subset:
                avgCD0 = np.mean([evalDict[m.name][scanID]["mean_s2d"] for scanID in scans]) if m.eval_chamfer else math.nan
                avgCD1 = np.mean([evalDict[m.name][scanID]["mean_d2s"] for scanID in scans]) if m.eval_chamfer else math.nan
                avgPSNR = np.mean([np.mean(evalDict[m.name][scanID]["psnrs"]) for scanID in scans]) if m.eval_psnr else math.nan
                rows.append([avgCD0, avgCD1, (avgCD0 + avgCD1) / 2, avgPSNR])
            # transpose table
            rows = list(map(list, zip(*rows)))
            highligh_best_rows(table, rows, low_is_best=[True, True, True, False])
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
                    allDistances = np.sort(np.concatenate([evalDict[m.name][scanID]["dist_s2d"].flatten() for scanID in scans]))
                    print(f"<1mm completeness: {m.name} : {(allDistances < 1).sum() / len(allDistances) * 100:.01f}%")
                    print(f">3mm completeness: {m.name} : {(allDistances > 3).sum() / len(allDistances) * 100:.01f}%")
                    x = allDistances[::100]
                    if m.name == "Ours no color smoothing":
                        style = "dashed"
                    else:
                        style = "solid"
                    ax1.plot(x, np.arange(len(x)) / len(x), label=m.name, linewidth=7.5, linestyle=style)

            for m in subset:
                if m.eval_chamfer:
                    allDistances = np.sort(np.concatenate([evalDict[m.name][scanID]["dist_d2s"].flatten() for scanID in scans]))
                    print(f"<1mm accuracy: {m.name} : {(allDistances < 1).sum() / len(allDistances) * 100:.01f}%")
                    print(f">3mm accuracy: {m.name} : {(allDistances > 3).sum() / len(allDistances) * 100:.01f}%")
                    x = allDistances[::100]
                    if m.name == "Ours no color smoothing":
                        style = "dashed"
                    else:
                        style = "solid"
                    ax2.plot(x, np.arange(len(x)) / len(x), label=m.name, linewidth=7.5, linestyle=style)

            plt.xlim((0.0, 1.0))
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
            plt.savefig(DTU_PATH + file + "_side_by_side.pdf", bbox_inches='tight')

            plt.close() # Resets everything

        aggregated_curves(eval_subset_no_ablations, "aggregated_error_curves")
        # aggregated_curves(eval_subset_ablations, "aggregated_error_curves_ablation")
