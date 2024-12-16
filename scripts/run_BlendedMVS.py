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
import os
import cv2
import numpy as np
import argparse
import subprocess
import multiprocessing
from PIL import Image
import json
from tqdm import tqdm
import trimesh
from pysdf import SDF
import colormap
import shutil
import math
from texttable import Texttable
import latextable
import matplotlib.pyplot as plt
import time

from evalPSNR import computePSNRArrays
from Schedule import HyperParamsSchedule, SceneConfig

script_path = os.path.abspath(os.path.dirname(__file__))

parser = argparse.ArgumentParser(
                    prog='run_dtu.py',
                    description='',
                    epilog='')

parser.add_argument('buildPath', type=str, help='Path to the build folder.')
parser.add_argument('BMVS_PATH', type=str, help='Path to the dataset folder.')
parser.add_argument('-make_neus2_config_files', dest='make_neus2_config_files', action='store_true', help="")

parser.add_argument('-run_ours', dest='run_ours', action='store_true', help="")
parser.add_argument('-run_ablations', dest='run_ablations', action='store_true', help="")

parser.add_argument('-eval_psnr', dest='eval_psnr', action='store_true', help="")
parser.add_argument('-eval_chamfer', dest='eval_chamfer', action='store_true', help="")

parser.add_argument('-eval_ours', dest='eval_ours', action='store_true', help="")
parser.add_argument('-eval_ours_ablations', dest='eval_ours_ablations', action='store_true', help="")
parser.add_argument('-eval_neus2', dest='eval_neus2', action='store_true', help="")
parser.add_argument('-eval_voxurf', dest='eval_voxurf', action='store_true', help="")

parser.add_argument('-gen_tables', dest='gen_tables', action='store_true', help="Generate tables. Eval must have been called on all methods.")

args = parser.parse_args()

build_folder = os.path.join(args.buildPath, '')
BMVS_PATH = os.path.join(args.BMVS_PATH, '')

voxurf_path = os.path.expanduser("~/Bureau/Voxurf/logs/blended_mvs/workdir")

EVAL_CHAMFER_THREADS = 45
EVAL_IMAGE_METRICS_THREADS = 45


BLACK = (0,0,0,1)
WHITE = (1,1,1,1)


ablations = [
            (4,4,4,False),
            (8,8,4,True), 
            (12,12,4,True), 
            (4,4,1,True), 
            (4,4,2,True), 
            (4,4,3,True)
            ]

scenes = ["bmvs_dog", "bmvs_bear", "bmvs_clock", "bmvs_durian", "bmvs_man", "bmvs_sculpture", "bmvs_stone", "bmvs_jade"]
nCamsList = [31, 123, 143, 124, 24, 79, 56, 58]
gt_meshes = [
            "20-dog/GTMeshRaw.ply", 
            "18-bear/GTMeshRaw.ply", 
            "3-clock/GTMeshRaw.ply", 
            "21-durian/GTMeshRaw.ply", 
            "19-man/GTMeshRaw.ply", 
            "14-sculpture/GTMeshRaw.ply",
            "8-stone/GTMeshRaw.ply", 
            "22-jade/GTMeshRaw.ply", 
             ]

voxel_size = [1.5 for _ in scenes]
bgColors = [BLACK for _ in scenes]
rotations = [0, 0, 0, 110, 0, 0, 0, 180]

def evalChamfer(args):
    testMeshPath, testMeshTransform, gtMeshPath, gtMeshTransform, dstPath = args

    max_dist = 0.025
    cmap_threshold = 0.005

    proc = multiprocessing.current_process()
    worker_id = 0 if len(proc._identity)==0 else proc._identity[0]
    progress_bar = tqdm(iterable=None, desc=f"Worker {worker_id}", position=worker_id, leave=False, total=5)

    progress_bar.set_description('Loading test mesh')

    test_mesh = trimesh.load(testMeshPath)
    test_mesh.remove_unreferenced_vertices()
    test_mesh.apply_transform(testMeshTransform)

    progress_bar.set_description('Loading gt mesh')
    progress_bar.update()

    gt_mesh = trimesh.load(gtMeshPath)
    gt_mesh.remove_unreferenced_vertices()
    gt_mesh.apply_transform(gtMeshTransform)

    progress_bar.set_description('Computing completeness')
    progress_bar.update()

    sdf_test = SDF(test_mesh.vertices, test_mesh.faces)
    dists0 = np.abs(sdf_test(gt_mesh.vertices))  # Completeness

    progress_bar.set_description('Computing accuracy')
    progress_bar.update()

    sdf_gt = SDF(gt_mesh.vertices, gt_mesh.faces)
    dists1 = np.abs(sdf_gt(test_mesh.vertices))  # Accuracy

    cd0 = float(np.mean(dists0[dists0 < max_dist]))
    cd1 = float(np.mean(dists1[dists1 < max_dist]))

    np.savetxt(dstPath + "cd0", np.array([cd0]))
    np.savetxt(dstPath + "cd1", np.array([cd1]))
    np.save(dstPath + "dists0", dists0[dists0 < max_dist])
    np.save(dstPath + "dists1", dists1[dists1 < max_dist])

    progress_bar.set_description('Exporting heatmaps')
    progress_bar.update()

    c = colormap.Colormap()
    jet = c.cmap("jet")

    colors0 = jet(dists0 / cmap_threshold)
    colors0[dists0 > max_dist] = np.array([1, 0, 1, 1])
    gt_mesh.visual = trimesh.visual.color.ColorVisuals(mesh=gt_mesh, vertex_colors=np.uint8(colors0 * 255))
    gt_mesh.export(dstPath + 'gt_mesh_cmap.ply', encoding='binary')

    colors1 = jet(dists1 / cmap_threshold)
    colors1[dists1 > max_dist] = np.array([1, 0, 1, 1])
    test_mesh.visual = trimesh.visual.color.ColorVisuals(mesh=test_mesh, vertex_colors=np.uint8(colors1 * 255))
    test_mesh.export(dstPath + 'test_mesh_cmap.ply', encoding='binary')


def evalPSNR(args):
    NCams, gtImagesPath, evalMasksPath, rendersPath, dstPath, render_fmt, zero_based_fmt = args

    psnrs = [0 for _ in range(NCams)]
    proc = multiprocessing.current_process()
    worker_id = 0 if len(proc._identity)==0 else proc._identity[0]
    try:
        kernel = np.ones((5, 5), np.uint8)
        for i in tqdm(range(NCams), desc=f"Worker {worker_id}", position=worker_id, leave=False):
            gtImg = cv2.imread(gtImagesPath + f"/{i:03d}.png")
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

def getSchedule(lod):
    learning_rates = np.array([0.025, 0.01])
    mlp_learning_rates = np.array([0.01])
    regs_schedule = np.array([0.025])
    ColorSmoothingReg = 0.0
    density=np.array([10, 15])
    batch_size = 4
    
    if lod == 4:
        learning_rates = np.array([0.1, 0.01])
        regs_schedule = np.array([0.5, 0.05, 0.05])
        density=np.array([2.5, 10])
        AngularFeaturesAngularSmoothness = 2.0
        iterations = 4000
        batch_size = 8
    elif lod == 3:
        learning_rates = np.array([0.1, 0.01])
        regs_schedule = np.array([0.1, 0.05])
        density=np.array([5, 15])
        AngularFeaturesAngularSmoothness = 2.0
        iterations = 4000
        batch_size = 8
    elif lod == 2:
        learning_rates = np.array([0.025, 0.01])
        regs_schedule = np.array([0.1, 0.05])
        density=np.array([7.5, 20])
        AngularFeaturesAngularSmoothness = 2.0
        iterations = 3000
        batch_size = 8
    elif lod == 1:
        learning_rates = np.array([0.025, 0.01])
        regs_schedule = np.array([0.1, 0.05])
        density=np.array([10, 20])
        iterations = 1500
        batch_size = 8
        AngularFeaturesAngularSmoothness = 4.0
    elif lod == 0:
        learning_rates = np.array([0.01, 0.001])
        mlp_learning_rates = np.array([0.01, 0.001])
        regs_schedule = np.array([0.1, 0.05])
        density=np.array([10, 20])
        iterations = 1000
        batch_size = 4
        AngularFeaturesAngularSmoothness = 4.0

    S = dict(LearningRate=learning_rates, 
            MLPLearningRate=mlp_learning_rates,
            TSDFSmoothingReg=1.0*regs_schedule, 
            EikonalReg=0.5*regs_schedule, 
            FeaturesLaplacianReg=0.5*regs_schedule, 
            SmoothNormalReg=0.05*regs_schedule, 
            ColorSmoothingReg=ColorSmoothingReg,
            AngularFeaturesSpatialSmoothness=4.0*regs_schedule,
            AngularFeaturesAngularSmoothness=AngularFeaturesAngularSmoothness,
            batch_size=batch_size,
            iterations=iterations,
            density=density,
            GaussianSigma=np.array([1.6,0.8]))
    return S

def writeNeus2TransformsAndMaskedImages(scene, NCams):
    """ Write a transforms.json file for neus2 """
    calibFile = BMVS_PATH + f"{scene}/calib.xml"
    dstFile = BMVS_PATH + f"{scene}/transforms.json"
    root = ET.parse(calibFile).getroot()
    G4x4 = np.eye(4)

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


    os.makedirs(BMVS_PATH + f"{scene}/masked_image", exist_ok=True)

    # NeuS2 expects to have the masks in the alpha channel
    for i in range(NCams):
        img = cv2.imread(BMVS_PATH + f"{scene}/image/{i:03d}.png")
        mask = cv2.imread(BMVS_PATH + f"{scene}/mask/{i:03d}.png")
        img = np.concatenate((img, mask[:,:,0].reshape((mask.shape[0], mask.shape[1], 1))), axis=2)
        cv2.imwrite(BMVS_PATH + f"{scene}/masked_image/{i:03d}.png", img)

    transforms = {"from_na": False,
                "w": 768,
                "h": 576,
                "aabb_scale": 1,
                "scale": 0.5,
                "offset": [0.5,0.5,0.5],
                "frames": [
                    {
                        "file_path": f"masked_image/{i:03d}.png",
                        "transform_matrix": matrices[i][1],
                        "intrinsic_matrix": matrices[i][0]
                    } for i in range(NCams)
                ]}
    
    f = open(dstFile, 'w', encoding='utf-8')
    json.dump(transforms, f, ensure_ascii=True, indent=4)

if __name__ == '__main__':

    for scene, VoxelSize, rot, bgCol in zip(scenes, voxel_size, rotations, bgColors):
        print("Preparing data for ", scene, "...")

        dest_path = "/home/btoussai/Bureau/BlendedMVS/" + scene
        camera_sphere = np.load(dest_path + "/cameras_sphere.npz")

        images = []
        masks = []

        for file in os.listdir(dest_path + "/image"):
            filename = os.path.splitext(os.fsdecode(file))[0]
            im = Image.open(dest_path + "/image/" + filename + ".png")
            width, height = im.size
            images.append((filename, width, height))

        for file in os.listdir(dest_path + "/mask"):
            filename = os.path.splitext(os.fsdecode(file))[0]
            masks.append(filename)

        images = sorted(images)
        masks = sorted(masks)

        NCAMS = len(images)

        scaleMatrices = []
        for i in range(NCAMS):
            if f"scale_mat_{i}.npy" in camera_sphere:
                scale_mat = camera_sphere[f"scale_mat_{i}.npy"]
                scaleMatrices.append(scale_mat)

        bbMax = np.array([1,1,1])
        bbMin = np.array([-1,-1,-1])



        s = np.abs(min(bbMax - bbMin))
        VolumeMinCorner=np.asarray([bbMin, bbMax]).min(0) / s
        VolumeExtents= np.abs(bbMax - bbMin) / s
        SceneRotation=(rot, 0, 0)
        SceneScale=s
        SceneTranslation=(0,0,0)

        activeCameras = [i for i in range(NCAMS)] # All
        testCameras = [i for i in range(NCAMS)] # All
        MLP_SURFACE_FEATURES = 4
        MLP_ANGULAR_FEATURES = 4
        ANGULAR_FEATURES_SH_ORDER = 4
        LATENT_CODE = True
        NUM_LODS = 5

        schedule = HyperParamsSchedule(NUM_LODS,
                                    Beta1=0.9,
                                    Beta2=0.995,
                                    MLPbeta1=0.9,
                                    MLPbeta2=0.995,
                                    PhotometricLossWeight=40.0,
                                    PhotometricLossEpsilon=0.1,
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
                            VolumeMinCorner=VolumeMinCorner, VolumeExtents=VolumeExtents, VoxelSize=VoxelSize, 
                            SceneRotation=SceneRotation, SceneScale=SceneScale, SceneTranslation=SceneTranslation,
                            activeCameras=activeCameras, testCameras=testCameras,
                            calib_file=None, dest_path=None, sequence_file=None, schedule_file=None,
                            UseBackgrounds=False, backgrounds_dir=None, SegmentationPyramidLevel=1,
                            SkipVisualHull=True, UseMasks=True, 
                            RemoveGround=False, GroundHeight=0.0, 
                            OptimizeColorCorrection=True,
                            OptimizePerCamLatentCode=LATENT_CODE,
                            OptimizeWithinLightSpots=True,
                            ExportMeshes=True,
                            ExportVolumetricData=True,
                            ExportRenders=True,
                            FrustumsLength=0.04,
                            BackgroundColor=bgCol)

        # schedule.schedules[NUM_LODS-1]["MaskCarvingReg"] = 0.25

        def writeCalib(calib_file):
            CalibrationResult = ET.Element("CalibrationResult")
            Information = ET.SubElement(CalibrationResult, "Information")
            Information.set('nbCamera', str(NCAMS))
            Information.set('units', "mm")
            Information.set('up', "+z")

            for i in range(0, NCAMS):
                cameraNode = ET.SubElement(CalibrationResult, "Camera")
                cameraNode.set("id", str(i))
                cameraNode.set("width", str(images[i][1]))
                cameraNode.set("height", str(images[i][2]))

                world_mat = camera_sphere[f"world_mat_{i}.npy"]
                scale_mat = camera_sphere[f"scale_mat_{i}.npy"]
                P = (world_mat @ scale_mat)
                K, R, T = decomposeP(P)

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
            f = open(calib_file, "w")
            f.write(xmlstr)
            f.close()

        def writeSequence(sequence_file):
            Video = ET.Element("Video")
            Information = ET.SubElement(Video, "Information")
            Information.set('nbCamera', str(NCAMS))
            Information.set('fps', f"{30}")
            Information.set('beginId', str(0))
            Information.set('endId', str(0))

            for i in range(0, NCAMS):
                cameraNode = ET.SubElement(Video, "Camera")
                cameraNode.set("id", str(i))
                cameraNode.set("path", "image")
                cameraNode.set("fileNameFormat", images[i][0] + ".png")
                cameraNode.set("mask_path", "mask")
                cameraNode.set("maskFileNameFormat", masks[i] + ".png")

            xmlstr = minidom.parseString(ET.tostring(Video)).toprettyxml(indent="   ")
            f = open(sequence_file, "w")
            f.write(xmlstr)
            f.close()

        calib_file = dest_path + "/calib.xml"
        sequence_file = dest_path + "/sequence.xml"


        writeCalib(calib_file)
        writeSequence(sequence_file)
        
        config.BackgroundColor = bgCol
        config.OptimizePerCamLatentCode = True
        config.MLP_SURFACE_FEATURES, config.MLP_ANGULAR_FEATURES, config.ANGULAR_FEATURES_SH_ORDER = (MLP_SURFACE_FEATURES, MLP_ANGULAR_FEATURES, ANGULAR_FEATURES_SH_ORDER)
        config.specialize(calib_file="calib.xml", 
                        dest_path=dest_path + "/ours", 
                        sequence_file="sequence.xml", 
                        backgrounds_dir=None,
                        schedule_file="schedule.json")
        config.set_scale_mat(scaleMatrices[0])
        config.write(dest_path + "/scene_config.txt")
        schedule.write(dest_path + "/schedule.json")

        if args.run_ours:
            proc = subprocess.run([f"{build_folder}/Headless", config.write_path, str(0), str(0)], cwd = script_path + "/../") 

        if args.run_ablations:
            for a,b,c,d in ablations:
                config.OptimizePerCamLatentCode = d
                config.MLP_SURFACE_FEATURES, config.MLP_ANGULAR_FEATURES, config.ANGULAR_FEATURES_SH_ORDER = (a,b,c)
                config.dest_path = dest_path + f"/ours_{a},{b},{c},{d}"
                config.write(dest_path + f"/sceneconfig_{a},{b},{c},{d}.txt")
                start = time.time()
                proc = subprocess.run([f"{build_folder}/Headless", config.write_path, str(0), str(0)], cwd = script_path + "/../") 
                elapsed = (time.time() - start)
                print("Total elpased time:", elapsed)
                np.savetxt(config.dest_path + "/time.txt", np.array([elapsed]))


        if args.make_neus2_config_files:
            writeNeus2TransformsAndMaskedImages(scene, NCAMS)


    class Method:
        """ A struct to encapsulate where each method writes its outputs """
        def __init__(self, name, dst_dir, mesh_name, render_dir, render_fmt="{:03d}.png", zero_based_fmt=True, eval_psnr=True, eval_chamfer=True) -> None:
            self.name = name
            self.dst_dir = dst_dir
            self.mesh_name = mesh_name
            self.render_dir = render_dir
            self.render_fmt = render_fmt
            self.zero_based_fmt = zero_based_fmt
            self.eval_psnr = eval_psnr
            self.eval_chamfer = eval_chamfer


    allMethods = {
        "Ours" : Method("Ours", "{}/ours/LOD0/", "mesh_0.ply", "renders/"),
        "Voxurf" : Method("Voxurf", "{}/voxurf/", "mesh.ply", "renders/"),
        "Neus2" : Method("Neus2", "{}/neus2/mesh/", f"15000.ply", "../renders/", render_fmt="cam-{:d}.png", zero_based_fmt=False),
    }

    if args.eval_ours_ablations:
        for a,b,c,d in ablations:
            s = f"Ours_{a},{b},{c},{d}"
            s2 = f"ours_{a},{b},{c},{d}"
            allMethods[s] = Method(s, "{}/"+s2+"/LOD0/", "mesh_0.ply", "renders/")


    if args.eval_voxurf and (args.eval_psnr or args.eval_chamfer):
        # Copy the files written by voxurf in a more convenient folder
        m = allMethods["Voxurf"]
        for scene, NCams in zip(scenes, nCamsList):
            srcply = voxurf_path + f"/scan{scene}/fine/meshes/{scene}_workdir_final.ply"
            dstply = BMVS_PATH + m.dst_dir.format(scene) + m.mesh_name
            os.makedirs(BMVS_PATH + m.dst_dir.format(scene), exist_ok=True)
            os.makedirs(BMVS_PATH + m.dst_dir.format(scene) + m.render_dir, exist_ok=True)
            if args.eval_chamfer:
                shutil.copyfile(srcply, dstply)
            if args.eval_psnr:
                for i in range(NCams):
                    srcrender = voxurf_path + f"/scan{scene}/fine/render_train_surf_last/render_{i:03d}.png"
                    dstrender = BMVS_PATH + m.dst_dir.format(scene) + m.render_dir + f"/{i:03d}.png"
                    shutil.copyfile(srcrender, dstrender)

    eval_subset = [allMethods[x] for x,y in 
                [("Ours", args.eval_ours), 
                 ("Ours_8,8,4,True", args.eval_ours_ablations), 
                ("Voxurf", args.eval_voxurf), 
                ("Neus2", args.eval_neus2)
                ] 
                if y]

    eval_subset_no_ablations = eval_subset.copy()
    eval_subset_ablations = []

    if args.eval_ours_ablations:
        eval_subset_ablations.append(allMethods["Ours"])
        for a,b,c,d in ablations:
            
            eval_subset.append(allMethods[f"Ours_{a},{b},{c},{d}"])
            eval_subset_ablations.append(allMethods[f"Ours_{a},{b},{c},{d}"])


    if args.eval_chamfer:
        pool_args = []
        for m in eval_subset:
            if not m.eval_chamfer: continue
            print("Evaluating chamfer for method " + m.name + "...")
            for scene, gtMeshPath in zip(scenes, gt_meshes):
                print("Evaluating chamfer for scene " + scene + "...")
                dstPath = BMVS_PATH + m.dst_dir.format(scene)
                testMeshPath = dstPath + m.mesh_name
                gtMeshPath = BMVS_PATH + "GT_meshes/" + gtMeshPath

                camera_sphere = np.load(BMVS_PATH + scene + "/cameras_sphere.npz")
                scaleMat = camera_sphere["scale_mat_0.npy"]

                testMeshTransform = np.linalg.inv(scaleMat) if m.name != "Neus2" else np.eye(4)
                gtMeshTransform = np.linalg.inv(scaleMat)

                pool_args.append((testMeshPath, testMeshTransform, gtMeshPath, gtMeshTransform, dstPath))
                # evalChamfer(pool_args[-1])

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


    if args.eval_psnr:
        pool_args = []
        for m in eval_subset:
            if not m.eval_psnr: continue
            print("Evaluating psnr for method " + m.name + "...")     
            for scene, NCams in zip(scenes, nCamsList):
                dstPath = BMVS_PATH + m.dst_dir.format(scene)
                gtImagesPath = BMVS_PATH + scene + "/image"
                evalMasksPath = BMVS_PATH + scene + "/mask"
                rendersPath = dstPath + m.render_dir

                pool_args.append((NCams, gtImagesPath, evalMasksPath, rendersPath, dstPath, m.render_fmt, m.zero_based_fmt))
                # evalPSNR(pool_args[-1])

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
            for scene, NCams in zip(scenes, nCamsList):
                dstPath = BMVS_PATH + m.dst_dir.format(scene)
                results[scene] = {
                    "cd0" : 1000*float(np.loadtxt(dstPath + "cd0")) if m.eval_chamfer else None,
                    "cd1" : 1000*float(np.loadtxt(dstPath + "cd1")) if m.eval_chamfer else None,
                    "dists0" : 1000*np.load(dstPath + "dists0.npy") if m.eval_chamfer else None,
                    "dists1" : 1000*np.load(dstPath + "dists1.npy") if m.eval_chamfer else None,
                    "psnrs" : np.loadtxt(dstPath + "psnrs") if m.eval_psnr else None,
                }
            evalDict[m.name] = results

        metrics_output = open(BMVS_PATH + "metrics_output.txt", "w")
        latex_metrics_output = open(BMVS_PATH + "latex_metrics_output.txt", "w")

        # Loop over the table to highlight the best row of each column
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
            # Build the detailed tables
            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (1+len(scenes)))
            table.header(["Completeness", *scenes])
            rows = [[m.name, *[evalDict[m.name][scene]["cd0"] for scene in scenes]] for m in subset if m.eval_chamfer]
            highligh_best_cols(table, rows)
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption="Per-scene average completeness", 
                                        drop_columns=[], position="htb"), file=latex_metrics_output)

            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (1+len(scenes)))
            table.header(["Accuracy", *scenes])
            rows = [[m.name, *[evalDict[m.name][scene]["cd1"] for scene in scenes]] for m in subset if m.eval_chamfer]
            highligh_best_cols(table, rows)
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption="Per-scene average accuracy", 
                                        drop_columns=[], position="htb"), file=latex_metrics_output)

            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (2+len(scenes)))
            table.header(["Chamfer", "Mean", *scenes])
            rows = [[m.name, 
                     np.mean([(evalDict[m.name][scene]["cd0"] + evalDict[m.name][scene]["cd1"])/2 for scene in scenes]),
                     *[(evalDict[m.name][scene]["cd0"] + evalDict[m.name][scene]["cd1"])/2 for scene in scenes]] for m in subset if m.eval_chamfer]
            highligh_best_cols(table, rows)
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption="Per-scene average chamfer", 
                                        drop_columns=[], position="htb"), file=latex_metrics_output)

            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(2)
            table.set_cols_align(["c"] * (2+len(scenes)))
            table.header(["PSNR", "Mean", *scenes])
            rows = [[m.name, 
                     np.mean([np.mean(evalDict[m.name][scene]["psnrs"]) for scene in scenes]),
                     *[np.mean(evalDict[m.name][scene]["psnrs"]) for scene in scenes]] for m in subset if m.eval_psnr]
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
            rows.append(["Completeness", "Accuracy", "PSNR (db)"])
            for m in subset:
                avgCD0 = np.mean([evalDict[m.name][scene]["cd0"] for scene in scenes]) if m.eval_chamfer else math.nan
                avgCD1 = np.mean([evalDict[m.name][scene]["cd1"] for scene in scenes]) if m.eval_chamfer else math.nan
                avgPSNR = np.mean([np.mean(evalDict[m.name][scene]["psnrs"]) for scene in scenes]) if m.eval_psnr else math.nan
                rows.append([avgCD0, avgCD1, avgPSNR])
            # transpose table
            rows = list(map(list, zip(*rows)))
            highligh_best_rows(table, rows, low_is_best=[True, True, False])
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption=caption, 
                                        drop_columns=[], position="htb", multicolumn_header=None), file=latex_metrics_output)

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
                    allDistances = np.sort(np.concatenate([evalDict[m.name][scene]["dists0"].flatten() for scansceneID in scenes]))
                    x = allDistances[::100]
                    if m.name == "Ours no color smoothing":
                        style = "dashed"
                    else:
                        style = "solid"
                    ax1.plot(x, np.arange(len(x)) / len(x), label=m.name, linewidth=7.5, linestyle=style)

            for m in subset:
                if m.eval_chamfer:
                    allDistances = np.sort(np.concatenate([evalDict[m.name][scene]["dists1"].flatten() for scene in scenes]))
                    x = allDistances[::100]
                    if m.name == "Ours no color smoothing":
                        style = "dashed"
                    else:
                        style = "solid"
                    ax2.plot(x, np.arange(len(x)) / len(x), label=m.name, linewidth=7.5, linestyle=style)

            plt.xlim((0.0, 1.0))
            plt.ylim((0.0, 1.0))
            ax1.set_xlabel("Completeness", fontsize=35)
            ax1.set_ylabel("Proportion", fontsize=35)
            ax2.set_xlabel("Accuracy", fontsize=35)
            legend = ax2.legend(loc="lower right", fontsize=30, labelspacing=0.05, markerfirst=False)
            plt.setp(ax1.spines.values(), linewidth=3.0)
            plt.setp(ax2.spines.values(), linewidth=3.0)
            ax1.tick_params(axis='both', which='major', labelsize=30, width=4, length=10)
            ax2.tick_params(axis='both', which='major', labelsize=30, width=4, length=10)

            fig.tight_layout()
            plt.savefig(BMVS_PATH + file + "_side_by_side.pdf", bbox_inches='tight')

            plt.close() # Resets everything

        aggregated_curves(eval_subset, "aggregated_error_curves")
