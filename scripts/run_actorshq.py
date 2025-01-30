import xml.etree.cElementTree as ET
from xml.dom import minidom
import json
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
import time
from colormap import Colormap
from scipy.spatial.transform import Rotation as scipy_rot
import tqdm
from collections import defaultdict

from evalPSNR import computePSNRArrays
from Schedule import HyperParamsSchedule, SceneConfig

script_path = os.path.abspath(os.path.dirname(__file__))

parser = argparse.ArgumentParser(
                    prog='Run ActorsHQ.py',
                    description='',
                    epilog='')
parser.add_argument('buildPath', type=str, help='Path to the build folder.')
parser.add_argument('actors_hq_path', type=str, help='Path to the complete actorshq dataset')
parser.add_argument('dataset_path', type=str, help='Path where to extract a subset of the dataset')
parser.add_argument('-prepare_files', dest='prepare_files', action='store_true', help="")
parser.add_argument('-prepare_neus2_files', dest='prepare_neus2_files', action='store_true', help="")

parser.add_argument('-run_ours', dest='run_ours', action='store_true', help="")

parser.add_argument('-eval_psnr', dest='eval_psnr', action='store_true', help="")

parser.add_argument('-eval_ours', dest='eval_ours', action='store_true', help="")
parser.add_argument('-eval_voxurf', dest='eval_voxurf', action='store_true', help="")
parser.add_argument('-eval_neus2', dest='eval_neus2', action='store_true', help="")

parser.add_argument('-gen_tables', dest='gen_tables', action='store_true', help="Generate tables. Eval must have been called on all methods.")

args = parser.parse_args()

sequences_src = [ f"Actor{i:02d}/Sequence{j}" for j in range(1,3) for i in range(1,9) if (i,j) not in [(2,2), (3,2), (7,2)]]
sequences_dst = [ f"Actor{i:02d}Sequence{j}" for j in range(1,3) for i in range(1,9) if (i,j) not in [(2,2), (3,2), (7,2)]]

build_folder = os.path.join(args.buildPath, '')

# Path to the complete actorshq dataset
actors_hq_path = os.path.join(args.actors_hq_path, '')

# Path where to extract a subset of the dataset
dataset_path = os.path.join(args.dataset_path, '')


voxurf_path = "/home/btoussai/Bureau/Voxurf/logs/actorshq/workdir/"


def readAABB(path):
    data = []
    file = open(path)
    for line in file:
        if line.startswith("frame_number"):
            continue #skip the first line
        data.append(np.array([float(f) for f in line.split(',')]))
    data = np.array(data)


    min_x = np.min(data[:, 1])
    min_y = np.min(data[:, 2])
    min_z = np.min(data[:, 3])
    max_x = np.max(data[:, 4])
    max_y = np.max(data[:, 5])
    max_z = np.max(data[:, 6])

    c0 = np.array([min_x, min_y, min_z])
    c1 = np.array([max_x, max_y, max_z])

    center = (c0 + c1) * 0.5
    scale = np.max((c1 - c0))

    return center, scale

def read_light_spots(dir):
    spots_data = defaultdict(list)
    with open(dir + "/light_annotations.csv") as file:
        lines = [line.split(',') for line in file]
        for l in lines[1:]:
            spots_data[l[0]].append([int(s) for s in l[1:]])
    return spots_data

def writeCalib(nbCam, data, center, scale, dest):
    CalibrationResult = ET.Element("CalibrationResult")
    Information = ET.SubElement(CalibrationResult, "Information")
    Information.set('nbCamera', str(nbCam))
    Information.set('units', "mm")
    Information.set('up', "+z")

    cams2rotate = []

    for i in range(1, nbCam+1):
        cameraNode = ET.SubElement(CalibrationResult, "Camera")
        cameraNode.set("id", str(i))

        name, width, height, rx, ry, rz, tx, ty, tz, fx, fy, px, py = data[i]

        R = scipy_rot.from_rotvec((float(rx), float(ry), float(rz))).as_matrix()
        C = [float(tx), float(ty), float(tz)]
        C = ((C - center) / scale)
        R = R.T
        T = -R @ C

        cams2rotate.append(height > width)
        if height > width:
            # rotate the camera
            fx, fy = float(fy), float(fx)
            px, py = 1 - float(py), float(px)
            width, height = int(height), int(width)
            r = np.array([[0,-1,0], [1,0,0], [0,0,1]])
            R = r @ R
            T = r @ T

        cameraNode.set("width", str(width))
        cameraNode.set("height", str(height))

        K = np.array([
            float(fx) * float(width),          0,     float(px) * float(width),
            0,  float(fy) * float(height),     float(py) * float(height),
            0,          0,             1,
        ])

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
    f = open(dest, "w")
    f.write(xmlstr)
    f.close()
    return cams2rotate

def writeSequence(nbCam, dest):
    Video = ET.Element("Video")
    Information = ET.SubElement(Video, "Information")
    Information.set('nbCamera', str(nbCam))
    Information.set('fps', "30")
    Information.set('beginId', "0")
    Information.set('endId', "0")

    for i in range(1, nbCam+1):
        cameraNode = ET.SubElement(Video, "Camera")
        cameraNode.set("id", str(i))
        cameraNode.set("path", "rgbs1x/")
        cameraNode.set("fileNameFormat", "{:03d}.png".format(i))
        cameraNode.set("mask_path", "masks1x")
        cameraNode.set("maskFileNameFormat", "{:03d}.png".format(i))

    xmlstr = minidom.parseString(ET.tostring(Video)).toprettyxml(indent="   ")
    f = open(dest, "w")
    f.write(xmlstr)
    f.close()

NCams = 160
BG_GREY_LEVEL = 0

def make_images(mask, img, dst_mask, dst_img, dst_eval_mask, rotate, spots):
    m = cv2.imread(mask)[:,:,0]
    n = cv2.imread(img)
    n[m < 125] = BG_GREY_LEVEL
    if rotate:
        m = cv2.rotate(m, cv2.ROTATE_90_CLOCKWISE)
        n = cv2.rotate(n, cv2.ROTATE_90_CLOCKWISE)

    h, w = m.shape # get current shape
    cv2.imwrite(dst_mask, m)
    cv2.imwrite(dst_img, n)

    kernel = np.ones((7, 7), np.uint8) 
    m = cv2.erode(m, kernel, iterations=2) 
    for circle in spots:
        x, y, r = circle
        if rotate:
            x, y = w - 1 - y, x
        
        square = m[max(y-r//2,0):min(y+r//2, h-1), max(x-r//2,0):min(x+r//2, w-1)]
        if not np.all(square != 0):
            cv2.circle(m, (x, y), r, color=0, thickness=-1)

    cv2.imwrite(dst_eval_mask, m)

def prepareFiles():
    for sequence_src, sequence_dst in zip(sequences_src, sequences_dst):
        os.makedirs(dataset_path + sequence_dst, exist_ok=True)
        os.makedirs(dataset_path + sequence_dst + "/masks1x", exist_ok=True)
        os.makedirs(dataset_path + sequence_dst + "/rgbs1x", exist_ok=True)
        os.makedirs(dataset_path + sequence_dst + "/eval_masks", exist_ok=True)

        frame = 1000
        copyFiles = True
        if copyFiles:
            for i in range(1, NCams+1):
                print("Copying ", sequence_src, " frame", i)
                shutil.copyfile(actors_hq_path + sequence_src + f"/1x/masks/Cam{i:03d}/Cam{i:03d}_mask{frame:06d}.png", dataset_path + sequence_dst + f"/masks1x/raw_{i:03d}.png")
                shutil.copyfile(actors_hq_path + sequence_src + f"/1x/rgbs/Cam{i:03d}/Cam{i:03d}_rgb{frame:06d}.jpg", dataset_path + sequence_dst + f"/rgbs1x/raw_{i:03d}.jpg")

        data = []
        with open(actors_hq_path + sequence_src + "/1x/calibration.csv") as file:
            data = [line.split(',') for line in file]

        center, scale = readAABB(actors_hq_path + sequence_src + "/aabbs.csv")
        cams2rotate = writeCalib(NCams, data, center, scale, dataset_path + sequence_dst + "/calib.xml")
        writeSequence(NCams, dataset_path + sequence_dst + "/sequence.xml")

        spots = read_light_spots(actors_hq_path + sequence_src + "/1x/")

        pool_args = []
        for i in range(1, NCams+1):
            mask = dataset_path + sequence_dst + f"/masks1x/raw_{i:03d}.png"
            src = dataset_path + sequence_dst + f"/rgbs1x/raw_{i:03d}.jpg"
            dst_mask = dataset_path + sequence_dst + f"/masks1x/{i:03d}.png"
            dst_img = dataset_path + sequence_dst + f"/rgbs1x/{i:03d}.png"
            dst_eval_mask = dataset_path + sequence_dst + f"/eval_masks/{i:03d}.png"
            pool_args.append((mask, src, dst_mask, dst_img, dst_eval_mask, cams2rotate[i-1], spots[f"Cam{i:03d}"]))

        print("Processing images for sequence", sequence_dst)
        with multiprocessing.Pool(processes=48) as pool:
            pool.starmap(make_images, pool_args)

if args.prepare_files:
    prepareFiles()

def readCalib(calibFile):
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


def writeNeus2TransformsAndMaskedImages(scene, NCams):
    """ Write a transforms.json file for neus2 """
    calibFile = dataset_path + f"{scene}/calib.xml"
    dstFile = dataset_path + f"{scene}/transforms.json"
    root = ET.parse(calibFile).getroot()
    G4x4 = np.eye(4)

    downscale = 2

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
        K = K / downscale
        K[2,2]=1.0
        K4x4[:3,:3] = K
        K4x4 = K4x4.tolist()
        M = M.tolist()
        matrices.append((K4x4, M))


    os.makedirs(dataset_path + f"{scene}/masked_image", exist_ok=True)


    # NeuS2 expects to have the masks in the alpha channel
    for i in range(1,NCams+1):
        img = cv2.imread(dataset_path + f"{scene}/rgbs1x/{i:03d}.png")
        mask = cv2.imread(dataset_path + f"{scene}/masks1x/{i:03d}.png")
        img = np.concatenate((img, mask[:,:,0].reshape((mask.shape[0], mask.shape[1], 1))), axis=2)
        if downscale != 1.0:
            img = cv2.resize(img, None, fx= 1.0/downscale, fy= 1.0/downscale, interpolation= cv2.INTER_AREA)
        cv2.imwrite(dataset_path + f"{scene}/masked_image/{i:03d}.png", img)

    transforms = {"from_na": False,
                "w": 4088//downscale,
                "h": 2990//downscale,
                "aabb_scale": 1.0,
                "scale": 1.0,
                "offset": [0.5,0.55,0.5],
                "frames": [
                    {
                        "file_path": f"masked_image/{i+1:03d}.png",
                        "transform_matrix": matrices[i][1],
                        "intrinsic_matrix": matrices[i][0]
                    } for i in range(NCams)
                ]}
    
    f = open(dstFile, 'w', encoding='utf-8')
    json.dump(transforms, f, ensure_ascii=True, indent=4)

def evalPSNR(rendersPath, rendersFormat, gtImagesPath, evalMasksPath,
                dstPath):
    psnrs = [0 for _ in range(NCams)]

    for i in range(NCams):
        gtImg = cv2.imread(gtImagesPath + f"/{i+1:03d}.png")
        maskImg = cv2.imread(evalMasksPath + f"/{i+1:03d}.png")
        testImg = cv2.imread(rendersPath + rendersFormat.format(i+1))
        if testImg.shape[:2] != gtImg.shape[:2]:
            testImg = cv2.resize(testImg, (gtImg.shape[1], gtImg.shape[0]))

        psnrs[i] = computePSNRArrays(gtImg, maskImg, testImg, rendersPath + f"/diff-{i+1:03d}.png")
        gtImg[maskImg == 0] = 0
        testImg[maskImg == 0] = 0

    np.savetxt(dstPath + "psnrs", np.array(psnrs))

def main():
    activeCameras = [i for i in range(NCams)] # All
    testCameras = [i for i in range(NCams)] # All
    MLP_SURFACE_FEATURES = 4
    MLP_ANGULAR_FEATURES = 4
    ANGULAR_FEATURES_SH_ORDER = 4
    NUM_LODS = 7
    VoxelSize = .5

    def getSchedule(lod):
        learning_rates = np.array([0.05, 0.025])
        mlp_learning_rates = np.array([0.01, 0.01])
        regs_schedule = np.array([0.1, 0.05])
        SmoothNormalReg = 0.0
        density=np.array([10, 15])
        batch_size = 8
        AllocationLimit = 2.0
        
        if lod == 6:
            iterations = 500
            AngularFeaturesAngularSmoothness = 2
        elif lod == 5:
            iterations = 1000
            AngularFeaturesAngularSmoothness = 2
        elif lod == 4:
            iterations = 1500
            AngularFeaturesAngularSmoothness = 2
        elif lod == 3:
            iterations = 1500
            AngularFeaturesAngularSmoothness = 2
        elif lod == 2:
            iterations = 1000
            AngularFeaturesAngularSmoothness = 3
            SmoothNormalReg = 0.25*regs_schedule
        elif lod == 1:
            batch_size = 4
            iterations = 1000
            AngularFeaturesAngularSmoothness = 4
            learning_rates = np.array([0.01, 0.0025])
            mlp_learning_rates = np.array([0.01, 0.001])
            regs_schedule = np.array([0.025])
            SmoothNormalReg = 0.5*regs_schedule
            density=np.array([10, 20])
            AllocationLimit = 1.5
        elif lod == 0:
            batch_size = 4
            iterations = 500
            AngularFeaturesAngularSmoothness = 4
            learning_rates = np.array([0.01, 0.001])
            mlp_learning_rates = 0.001
            regs_schedule = np.array([0.025])
            SmoothNormalReg = 1.0*regs_schedule
            density=np.array([15, 20])
            AllocationLimit = 1.5

        S = dict(LearningRate=learning_rates, 
                MLPLearningRate=mlp_learning_rates,
                TSDFSmoothingReg=2.0*regs_schedule, 
                EikonalReg=0.5*regs_schedule, 
                FeaturesLaplacianReg=0.25*regs_schedule, 
                SmoothNormalReg=SmoothNormalReg, 
                ColorSmoothingReg=0.0,
                AngularFeaturesSpatialSmoothness= 4*regs_schedule,
                AngularFeaturesAngularSmoothness = AngularFeaturesAngularSmoothness,
                batch_size=batch_size,
                iterations=iterations,
                density=density,
                AllocationLimit=AllocationLimit)
        return S


    schedule = HyperParamsSchedule(NUM_LODS,
                                Beta1=0.9,
                                Beta2=0.995,
                                MLPbeta1=0.9,
                                MLPbeta2=0.995,
                                PhotometricLossWeight=40.0,
                                PhotometricLossEpsilon=1.0,
                                **getSchedule(6),
                                EnvmapSmoothness=0.0,
                                EnvmapEikonal=0.0,
                                ColorCorrectSmoothnessReg=10.0,
                                MaskReg=0.0,
                                MaskCarvingReg=0.25,
                                NonStickReg=0.0,
                                BinarizationReg2D=0.0,
                                BinarizationReg3D=0.0,
                                GaussianSigma=0.8,
                                MinStepSize=0.2,
                                MaxStepSize=0.85)


    schedule.addLOD(LOD=5, **getSchedule(5), ColorCorrectSmoothnessReg=4.0)
    schedule.addLOD(LOD=4, **getSchedule(4))
    schedule.addLOD(LOD=3, **getSchedule(3))
    schedule.addLOD(LOD=2, **getSchedule(2), MaskCarvingReg=0.0)
    schedule.addLOD(LOD=1, **getSchedule(1))
    schedule.addLOD(LOD=0, **getSchedule(0))

    config = SceneConfig(num_lods=NUM_LODS, 
                        MLP_SURFACE_FEATURES=MLP_SURFACE_FEATURES, 
                        MLP_ANGULAR_FEATURES=MLP_ANGULAR_FEATURES,
                        ANGULAR_FEATURES_SH_ORDER=ANGULAR_FEATURES_SH_ORDER,
                            VolumeMinCorner=(-0.75, -1.15, -0.75), VolumeExtents=(1.5, 2.0, 1.5), VoxelSize=VoxelSize, 
                            SceneRotation=(0, 0, 0), SceneScale=.6, SceneTranslation=(0,0,-0.1),
                            calib_file=None, dest_path=None, sequence_file=None, schedule_file=None,
                            activeCameras=activeCameras, testCameras=testCameras,
                            UseBackgrounds=False, backgrounds_dir=None, SegmentationPyramidLevel=2,
                            SkipVisualHull=True, UseMasks=True, 
                            RemoveGround=False, GroundHeight=0.0, 
                            OptimizeColorCorrection=True,
                            OptimizeWithinLightSpots=True,
                            ExportMeshes=True,
                            ExportVolumetricData=True,
                            ExportRenders=True,
                            FrustumsLength=0.35,
                            BackgroundColor=(BG_GREY_LEVEL/255.0, BG_GREY_LEVEL/255.0, BG_GREY_LEVEL/255.0, 1))

    schedule.makeTable()

    for sequence in sequences_dst:
        print(f"Processing sequence {sequence}...")

        if args.prepare_neus2_files:
            writeNeus2TransformsAndMaskedImages(sequence, 160)

        config.specialize(calib_file="calib.xml", 
                                dest_path=dataset_path + sequence + "/ours", 
                                sequence_file="sequence.xml", 
                                backgrounds_dir=None,
                                schedule_file="schedule.json")
        config.write(dataset_path + sequence + "/sceneconfig.txt")
        schedule.write(dataset_path + sequence + "/schedule.json")

        if args.run_ours:
            sceneconfig_path = dataset_path + sequence + "/sceneconfig.txt"
            start = time.time()
            proc = subprocess.run([f"{build_folder}/Headless", sceneconfig_path, str(0), str(0)], cwd = script_path + "/../") 
            elapsed = (time.time() - start)
            print("Total elpased time:", elapsed)
            np.savetxt(config.dest_path + "/time.txt", np.array([elapsed]))

    class Method:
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
        "Ours r8" : Method("Ours r8", "{}/ours/LOD3/", "mesh_0.ply", "renders/", np.eye(4), True, True),
        "Voxurf" : Method("Voxurf", "{}/voxurf/", "mesh.ply", "renders/", np.eye(4), True, True),
        "Neus2" : Method("Neus2", "{}/neus2/mesh/", f"15000.ply", "../renders/", np.eye(4), True, True),
    }


    if args.eval_voxurf:
        # Copy the files written by voxurf in a more convenient folder
        m = allMethods["Voxurf"]
        for sequence in sequences_dst:
            srcply = voxurf_path + f"/scan{sequence}/fine/meshes/{sequence}_workdir_final.ply"
            dstply = dataset_path + m.dst_dir.format(sequence) + m.mesh_name
            os.makedirs(dataset_path + m.dst_dir.format(sequence), exist_ok=True)
            os.makedirs(dataset_path + m.dst_dir.format(sequence) + m.render_dir, exist_ok=True)
            shutil.copyfile(srcply, dstply)
            for i in range(NCams):
                srcrender = voxurf_path + f"/scan{sequence}/fine/render_train_surf_last/render_{i:03d}.png"
                dstrender = dataset_path + m.dst_dir.format(sequence) + m.render_dir + f"/{i+1:03d}.png"
                shutil.copyfile(srcrender, dstrender)

    eval_subset = [allMethods[x] for x,y in [
                    ("Ours", args.eval_ours), 
                    ("Ours r2", args.eval_ours), 
                    ("Ours r4", args.eval_ours), 
                    ("Ours r8", args.eval_ours), 
                    ("Voxurf", args.eval_voxurf),
                    ("Neus2", args.eval_neus2),
                    ] 
                if y]

    if args.eval_psnr:
                
        pool_args = []
        for m in eval_subset:
            if not m.eval_psnr: continue
            for sequence in sequences_dst:
                print("Evaluating psnr for sequence " + sequence + "...")    
                dstPath = dataset_path + m.dst_dir.format(sequence)
                gtImagesPath = dataset_path + sequence + "/rgbs1x/"
                evalMasksPath = dataset_path + sequence + "/eval_masks/"
                rendersPath = dstPath + m.render_dir
                rendersFormat = "/cam-{:d}.png" if m.name=="Neus2" else "/{:03d}.png" 
                pool_args.append((rendersPath, rendersFormat, gtImagesPath, evalMasksPath, dstPath))
        
        if len(pool_args) > 0:
            with multiprocessing.Pool(40) as pool:
                pool.starmap(evalPSNR, pool_args)

    if args.gen_tables:

        evalDict = {}
        for m in eval_subset:
            results = {}
            for sequence in sequences_dst:
                dstPath = dataset_path + m.dst_dir.format(sequence)
                try:
                    results[sequence] = {
                        "psnrs" : np.loadtxt(dstPath + "psnrs") if m.eval_psnr else None
                    }
                except FileNotFoundError:
                    print("Could not find metrics in folder", dstPath)
            evalDict[m.name] = results

        metrics_output = open(dataset_path + "metrics_output.txt", "w")
        latex_metrics_output = open(dataset_path + "latex_metrics_output.txt", "w")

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

        def highligh_best_rows(table, rows, low_is_best=True, skip_cols=1, skip_rows=0, prec=2):
            R, C = len(rows), len(rows[0]) 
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
                        rows[j][i] = "\\textbf{{{val:.{prec}f}}}".format(val=val, prec=prec)
                    elif i==second_best:
                        rows[j][i] = "\\underline{{{val:.{prec}f}}}".format(val=val, prec=prec)
                    else:
                        rows[j][i] = "{val:.{prec}f}".format(val=val, prec=prec)
            
            for j in range(R):
                table.add_row(rows[j])


        table = Texttable(0)
        table.set_max_width(0)
        table.set_precision(2)
        table.set_cols_align(["c"] * (2+len(sequences_dst)))
        table.header(["PSNR", "Mean", *sequences_dst])
        rows = [[m.name, 
                np.mean([np.mean(evalDict[m.name][sequence]["psnrs"]) for sequence in sequences_dst]),
                *[np.mean(evalDict[m.name][sequence]["psnrs"]) for sequence in sequences_dst]] for m in eval_subset if m.eval_psnr]
        highligh_best_cols(table, rows, low_is_best=False)
        print(table.draw(), file=metrics_output)
        print(latextable.draw_latex(table, caption="Per-scene average PSNR", 
                                    drop_columns=[], position="htb", multicolumn_header=None), file=latex_metrics_output)


        # Aggregate table
        def aggregate_table(subset, caption):
            table = Texttable(0)
            table.set_max_width(0)
            table.set_precision(3)
            table.set_cols_align(["c"] * (1+len(subset)))
            table.header(["Metrics", *[m.name for m in subset]])
            rows = []
            rows.append(["PSNR"])
            for m in subset:
                avgPSNR = np.mean([np.mean(evalDict[m.name][sequence]["psnrs"]) for sequence in sequences_dst]) if m.eval_psnr else math.nan
                # avgSSIM = np.mean([np.mean(evalDict[m.name][sequence]["ssims"]) for sequence in sequences_dst]) if m.eval_psnr else math.nan
                # avgLPIPS = np.mean([np.mean(evalDict[m.name][sequence]["lpipss"]) for sequence in sequences_dst]) if m.eval_psnr else math.nan
                rows.append([avgPSNR])
            # transpose table
            rows = list(map(list, zip(*rows)))
            highligh_best_rows(table, rows, low_is_best=[False, False, True], prec=3)
            print(table.draw(), file=metrics_output)
            print(latextable.draw_latex(table, caption=caption, 
                                        drop_columns=[], position="htb", multicolumn_header=None), file=latex_metrics_output)


        aggregate_table(eval_subset, "Aggregated metrics over all scenes")

if __name__ == '__main__':
    main()