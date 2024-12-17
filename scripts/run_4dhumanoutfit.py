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
import glob
import multiprocessing
from Schedule import HyperParamsSchedule, SceneConfig

script_path = os.path.abspath(os.path.dirname(__file__))

parser = argparse.ArgumentParser(
                    prog='Run DataCube.py',
                    description='This program runs the reconstruction algorithm on given sequences of the datacube.',
                    epilog='')
parser.add_argument('buildPath', type=str, help='Path to the build folder.')
parser.add_argument('remote4DHOPath', type=str, help='Path to the dataset folder on the nas / where you downloaded it.')
parser.add_argument('local4DHOPath', type=str, help='Where to unzip the sequences and where to store the reconstructions.')
parser.add_argument('--names-list', nargs='+', default=[], help="A list of the names of the sequences to be reconstructed.")
parser.add_argument('-no-run', dest='no_run', action='store_true', help="Use this if you do not want to run the reconstruction algorithm after the unzip is complete.")

args = parser.parse_args()

build_folder = args.buildPath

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
        iterations = 1000
    elif lod == 3:
        AngularFeaturesAngularSmoothness = 2.0
        iterations = 1000
    elif lod == 2:
        AngularFeaturesAngularSmoothness = 2.0
        iterations = 1000
    elif lod == 1:
        AngularFeaturesAngularSmoothness = 3.0
        iterations = 1000
    elif lod == 0:
        learning_rates = np.array([0.01, 0.001])
        mlp_learning_rates = np.array([0.01, 0.001])
        regs_schedule = np.array([0.025])
        ColorSmoothingReg = regs_schedule
        SmoothNormalReg = 0.5*regs_schedule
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
                        RemoveGround=True, GroundHeight=0.025, 
                        OptimizeColorCorrection=True,
                        OptimizeWithinLightSpots=True,
                        ExportMeshes=True,
                        ExportVolumetricData=True,
                        ExportRenders=False)

schedule.makeTable()


for seq_folder in args.names_list:

    person = seq_folder.split('-')[0]

    remote4DHOPath = args.remote4DHOPath + "/" + person + "/" + seq_folder
    local4DHOPath = args.local4DHOPath + "/" + person + "/" + seq_folder

    tree = ET.parse(remote4DHOPath + "/" + "dataset.xml")
    root = tree.getroot()

    mask=None
    calibration=None
    BKG=None
    nbCam=None
    framerate=None

    def rec(parent):

        global mask, calibration, BKG, nbCam, framerate
        if parent.tag == "downloadables":
            mask = parent.find("MASKED").text
            calibration = parent.find("calibration").text
            BKG = parent.find("BKG").text
        if parent.tag == "nbCamera":
            nbCam = int(parent.text)
        if parent.tag == "framerate":
            framerate = int(parent.text)
        for child in parent:
            rec(child)

    rec(root)

    calib_src = remote4DHOPath + "/" + calibration
    images_src = remote4DHOPath + "/" + mask
    backgrounds_src = remote4DHOPath + "/" + BKG
    backgrounds_src = os.path.realpath(backgrounds_src)
    backgrounds_src = backgrounds_src.split(".zip")[0]
    backgrounds_src = backgrounds_src.rsplit("-", 1)
    backgrounds_src = backgrounds_src[0] + backgrounds_src[1] + "_precalc.zip"

    calib_dest = local4DHOPath + "/" + calibration
    images_dest = local4DHOPath + "/" + mask
    backgrounds_dest = local4DHOPath + "/" + BKG

    beginID = images_dest.split(".zip")[0].split("_")[-2]
    endID = images_dest.split(".zip")[0].split("_")[-1]

    try:
        os.makedirs(local4DHOPath)
    except FileExistsError:
        print(local4DHOPath + " already exists")

    def copy(src: str, dst: str, options:str = ""):
        if not os.path.isfile(dst):
            print("Copying " + src + " to " + dst)
            if not dst.endswith(".zip"):
                os.system(f'cp {options} {src} {dst}') 
            else:
                dir = dst.split(".zip", 1)[0]
                os.system(f'cp {options} {src} {dst} ; unzip {dst} -d {dir}')
        else:
            print(src + " already exists")   

    copy(calib_src, calib_dest)
    copy(images_src, images_dest)
    copy(backgrounds_src, backgrounds_dest)

    backgrounds_dir = backgrounds_dest.split(".zip")[0]
    rgb_images_folder = images_dest.split(".zip")[0]
    sequence_file = rgb_images_folder + "/MaskedImages/sequence.xml"
    calib_file = calib_dest.split(".zip")[0]

    def writeSequence(sequence_file):
        Video = ET.Element("Video")
        Information = ET.SubElement(Video, "Information")
        Information.set('nbCamera', str(nbCam))
        Information.set('fps', f"{framerate}")
        Information.set('beginId', beginID)
        Information.set('endId', endID)

        for i in range(0, nbCam):
            cameraNode = ET.SubElement(Video, "Camera")
            cameraNode.set("id", str(i+1))
            cameraNode.set("path", "cam-{:03d}".format(i+1))
            cameraNode.set("fileNameFormat", "img-%06d.png")

        xmlstr = minidom.parseString(ET.tostring(Video)).toprettyxml(indent="   ")
        f = open(sequence_file, "w")
        f.write(xmlstr)
        f.close()

    writeSequence(sequence_file)
    config.specialize(calib_file=calib_file, 
                            dest_path=local4DHOPath, 
                            sequence_file=sequence_file, 
                            backgrounds_dir=backgrounds_dir,
                            schedule_file=local4DHOPath + "/schedule.json")
    config.write(local4DHOPath + "/scene_config.txt")
    schedule.write(local4DHOPath + "/schedule.json")


    if not args.no_run:
        sceneconfig_path = local4DHOPath + ("/scene_config.txt")
        subprocess.run([f"{build_folder}/Headless", f"{sceneconfig_path}", beginID, endID], 
                       cwd = build_folder + "/../") 


