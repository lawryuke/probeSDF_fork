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
parser.add_argument('buildPath', type=str, help='Path to the build folder')
parser.add_argument('remoteDatacubePath', type=str, help='Path to the datacube folder on the nas')
parser.add_argument('localDatacubePath', type=str, help='Where to download the sequence')
parser.add_argument('--names-list', nargs='+', default=[], help="Name of the sequences to be reconstructed")
parser.add_argument('-no-run', dest='no_run', action='store_true', help="Use this if you do not want to run the reconstruction algorithm after the download is complete")
parser.add_argument('-raw', dest='raw', action='store_true', help="Use this to use raw images and backgrounds")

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
    regs_schedule = np.array([0.025])
    ColorSmoothingReg = 0.0
    SmoothNormalReg = 0.0
    density=np.array([10, 15])
    
    if lod == 4:
        iterations = 1000
    elif lod == 3:
        iterations = 1000
    elif lod == 2:
        iterations = 1000
    elif lod == 1:
        iterations = 1000
    elif lod == 0:
        learning_rates = np.array([0.01, 0.001])
        mlp_learning_rates = np.array([0.01, 0.001])
        regs_schedule = np.array([0.025])
        ColorSmoothingReg = regs_schedule
        SmoothNormalReg = 0.25*regs_schedule
        iterations = 500

    S = dict(LearningRate=learning_rates, 
            MLPLearningRate=mlp_learning_rates,
            TSDFSmoothingReg=0.5*regs_schedule, 
            EikonalReg=0.25*regs_schedule, 
            FeaturesLaplacianReg=0.5*regs_schedule, 
            SmoothNormalReg=SmoothNormalReg, 
            ColorSmoothingReg=ColorSmoothingReg,
            AngularFeaturesSpatialSmoothness=4*regs_schedule,
            batch_size=4,
            iterations=iterations,
            density=density)
    return S


schedule = HyperParamsSchedule(NUM_LODS,
                            Beta1=0.9,
                            Beta2=0.995,
                            MLPbeta1=0.9,
                            MLPbeta2=0.995,
                            PhotometricLossWeight=40.0,
                            PhotometricLossEpsilon=0.025,
                            **getSchedule(4),
                            AngularFeaturesAngularSmoothness=0.0,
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
                            AllocationLimit=1.75)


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


def unpack_raw(src, dst, begin, end):
    subprocess.run([f"{build_folder}/mraw2img", src, dst, str(begin), str(end)]) 

def average_bg(src, dst):
    images = []
    for f in glob.glob(pathname=src + "/*.png", recursive=True):
        img = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        images += [img]
    avg = np.mean(images, axis=0).astype(np.uint8)
    cv2.imwrite(dst, avg)

def make_silhouettes(src, dst):
    for f in glob.glob(pathname=src + "/*.png", recursive=True):
        img_name = os.path.basename(f)
        img = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        binary_img = np.zeros_like(img)
        binary_img[img > 0] = 255
        cv2.imwrite(dst + "/" + img_name, binary_img)



for seq_folder in args.names_list:

    person = seq_folder.split('-')[0]

    datacube_path = args.remoteDatacubePath + "/" + person + "/" + seq_folder
    dest_path = args.localDatacubePath + "/" + person + "/" + seq_folder

    tree = ET.parse(datacube_path + "/" + "dataset.xml")
    root = tree.getroot()

    mask=None
    calibration=None
    BKG=None
    nbCam=None
    framerate=None
    MRAW=None
    BKG_MRAW=None

    def rec(parent):

        global mask, calibration, BKG, nbCam, framerate, MRAW, BKG_MRAW
        if parent.tag == "downloadables":
            mask = parent.find("MASKED").text
            calibration = parent.find("calibration").text
            BKG = parent.find("BKG").text
        if parent.tag == "nbCamera":
            nbCam = int(parent.text)
        if parent.tag == "framerate":
            framerate = int(parent.text)
        if parent.tag == "MRAW":
            MRAW = parent.text
        if parent.tag == "BKG_MRAW":
            BKG_MRAW = parent.text
        for child in parent:
            rec(child)

    rec(root)

    calib_src = datacube_path + "/" + calibration
    images_src = datacube_path + "/" + mask
    backgrounds_src = datacube_path + "/" + BKG
    backgrounds_src = os.path.realpath(backgrounds_src)
    backgrounds_src = backgrounds_src.split(".zip")[0]
    backgrounds_src = backgrounds_src.rsplit("-", 1)
    backgrounds_src = backgrounds_src[0] + backgrounds_src[1] + "_precalc.zip"

    calib_dest = dest_path + "/" + calibration
    images_dest = dest_path + "/" + mask
    backgrounds_dest = dest_path + "/" + BKG

    images_raw_src = datacube_path + "/" + MRAW
    images_raw_dest = dest_path + "/" + MRAW
    backgrounds_raw_src = datacube_path + "/" + BKG_MRAW
    backgrounds_raw_dest = dest_path + "/" + BKG_MRAW

    beginID = images_dest.split(".zip")[0].split("_")[-2]
    endID = images_dest.split(".zip")[0].split("_")[-1]

    try:
        os.makedirs(dest_path)
    except FileExistsError:
        print(dest_path + " already exists")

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
    if args.raw:
        copy(images_raw_src, images_raw_dest)
        copy(backgrounds_raw_src, backgrounds_raw_dest)

        def unpack_raw_images(f):
            camera_name = f[-8:-5]
            f2 = images_raw_dest[0:-4] + "/MaskedImages/cam-"+camera_name
            f3 = images_raw_dest[0:-4] + "/MaskedSilhouettes/cam-"+camera_name

            try:
                os.makedirs(f2)
                unpack_raw(f, f2+"/img-%06d.png", -1, -1)
                os.makedirs(f3)
                make_silhouettes(f2, f3)
            except FileExistsError:
                print(f2 + " already exists")

        def unpack_raw_backgrounds(f):
            camera_name = f[-8:-5]
            f2 = backgrounds_raw_dest[0:-4] + "/cam-"+camera_name
            try:
                os.makedirs(f2)
                unpack_raw(f, f2+"/cam-%06d.png", -1, -1)
                average_bg(f2, backgrounds_raw_dest[0:-4] + "/cam-{:d}.png".format(int(camera_name)))
            except FileExistsError:
                print(f2 + " already exists")


        pool = multiprocessing.Pool()
        pool.map(unpack_raw_images, glob.glob(pathname=images_raw_dest[0:-4] + "/**/*.mraw", recursive=True))
        pool.map(unpack_raw_backgrounds, glob.glob(pathname=backgrounds_raw_dest[0:-4] + "/**/*.mraw", recursive=True))

    else:
        copy(images_src, images_dest)
        copy(backgrounds_src, backgrounds_dest)

    backgrounds_dir = backgrounds_dest.split(".zip")[0]
    rgb_images_folder = images_dest.split(".zip")[0]
    sequence_file = rgb_images_folder + "/MaskedImages/sequence.xml"
    backgrounds_dir_raw = backgrounds_raw_dest[0:-4]
    sequence_file_raw = images_raw_dest[0:-4] + "/MaskedImages/sequence.xml"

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
                            dest_path=dest_path, 
                            sequence_file=sequence_file, 
                            backgrounds_dir=backgrounds_dir,
                            schedule_file=dest_path + "/schedule.json")
    config.write(dest_path + "/scene_config.txt")
    schedule.write(dest_path + "/schedule.json")


    if not args.no_run:
        sceneconfig_path = dest_path + ("/scene_config.txt")
        subprocess.run([f"{build_folder}/Headless", f"{sceneconfig_path}", beginID, endID], 
                       cwd = build_folder + "/../") 


