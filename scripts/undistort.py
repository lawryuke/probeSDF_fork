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



""" This module undisorts an image having a 4dv calibration to an image without distortion"""

import cv2
import numpy as np

def toPixels(ndc, fx, fy, cx, cy, k1, k2, cx_dist, cy_dist, distort):
    x = ndc[:,:, 0]
    y = ndc[:,:, 1]

    x = fx * x + cx
    y = fy * y + cy

    if distort:
        dx = (x - cx_dist) / 1000.0
        dy = (y - cy_dist) / 1000.0
        r2 = dx**2 + dy**2
        l = 1.0 + r2 * (k1 + r2 * k2)
        x = cx_dist + dx * l * 1000.0
        y = cy_dist + dy * l * 1000.0

    return np.stack((x, y), axis=2)



def toNDC(pixels, fx, fy, cx, cy, k1, k2, cx_dist, cy_dist, undist):
    x = pixels[:,:, 0]
    y = pixels[:,:, 1]
    if undist:
        dxl = x - cx_dist
        dyl = y - cy_dist

        rd = np.sqrt(dxl*dxl + dyl*dyl) / 1000.0
        ru = rd
        for _ in range(10): # Newton's method
            ru2 = ru*ru
            ru3 = ru2*ru
            ru4 = ru2*ru2
            f = ru * (1.0 + k1*ru2 + k2*ru4) - rd
            fprime = 1.0 + 3.0*k1*ru2 + 4.0*k2*ru3
            ru = ru - f / fprime
        
        x = cx_dist + dxl * ru / np.maximum(rd, 1.0E-6)
        y = cy_dist + dyl * ru / np.maximum(rd, 1.0E-6)
    
    x = (x - cx) / fx
    y = (y - cy) / fy

    return np.stack((x, y), axis=2)


def undistImage(args):
    srcPath, dstPath, calib = args
    fx, fy, cx, cy, k1, k2, cx_dist, cy_dist = calib

    # h, w, c order !
    src = cv2.imread(srcPath)
    dst = np.zeros_like(src)

    h, w, c = src.shape

    # coords of the pixel centers
    x = np.arange(0, w) + 0.5
    y = np.arange(0, h) + 0.5
    x, y = np.meshgrid(x, y)

    pixels = np.stack((x, y), axis=2)

    # unproject without distortion
    ndc = toNDC(pixels, fx, fy, cx, cy, k1, k2, cx_dist, cy_dist, False)
    # reproject with distortion
    pixels_new = toPixels(ndc, fx, fy, cx, cy, k1, k2, cx_dist, cy_dist, True)

    np.clip(pixels_new[:,:,0], 0.5, w-0.5, pixels_new[:,:,0])
    np.clip(pixels_new[:,:,1], 0.5, h-0.5, pixels_new[:,:,1])

    # floor, not round!
    pixel_idx = np.floor(pixels_new).astype(np.int32)

    ix = pixel_idx[:,:,0]
    iy = pixel_idx[:,:,1]

    dst = src[iy, ix]

    cv2.imwrite(dstPath, dst)


    




