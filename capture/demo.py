"""Prepare the optional fruit previews from an existing reconstruction."""

import argparse
import os
from pathlib import Path

import cv2
from pipeline import publish_glb

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "result", type=Path, help="Output directory containing LOD4 and LOD2"
    )
    args = parser.parse_args()
    target = (
        Path(os.environ.get("CAPTURE_DATA", Path(__file__).parent / "data")) / "demo"
    )
    target.mkdir(parents=True, exist_ok=True)
    for level in (4, 2):
        publish_glb(args.result / f"LOD{level}/mesh_0.ply", target / f"lod{level}.glb")
    photos = sorted((args.result.parent / "image").glob("*.png"))
    if photos:
        frame = cv2.imread(str(photos[len(photos) // 2]))
        if frame is not None:
            height, width = frame.shape[:2]
            cv2.imwrite(
                str(target / "encuadre.jpg"),
                cv2.resize(frame, (800, round(800 * height / width))),
            )
