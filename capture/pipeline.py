"""Video ingestion and reconstruction. All mutable paths belong to a single job."""

import argparse
import hashlib
import json
import re
import resource
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from itertools import product
from pathlib import Path

import cv2
import numpy as np
import pycolmap as col
import trimesh
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from Schedule import SceneConfig

cv2.setNumThreads(2)


class CaptureError(Exception):
    """The video needs to be recorded again."""


def event(stage, **fields):
    print("CAPTURE " + json.dumps(dict(stage=stage, **fields)), flush=True)


def save_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2))
    temp.replace(path)


def frames(job):
    source = job / "video"
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,webm",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            source,
        ]
    )
    info = json.loads(probe)
    if not info["streams"]:
        raise CaptureError("El archivo debe contener una pista de video.")
    track = info["streams"][0]
    duration = float(info["format"].get("duration", 0))
    if duration > 150 or track["width"] * track["height"] > 4096 * 2160:
        raise CaptureError("Usa un video de hasta 150 segundos y resolución máxima 4K.")
    folder = job / "frames"
    folder.mkdir(exist_ok=True)
    # Decode only local media, normalize orientation and fit the longest side.
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-y",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            "mov,matroska,webm",
            "-threads",
            "2",
            "-i",
            source,
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            "fps=4,scale=1280:1280:force_original_aspect_ratio=decrease",
            "-threads",
            "2",
            "-frames:v",
            "601",
            folder / "%06d.png",
        ],
        check=True,
    )
    candidates = sorted(folder.glob("*.png"))
    if len(candidates) > 600:
        raise CaptureError("El video supera los 150 segundos.")
    selected = []
    previous = None
    for offset in range(0, len(candidates), 2):
        choices = []
        for file in candidates[offset : offset + 2]:
            gray = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
            thumb = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
            choices.append((cv2.Laplacian(thumb, cv2.CV_32F).var(), file, thumb))
        sharpness, best, thumb = max(choices, key=lambda item: item[0])
        keep = sharpness > 8 and (
            previous is None or cv2.absdiff(previous, thumb).mean() > 1.2
        )
        for _, path, _ in choices:
            if not keep or path != best:
                path.unlink()
        if keep:
            selected.append(
                {
                    "name": best.name,
                    "seconds": (int(best.stem) - 1) / 4,
                    "sharpness": float(sharpness),
                }
            )
            previous = thumb
    if len(selected) < 8:
        raise CaptureError(
            "Faltan vistas nítidas y distintas. Recorre el objeto despacio con buena luz."
        )
    with source.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    state = job / "state.json"
    if state.exists() and digest != json.loads(state.read_text())["digest"]:
        raise CaptureError(
            "La subida no coincide con el archivo original. Vuelve a importar el video."
        )
    return {
        "profile": 1,
        "sha256": digest,
        "width": track["width"],
        "height": track["height"],
        "duration_seconds": duration or len(candidates) / 4,
        "frames": selected,
    }


def calibrate(job, manifest):
    names = [frame["name"] for frame in manifest["frames"]]
    db, images = str(job / "features.db"), str(job / "frames")
    sparse = job / "sparse"
    sparse.mkdir(exist_ok=True)
    col.extract_features(
        db,
        images,
        camera_mode=col.CameraMode.SINGLE,
        device=col.Device.cpu,
        extraction_options={"num_threads": 2, "max_image_size": 1280},
    )
    matching = {"matching_options": {"num_threads": 2}, "device": col.Device.cpu}
    col.match_sequential(db, **matching)
    opts = col.IncrementalPipelineOptions()
    opts.num_threads = 2
    opts.min_model_size = 6
    for method in ("sequential", "exhaustive"):
        if method == "exhaustive":
            col.match_exhaustive(db, **matching)
        models = col.incremental_mapping(db, images, str(sparse), options=opts)
        if not models:
            continue
        index = max(models, key=lambda k: models[k].num_reg_images())
        model = models[index]
        registered = {im.name for im in model.images.values() if im.has_pose}
        # Require registration across the recording, including the second orbit.
        bins = np.array_split(names, 4)
        if len(registered) >= max(8, 0.65 * len(names)) and all(
            registered.intersection(b) for b in bins
        ):
            break
    else:
        raise CaptureError(
            "Las cámaras no cubren el recorrido. Repite la toma con más solapamiento."
        )
    rect = job / "rectified"
    rect.mkdir(exist_ok=True)
    chosen = job / "registered"
    chosen.mkdir(exist_ok=True)
    model.write(str(chosen))
    col.undistort_images(
        str(rect), str(chosen), images, undistort_options={"max_image_size": 1280}
    )
    if col.Reconstruction(str(rect / "sparse")).num_reg_images() != len(registered):
        raise RuntimeError("La rectificación perdió vistas registradas.")
    return {
        "registered": len(registered),
        "selected": len(names),
        "matching": method,
        "reprojection_px": model.compute_mean_reprojection_error(),
    }


def make_masks(job):
    directory = job / "masks"
    directory.mkdir(exist_ok=True)
    model = col.Reconstruction(str(job / "rectified/sparse"))
    names = sorted(im.name for im in model.images.values())
    raw_model = None
    previous_gray = previous_mask = None
    for name in names:
        image = cv2.imread(str(job / "rectified/images" / name))
        if image is None:
            # Recreate an unreadable rectified PNG from its source and the matching
            # camera pair. COLMAP places the top-left pixel center at (0.5, 0.5).
            if raw_model is None:
                raw_model = col.Reconstruction(str(job / "registered"))
            original = raw_model.find_image_with_name(name)
            source_cam = raw_model.cameras[original.camera_id]
            corrected = model.find_image_with_name(name)
            target_cam = model.cameras[corrected.camera_id]
            K = source_cam.calibration_matrix()
            target_K = target_cam.calibration_matrix()
            K[:2, 2] -= 0.5
            target_K[:2, 2] -= 0.5
            distortion = np.array([source_cam.params[3], 0, 0, 0])
            maps = cv2.initUndistortRectifyMap(
                K,
                distortion,
                None,
                target_K,
                (target_cam.width, target_cam.height),
                cv2.CV_32FC1,
            )
            raw = cv2.imread(str(job / "frames" / name))
            if raw is None:
                raise CaptureError("No se pudo decodificar una vista del video.")
            image = cv2.remap(raw, *maps, cv2.INTER_LINEAR)
            if not cv2.imwrite(str(job / "rectified/images" / name), image):
                raise OSError("No se pudo guardar la imagen rectificada.")
        h, w = image.shape[:2]
        small = cv2.resize(image, (max(16, w // 3), max(16, h // 3)))
        sh, sw = small.shape[:2]
        labels = np.zeros((sh, sw), np.uint8)
        rect = (sw // 12, sh // 12, sw - 2 * (sw // 12), sh - 2 * (sh // 12))
        cv2.grabCut(small, labels, rect, None, None, 3, cv2.GC_INIT_WITH_RECT)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if (
            previous_mask is not None
            and previous_gray.shape == gray.shape
            and (labels % 2).mean() < 0.025
        ):
            flow = cv2.calcOpticalFlowFarneback(
                gray, previous_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0
            )
            y, x = np.indices(gray.shape, dtype=np.float32)
            prior = cv2.remap(
                previous_mask, x + flow[:, :, 0], y + flow[:, :, 1], cv2.INTER_NEAREST
            )
            seeds = np.full(gray.shape, cv2.GC_PR_BGD, np.uint8)
            seeds[prior > 0] = cv2.GC_PR_FGD
            seeds[cv2.erode(prior, np.ones((5, 5), np.uint8)) > 0] = cv2.GC_FGD
            seeds[[0, -1], :] = cv2.GC_BGD
            seeds[:, [0, -1]] = cv2.GC_BGD
            if np.any(seeds == cv2.GC_FGD):
                cv2.grabCut(small, seeds, None, None, None, 2, cv2.GC_INIT_WITH_MASK)
                labels = seeds
        previous_gray, previous_mask = gray, labels % 2
        mask = cv2.resize(previous_mask * 255, (w, h), interpolation=cv2.INTER_NEAREST)
        if not cv2.imwrite(str(directory / name), mask):
            raise OSError("No se pudo guardar una máscara.")
    return names


def geometry(job):
    model = col.Reconstruction(str(job / "rectified/sparse"))
    views = sorted(model.images.values(), key=lambda im: im.name)
    votes = Counter()
    samples = []
    rays = []
    for im in views:
        cam = model.cameras[im.camera_id]
        mask = cv2.imread(str(job / "masks" / im.name), cv2.IMREAD_GRAYSCALE)
        if (
            mask is None
            or mask.shape != (cam.height, cam.width)
            or not 0.003 < (mask > 127).mean() < 0.98
        ):
            raise ValueError(f"Corrige la máscara de {im.name} antes de continuar.")
        pose = im.cam_from_world()
        camera_to_world = pose.inverse()
        yy, xx = np.nonzero(mask > 127)
        ray = np.linalg.solve(
            cam.calibration_matrix(), [np.median(xx), np.median(yy), 1]
        )
        ray = camera_to_world.rotation.matrix() @ ray
        rays.append((camera_to_world.translation, ray / np.linalg.norm(ray)))
        for pt in im.points2D:
            if not pt.has_point3D():
                continue
            x, y = pt.xy.astype(int)
            if 0 <= x < cam.width and 0 <= y < cam.height and mask[y, x] > 127:
                votes[pt.point3D_id] += 1
                if len(samples) < 20000:
                    samples.append((im, pt))
    xyz = np.array([model.points3D[k].xyz for k, v in votes.items() if v >= 3])
    manual = job / "box.json"
    if manual.exists():
        box = json.loads(manual.read_text())
        center, radius = np.array(box["center"]), float(box["radius"])
    elif len(xyz) >= 12:
        low, high = np.percentile(xyz, [1, 99], axis=0)
        center = (low + high) / 2
        radius = float(max(high - low) * 0.65)
    else:
        # Estimate the intersection of sightlines through the mask centers.
        matrices = [np.eye(3) - np.outer(d, d) for _, d in rays]
        center = np.linalg.lstsq(
            np.sum(matrices, axis=0),
            np.sum([a @ r[0] for a, r in zip(matrices, rays)], axis=0),
            rcond=None,
        )[0]
        radius = float(np.median([np.linalg.norm(o - center) for o, _ in rays]) * 0.25)
    if radius < 1e-8 or not np.isfinite(radius) or not np.isfinite(center).all():
        raise ValueError("La caja estimada es degenerada.")
    return model, views, center, radius, samples


def review_box(job):
    model, views, center, radius, _ = geometry(job)
    projections = {}
    corners = center + radius * np.array(list(product((-1, 1), repeat=3)))
    for im in views:
        pose = im.cam_from_world()
        cam = model.cameras[im.camera_id]
        q = (
            corners @ pose.rotation.matrix().T + pose.translation
        ) @ cam.calibration_matrix().T
        projections[im.name] = [
            (p[:2] / p[2]).tolist() if p[2] > 0 else None for p in q
        ]
    data = {"center": center.tolist(), "radius": radius, "projections": projections}
    save_json(job / "box-preview.json", data)
    return data


def scene(job, run_dir):
    model, views, center, radius, samples = geometry(job)
    cameras = ET.Element("CalibrationResult")
    sequence = ET.Element("Video")
    count = str(len(views))
    ET.SubElement(cameras, "Information", nbCamera=count, units="mm", up="+z")
    ET.SubElement(
        sequence, "Information", nbCamera=count, fps="30", beginId="0", endId="0"
    )

    def values(array):
        return " ".join(format(x, ".14g") for x in np.ravel(array))

    mapping = []
    for i, im in enumerate(views, 1):
        cam = model.cameras[im.camera_id]
        pose = im.cam_from_world()
        R = pose.rotation.matrix()
        t = (R @ center + pose.translation) / radius
        node = ET.SubElement(
            cameras, "Camera", id=str(i), width=str(cam.width), height=str(cam.height)
        )
        ET.SubElement(node, "K").text = values(cam.calibration_matrix())
        ET.SubElement(
            node, "Distortion", model="opencv", K1="0", K2="0", P1="0", P2="0", K3="0"
        )
        ET.SubElement(node, "R").text = values(R)
        ET.SubElement(node, "T").text = values(t)
        ET.SubElement(
            sequence,
            "Camera",
            id=str(i),
            path="rectified/images",
            fileNameFormat=im.name,
            mask_path="masks",
            maskFileNameFormat=im.name,
        )
        mapping.append(
            {
                "view": i,
                "image_id": im.image_id,
                "name": im.name,
                "camera_id": im.camera_id,
            }
        )
    errors = []
    for im, pt in samples:
        cam = model.cameras[im.camera_id]
        pose = im.cam_from_world()
        X = (model.points3D[pt.point3D_id].xyz - center) / radius
        q = cam.calibration_matrix() @ (
            pose.rotation.matrix() @ X + (pose * center) / radius
        )
        if q[2] > 0:
            errors.append(np.linalg.norm(q[:2] / q[2] - pt.xy))
    if errors and np.median(errors) > 4:
        raise ValueError("La proyección de las cámaras no coincide con las imágenes.")
    for name, element in [("calib.xml", cameras), ("sequence.xml", sequence)]:
        ET.ElementTree(element).write(
            job / name, encoding="utf-8", xml_declaration=True
        )
    directions = np.array(
        [im.cam_from_world().inverse().translation - center for im in views]
    )
    directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-8)
    span = float(
        np.degrees(np.arccos(np.clip(np.min(directions @ directions.T), -1, 1)))
    )
    if span < 50:
        event("reconstructing", warning=(
            f"Cobertura estimada de {span:.0f}° respecto al centro de la caja. "
            "La estimación depende del encuadre y la calibración; algunas superficies pueden quedar incompletas."
        ))
    save_json(
        job / "scene.json",
        {
            "camera_span_degrees": span,
            "center": center.tolist(),
            "radius": radius,
            "units": "relative",
            "views": mapping,
            "median_error_px": float(np.median(errors)) if errors else None,
        },
    )
    config = SceneConfig(
        num_lods=5,
        MLP_SURFACE_FEATURES=4,
        MLP_ANGULAR_FEATURES=4,
        ANGULAR_FEATURES_SH_ORDER=4,
        VolumeMinCorner=[-1] * 3,
        VolumeExtents=[2] * 3,
        VoxelSize=2,
        SceneRotation=[0] * 3,
        SceneScale=1,
        SceneTranslation=[0] * 3,
        activeCameras=range(len(views)),
        testCameras=range(len(views)),
        calib_file="calib.xml",
        dest_path=str(run_dir / "output"),
        sequence_file="sequence.xml",
        schedule_file="schedule.json",
        UseBackgrounds=False,
        backgrounds_dir="",
        SegmentationPyramidLevel=2,
        SkipVisualHull=True,
        UseMasks=True,
        ExportMeshes=True,
        ExportVolumetricData=False,
        ExportRenders=False,
    )
    transform = np.eye(4)
    transform[:3, :3] *= radius
    transform[:3, 3] = center
    config.set_scale_mat(transform)
    config.write(str(job / "sceneconfig.txt"))
    shutil.copyfile(ROOT / "capture/profiles/object.json", job / "schedule.json")


def validated_mesh(source):
    mesh = trimesh.load_mesh(source, process=False)
    if (
        not len(mesh.faces)
        or not np.isfinite(mesh.vertices).all()
        or mesh.faces.min() < 0
        or mesh.faces.max() >= len(mesh.vertices)
    ):
        raise ValueError("Malla inválida.")
    return mesh


def publish_glb(source, dest, triangle_limit=150000):
    mesh = validated_mesh(source)
    original_triangles = len(mesh.faces)
    if len(mesh.faces) > triangle_limit:
        original = mesh
        mesh = original.simplify_quadric_decimation(face_count=triangle_limit)
        if original.visual.kind == "vertex":
            _, nearest = cKDTree(original.vertices).query(mesh.vertices)
            mesh.visual.vertex_colors = original.visual.vertex_colors[nearest]
    temp = dest.with_suffix(".part")
    temp.write_bytes(mesh.export(file_type="glb"))
    temp.replace(dest)
    return original_triangles


def reconstruct(job, run_dir, lean=False):
    runtime = run_dir / "runtime"
    runtime.mkdir(exist_ok=True)
    if not (runtime / "resources").exists():
        shutil.copytree(ROOT / "resources", runtime / "resources")
    baseline = job / "engine-params.txt"
    if not baseline.exists():
        temporary = baseline.with_suffix(".tmp")
        shutil.copyfile(ROOT / "params.txt", temporary)
        temporary.replace(baseline)
    shutil.copyfile(baseline, runtime / "params.txt")
    args = [str(ROOT / "Release/Headless"), str(job / "sceneconfig.txt"), "0", "0"]
    if lean:
        args.append("ReconstructionVolume#VoxelSize float 3.0")
    built = set()
    previous_progress = None
    peak_vram = 0
    next_sample = 0
    gpu_tool = shutil.which("nvidia-smi")
    with (
        subprocess.Popen(
            args,
            cwd=runtime,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        ) as proc,
        (run_dir / "engine.log").open("w") as log,
    ):
        for line in proc.stdout:
            m = re.search(r"LOD (\d+) \| (\d+) %", line)
            if m:
                if m.groups() == previous_progress:
                    continue
                previous_progress = m.groups()
                if gpu_tool and time.monotonic() >= next_sample:
                    next_sample = time.monotonic() + 10
                    try:
                        usage = subprocess.run(
                            [
                                gpu_tool,
                                "--query-compute-apps=pid,used_gpu_memory",
                                "--format=csv,noheader,nounits",
                            ],
                            capture_output=True,
                            text=True,
                            timeout=3,
                        )
                        for row in usage.stdout.splitlines():
                            pid, _, mb = row.partition(",")
                            if pid.strip() == str(proc.pid) and mb.strip().isdigit():
                                peak_vram = max(peak_vram, int(mb))
                    except (OSError, subprocess.TimeoutExpired):
                        gpu_tool = None
                event("reconstructing", lod=int(m[1]), progress=int(m[2]))
            log.write(line)
            for lod in (4, 2):
                name = f"lod{lod}.glb"
                ply = run_dir / f"output/LOD{lod}/mesh_0.ply"
                if (
                    name not in built
                    and "Finished exporting" in line
                    and str(ply) in line
                ):
                    publish_glb(ply, run_dir / name)
                    built.add(name)
                    event("reconstructing", preview=name)
        if proc.wait():
            raise RuntimeError("ProbeSDF terminó con error. Consulta engine.log.")
    event("publishing")
    triangles = publish_glb(run_dir / "output/LOD0/mesh_0.ply", run_dir / "model.glb")
    peak = max(
        resource.getrusage(kind).ru_maxrss
        for kind in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)
    )
    event(
        "done",
        preview="model.glb",
        triangles=triangles,
        progress=100,
        peakProcessRamMiB=round(peak / 1024),
        peakSampledVramMiB=peak_vram or None,
    )


def main(job, mode):
    if mode == "prepare":
        if not (job / "manifest.json").exists():
            event("extracting")
            shutil.rmtree(job / "frames", ignore_errors=True)
            try:
                manifest = frames(job)
            except subprocess.CalledProcessError as exc:
                raise CaptureError(
                    "No se pudo decodificar el video. Sube un MP4, MOV o WebM reproducible."
                ) from exc
            save_json(job / "manifest.json", manifest)
        if not (job / "calibration.json").exists():
            event("calibrating")
            shutil.rmtree(job / "sparse", ignore_errors=True)
            shutil.rmtree(job / "rectified", ignore_errors=True)
            save_json(
                job / "calibration.json",
                calibrate(job, json.loads((job / "manifest.json").read_text())),
            )
        event("segmenting")
        if not (job / "views.json").exists():
            save_json(job / "views.json", make_masks(job))
        try:
            review_box(job)
        except ValueError:
            # A user can correct an empty initial mask in the review screen.
            pass
        event("review")
    else:
        state = (
            json.loads((job / "state.json").read_text())
            if (job / "state.json").exists()
            else {}
        )
        run_dir = job / "runs" / str(state.get("attempt", 1))
        run_dir.mkdir(parents=True, exist_ok=True)
        scene(job, run_dir)
        event("reconstructing")
        reconstruct(job, run_dir, mode == "lean")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("mode", choices=["prepare", "reconstruct", "lean"])
    args = parser.parse_args()
    try:
        main(args.job.resolve(), args.mode)
    except CaptureError as exc:
        event("recapture", error=str(exc))
        sys.exit(2)
