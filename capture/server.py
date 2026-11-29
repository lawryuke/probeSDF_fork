"""Single-host capture API and durable, serialized GPU queue."""

import fcntl
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    request,
    send_file,
    send_from_directory,
)
from waitress import serve

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("CAPTURE_DATA", HERE / "data")).resolve()
DATA.mkdir(parents=True, exist_ok=True, mode=0o700)
LIMIT = 512 * 1024**2
CHUNK = 4 * 1024**2
app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = CHUNK
lock = threading.Condition()
busy = {}
sse_slots = threading.BoundedSemaphore(6)


def read(job):
    return json.loads((job / "state.json").read_text())


def update(job, **fields):
    with lock:
        s = read(job) if (job / "state.json").exists() else {"revision": 0}
        now = time.time()
        if fields.get("stage") and fields["stage"] != s.get("stage"):
            if "stageSince" in s:
                totals = s.setdefault("stageSeconds", {})
                stage = s["stage"]
                totals[stage] = round(totals.get(stage, 0) + now - s["stageSince"], 2)
            s["stageSince"] = now
        if fields.get("preview") and not s.get("firstPreviewAt"):
            s["firstPreviewAt"] = now
        s.update(fields, revision=s["revision"] + 1, updated=now)
        tmp = job / "state.tmp"
        tmp.write_text(json.dumps(s))
        tmp.replace(job / "state.json")
        lock.notify_all()
        return s


def owner():
    token = request.cookies.get("capture_owner", "")
    return token if re.fullmatch("[a-f0-9]{64}", token) else ""


def owned(id):
    if not re.fullmatch("[a-f0-9]{32}", id):
        abort(404)
    job = DATA / id
    if not (job / "state.json").is_file() or not secrets.compare_digest(
        read(job)["owner"], owner()
    ):
        abort(404)
    return job


def public(job):
    s = read(job)
    s.pop("owner")
    s.pop("pid", None)
    if (job / "calibration.json").is_file():
        s["calibration"] = json.loads((job / "calibration.json").read_text())
    s["id"] = job.name
    s["offset"] = (job / "video").stat().st_size if (job / "video").exists() else 0
    return s


@app.before_request
def same_origin_mutation():
    if (
        request.method not in ("GET", "HEAD", "OPTIONS")
        and request.headers.get("X-Capture") != "1"
    ):
        abort(403)


@app.errorhandler(400)
@app.errorhandler(403)
@app.errorhandler(404)
@app.errorhandler(409)
@app.errorhandler(413)
def error(exc):
    return jsonify(error=exc.description), exc.code


@app.get("/")
def index():
    return send_from_directory(HERE / "web/dist", "index.html")


@app.get("/assets/<path:name>")
def assets(name):
    return send_from_directory(HERE / "web/dist/assets", name)


@app.post("/jobs")
def create():
    payload = request.get_json() or {}
    size = payload.get("size")
    digest = payload.get("digest", "")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        abort(400, "Falta la huella SHA-256 del archivo.")
    if type(size) != int or not 0 < size <= LIMIT:
        abort(400, "Selecciona un video de hasta 512 MiB.")
    token = owner() or secrets.token_hex(32)
    job = DATA / secrets.token_hex(16)
    job.mkdir(mode=0o700)
    update(
        job,
        owner=token,
        stage="uploading",
        size=size,
        digest=digest,
        created=time.time(),
        preview=None,
        error=None,
    )
    result = jsonify(public(job))
    result.set_cookie(
        "capture_owner",
        token,
        httponly=True,
        samesite="Strict",
        secure=request.is_secure or os.getenv("CAPTURE_SECURE_COOKIE") == "1",
        max_age=31536000,
    )
    return result, 201


@app.get("/jobs")
def jobs():
    with lock:
        token = owner()
        entries = [
            public(p.parent)
            for p in DATA.glob("*/state.json")
            if token and read(p.parent)["owner"] == token
        ]
        return jsonify(
            sorted(entries, key=lambda state: state["updated"], reverse=True)
        )


@app.get("/demo")
def demo():
    return jsonify(
        available=all((DATA / "demo" / f"lod{n}.glb").is_file() for n in (2, 4)),
        poster=(DATA / "demo/encuadre.jpg").is_file(),
    )


@app.get("/demo/<name>")
def demo_model(name):
    if name not in {"lod2.glb", "lod4.glb", "encuadre.jpg"}:
        abort(404)
    return send_from_directory(DATA / "demo", name)


@app.get("/jobs/<id>")
def status(id):
    return jsonify(public(owned(id)))


@app.patch("/jobs/<id>/video")
def upload(id):
    job = owned(id)
    data = request.get_data()
    with lock:
        state = public(job)
        if state["stage"] != "uploading" or request.headers.get("Upload-Offset") != str(
            state["offset"]
        ):
            abort(409, "Consulta el desplazamiento actual y reanuda la subida.")
        if not data or state["offset"] + len(data) > state["size"]:
            abort(400, "El fragmento excede el tamaño declarado.")
        with (job / "video").open("ab") as stream:
            stream.write(data)
        return jsonify(offset=state["offset"] + len(data))


@app.post("/jobs/<id>/submit")
def submit(id):
    job = owned(id)
    with lock:
        s = public(job)
        if s["stage"] == "uploading":
            if s["offset"] != s["size"]:
                abort(409, "La subida está incompleta.")
            update(job, stage="queued", mode="prepare", queued=time.time())
        return jsonify(public(job))


@app.get("/jobs/<id>/events")
def events(id):
    job = owned(id)
    if not sse_slots.acquire(blocking=False):
        return "", 503
    revision = request.headers.get("Last-Event-ID", "")

    def stream():
        last = revision
        while (job / "state.json").exists():
            with lock:
                if not (job / "state.json").exists():
                    return
                state = public(job)
            if str(state["revision"]) != last:
                last = str(state["revision"])
                yield f"id: {last}\ndata: {json.dumps(state)}\n\n"
            if state["stage"] in {"done", "failed", "recapture", "review"}:
                return
            with lock:
                lock.wait(timeout=8)
            yield ": keepalive\n\n"

    response = Response(
        stream(),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )
    response.call_on_close(sse_slots.release)
    return response


@app.get("/jobs/<id>/views")
def views(id):
    job = owned(id)
    if not (job / "views.json").is_file():
        abort(409)
    return jsonify(json.loads((job / "views.json").read_text()))


@app.route("/jobs/<id>/views/<name>/<kind>", methods=["GET", "PUT"])
def view(id, name, kind):
    job = owned(id)
    if kind not in {"mask", "image"} or not re.fullmatch(r"[0-9]{6}\.png", name):
        abort(404)
    mask = job / "masks" / name
    image = job / "rectified/images" / name
    if not mask.is_file() or not image.is_file():
        abort(404)
    if request.method == "GET":
        return send_file(mask if kind == "mask" else image, max_age=0)
    with lock:
        if kind != "mask" or read(job)["stage"] != "review":
            abort(409)
        import struct

        import cv2
        import numpy as np

        blob = request.get_data()
        original = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
        if (
            len(blob) < 24
            or blob[:8] != b"\x89PNG\r\n\x1a\n"
            or struct.unpack(">II", blob[16:24]) != original.shape[::-1]
        ):
            abort(400, "Las dimensiones no coinciden con la imagen.")
        corrected = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_GRAYSCALE)
        if corrected is None or corrected.shape != original.shape:
            abort(400, "Máscara PNG inválida.")
        temp = mask.with_suffix(".tmp.png")
        if not cv2.imwrite(str(temp), ((corrected > 127) * 255).astype(np.uint8)):
            abort(500)
        temp.replace(mask)
        return jsonify(saved=True)


@app.route("/jobs/<id>/box", methods=["GET", "PUT"])
def box(id):
    job = owned(id)
    with lock:
        if read(job)["stage"] != "review":
            abort(409)
        path = job / "box-preview.json"
        if request.method == "GET":
            return jsonify(json.loads(path.read_text()) if path.exists() else None)
        payload = request.get_json() or {}
        center = payload.get("center")
        radius = payload.get("radius")
        if not payload.get("auto") and not (
            isinstance(center, list)
            and len(center) == 3
            and all(type(x) in (float, int) and math.isfinite(x) for x in center)
            and type(radius) in (float, int)
            and math.isfinite(radius)
            and radius > 1e-8
        ):
            abort(400, "Centro o radio inválidos.")
        from pipeline import review_box, save_json

        box_path = job / "box.json"
        previous = box_path.read_text() if box_path.exists() else None
        try:
            if payload.get("auto"):
                box_path.unlink(missing_ok=True)
            else:
                save_json(box_path, {"center": center, "radius": radius})
            return jsonify(review_box(job))
        except ValueError as exc:
            if previous:
                box_path.write_text(previous)
            else:
                box_path.unlink(missing_ok=True)
            abort(400, str(exc))


@app.post("/jobs/<id>/continue")
def reconstruct(id):
    job = owned(id)
    with lock:
        s = read(job)
        if s["stage"] == "review":
            shown = job / "box-preview.json"
            if shown.exists():
                from pipeline import save_json

                box = json.loads(shown.read_text())
                save_json(
                    job / "box.json", {"center": box["center"], "radius": box["radius"]}
                )
            update(
                job, stage="queued", mode="reconstruct", queued=time.time(), error=None
            )
        elif s.get("mode") not in {"reconstruct", "lean"} or s["stage"] in {
            "failed",
            "recapture",
        }:
            abort(409)
        return jsonify(public(job))


@app.post("/jobs/<id>/retry")
def retry(id):
    job = owned(id)
    with lock:
        s = read(job)
        if s["stage"] != "failed":
            abort(409)
        if (job / "views.json").exists() and not request.args.get("lean"):
            update(job, stage="review", error=None)
        else:
            mode = "lean" if (job / "views.json").exists() else "prepare"
            update(job, stage="queued", mode=mode, queued=time.time(), error=None)
        return jsonify(public(job))


@app.get("/jobs/<id>/artifacts/<name>")
def artifact(id, name):
    job = owned(id)
    state = read(job)
    allowed = set(state.get("published", []))
    if state["stage"] == "done":
        allowed.update(["mesh.ply", "model.glb"])
    if name not in allowed:
        abort(404)
    run_dir = job / "runs" / str(state["attempt"])
    if request.args.get("attempt", str(state["attempt"])) != str(state["attempt"]):
        abort(404)
    path = run_dir / ("output/LOD0/mesh_0.ply" if name == "mesh.ply" else name)
    return send_file(
        path, download_name=name, as_attachment=name == "mesh.ply", conditional=True
    )


@app.delete("/jobs/<id>")
def delete(id):
    job = owned(id)
    with lock:
        if job.name in busy:
            abort(409, "Espera a que termine la etapa en curso.")
        shutil.rmtree(job)
        lock.notify_all()
    return "", 204


def run(job, mode):
    with (job / "worker.log").open("a") as log:
        proc = subprocess.Popen(
            [sys.executable, "-u", str(HERE / "pipeline.py"), str(job), mode],
            env=dict(os.environ, OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="2"),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        update(job, pid=proc.pid)
        expired = threading.Event()

        def stop_expired():
            if proc.poll() is None:
                expired.set()
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass

        watchdog = threading.Timer(
            float(os.getenv("CAPTURE_TIMEOUT_SECONDS", "5400")), stop_expired
        )
        watchdog.start()
        final = None
        last_error = "Consulta el registro del proceso."
        try:
            for line in proc.stdout:
                log.write(line)
                if line.startswith("CAPTURE "):
                    fields = json.loads(line[8:])
                    if fields.get("preview"):
                        fields["published"] = sorted(
                            set(read(job).get("published", [])) | {fields["preview"]}
                        )
                    if fields["stage"] == "done":
                        final = fields
                    else:
                        update(job, **fields)
                elif line.strip():
                    last_error = line.strip()[-500:]
            code = proc.wait()
            if expired.is_set():
                raise RuntimeError(
                    "La etapa superó el tiempo configurado. Puedes reintentar el trabajo."
                )
            if code and read(job)["stage"] != "recapture":
                engine = job / "runs" / str(read(job)["attempt"]) / "engine.log"
                detail = (
                    engine.read_bytes()[-8192:].decode(errors="replace")
                    if engine.exists()
                    else ""
                )
                if mode == "reconstruct" and re.search(
                    r"out of memory|allocation failed|cudaErrorMemoryAllocation",
                    detail,
                    re.IGNORECASE,
                ):
                    update(
                        job,
                        stage="queued",
                        mode="lean",
                        queued=time.time(),
                        profile="reducido",
                    )
                else:
                    update(job, stage="failed", error=last_error)
            elif not code and mode != "prepare":
                if final is None:
                    raise RuntimeError("El motor terminó sin publicar la malla.")
                update(job, **final)
        finally:
            watchdog.cancel()
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait()
            update(job, pid=None)


def worker():
    last_cleanup = 0
    retention = float(os.getenv("CAPTURE_RETENTION_DAYS", "0")) * 86400
    while True:
        with lock:
            if retention > 0 and time.time() - last_cleanup > 3600:
                last_cleanup = time.time()
                for entry in DATA.glob("*/state.json"):
                    s = read(entry.parent)
                    if (
                        s["stage"]
                        in {"uploading", "review", "done", "failed", "recapture"}
                        and last_cleanup
                        - max(
                            s["updated"],
                            (entry.parent / "video").stat().st_mtime
                            if (entry.parent / "video").exists()
                            else 0,
                        )
                        > retention
                    ):
                        shutil.rmtree(entry.parent)
            jobs = [
                p.parent
                for p in DATA.glob("*/state.json")
                if read(p.parent)["stage"] == "queued"
            ]
            if not jobs:
                lock.wait(timeout=5)
                continue
            job = min(jobs, key=lambda p: read(p)["queued"])
            state = read(job)
            mode = state["mode"]
            busy[job.name] = True
            update(
                job,
                stage="starting",
                attempt=state.get("attempt", 0) + 1,
                preview=None,
                published=[],
                lod=None,
                progress=0,
            )
        try:
            run(job, mode)
        except Exception as exc:
            update(job, stage="failed", error=str(exc))
        finally:
            with lock:
                busy.pop(job.name, None)
                lock.notify_all()


if __name__ == "__main__":
    instance = (DATA / ".server.lock").open("a")
    fcntl.flock(instance, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for path in DATA.glob("*/state.json"):
        job = path.parent
        state = read(job)
        pid = state.get("pid")
        cmd = Path(f"/proc/{pid}/cmdline")
        if pid and cmd.exists() and str(job).encode() in cmd.read_bytes().split(b"\0"):
            os.killpg(pid, signal.SIGTERM)
        if state["stage"] not in {
            "uploading",
            "review",
            "done",
            "recapture",
            "failed",
            "queued",
        }:
            update(job, stage="queued", pid=None, queued=time.time())
    threading.Thread(target=worker, daemon=True).start()
    serve(
        app,
        host=os.getenv("CAPTURE_HOST", "127.0.0.1"),
        port=int(os.getenv("CAPTURE_PORT", "8080")),
        threads=16,
        # Waitress rejects sizes equal to its limit. Flask enforces the inclusive limit.
        max_request_body_size=CHUNK + 1,
    )
