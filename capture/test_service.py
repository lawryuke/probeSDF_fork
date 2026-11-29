"""Regression checks for resumable uploads, job ownership and publication."""

import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from http.client import HTTPConnection
from pathlib import Path
from unittest.mock import patch

import server


class CaptureServiceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        patcher = patch.object(server, "DATA", Path(self.tmp.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = server.app.test_client()
        self.headers = {"X-Capture": "1"}
        self.payload = b"two video chunks"
        response = self.client.post(
            "/jobs",
            json={
                "size": len(self.payload),
                "digest": hashlib.sha256(self.payload).hexdigest(),
            },
            headers=self.headers,
        )
        self.assertEqual(response.status_code, 201)
        self.path = "/jobs/" + response.json["id"]
        self.job = server.DATA / response.json["id"]

    def chunk(self, offset, data):
        return self.client.patch(
            self.path + "/video",
            data=data,
            headers={**self.headers, "Upload-Offset": str(offset)},
        )

    def test_resume_and_submit_once(self):
        self.assertEqual(self.chunk(0, self.payload[:5]).json["offset"], 5)
        self.assertEqual(self.chunk(0, self.payload[:5]).status_code, 409)
        self.assertEqual(
            self.client.post(self.path + "/submit", headers=self.headers).status_code,
            409,
        )
        self.assertEqual(
            self.chunk(5, self.payload[5:]).json["offset"], len(self.payload)
        )
        first = self.client.post(self.path + "/submit", headers=self.headers).json
        second = self.client.post(self.path + "/submit", headers=self.headers).json
        self.assertEqual(first["revision"], second["revision"])
        self.assertEqual((self.job / "video").read_bytes(), self.payload)

    def test_full_size_chunk_over_production_http(self):
        # Waitress has a strict upper bound; exercise the actual entry point.
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        with tempfile.TemporaryDirectory() as root:
            proc = subprocess.Popen(
                [sys.executable, server.__file__],
                env=dict(
                    os.environ,
                    CAPTURE_DATA=root,
                    CAPTURE_PORT=str(port),
                    CAPTURE_HOST="127.0.0.1",
                ),
            )
            conn = HTTPConnection("127.0.0.1", port, timeout=5)
            try:
                for _ in range(100):
                    try:
                        conn.connect()
                        break
                    except ConnectionRefusedError:
                        time.sleep(0.025)
                data = bytes(server.CHUNK)
                body = json.dumps(
                    {"size": len(data), "digest": hashlib.sha256(data).hexdigest()}
                )
                conn.request(
                    "POST",
                    "/jobs",
                    body=body,
                    headers={**self.headers, "Content-Type": "application/json"},
                )
                response = conn.getresponse()
                self.assertEqual(response.status, 201)
                cookie = response.getheader("Set-Cookie").split(";", 1)[0]
                job_id = json.loads(response.read())["id"]
                conn.request(
                    "PATCH",
                    f"/jobs/{job_id}/video",
                    body=data,
                    headers={**self.headers, "Cookie": cookie, "Upload-Offset": "0"},
                )
                response = conn.getresponse()
                self.assertEqual(response.status, 200)
                self.assertEqual(json.loads(response.read())["offset"], server.CHUNK)
            finally:
                conn.close()
                proc.terminate()
                proc.wait(timeout=5)

    def test_browser_ownership_and_deletion(self):
        other = server.app.test_client()
        self.assertEqual(other.get(self.path).status_code, 404)
        self.assertEqual(other.get("/jobs").json, [])
        self.assertEqual(self.client.delete(self.path).status_code, 403)
        self.assertEqual(
            self.client.delete(self.path, headers=self.headers).status_code, 204
        )
        self.assertFalse(self.job.exists())

    def test_only_publish_complete_artifacts_of_current_attempt(self):
        folder = self.job / "runs/2"
        folder.mkdir(parents=True)
        (folder / "lod4.glb").write_bytes(b"glTF")
        url = self.path + "/artifacts/lod4.glb"
        server.update(self.job, stage="reconstructing", attempt=2, published=[])
        self.assertEqual(self.client.get(url).status_code, 404)
        server.update(self.job, published=["lod4.glb"])
        with self.client.get(url + "?attempt=2") as response:
            self.assertEqual(response.data, b"glTF")
        self.assertEqual(self.client.get(url + "?attempt=1").status_code, 404)
        self.assertEqual(
            self.client.get(self.path + "/artifacts/mesh.ply").status_code, 404
        )


if __name__ == "__main__":
    unittest.main()
