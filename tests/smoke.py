"""Exercise a running Docker deployment using only the standard library."""

import argparse
import json
import os
import shutil
import struct
import unittest
import zlib
from http.client import HTTPConnection
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "onnx_server/assets"
FIXTURE = ROOT / "tests/fixtures/chelsea.png"
BASELINE = "efficientnet-lite4-int8"
CANDIDATE = "candidate"
CAT_LABEL = "Egyptian cat"
CANDIDATE_LABEL = "Demo cat"
URL = os.getenv("SMOKE_URL", "http://127.0.0.1:8080")
TOKEN = os.getenv("MODEL_ADMIN_TOKEN", "")


def request(path, body=None, content_type="application/json", admin=False):
    headers = {"Content-Type": content_type}
    if admin:
        headers["Authorization"] = f"Bearer {TOKEN}"
    try:
        response = urlopen(Request(URL + path, body, headers), timeout=15)
    except HTTPError as error:
        response = error
    with response:
        payload = response.read()
        if response.headers.get_content_type() == "application/json":
            payload = json.loads(payload)
        return response.status, payload


def oversized_png():
    def png_chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    width, height = 4001, 4000
    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    pixels = zlib.compress(bytes((width + 1) * height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", header)
        + png_chunk(b"IDAT", pixels)
        + png_chunk(b"IEND", b"")
    )


class PredictionChecks(unittest.TestCase):
    def check_prediction(self, version, label):
        status, result = request("/predict", FIXTURE.read_bytes(), "image/png")
        self.assertEqual(status, 200, result)
        self.assertEqual(result["predicted_label"], label)
        self.assertGreater(result["confidence"], 0)
        self.assertLessEqual(result["confidence"], 1)
        self.assertEqual(result["model_version"], version)
        self.assertEqual(request("/readyz"), (200, {"status": "ready", "model_version": version}))
        status, metrics = request("/metrics")
        self.assertEqual(status, 200)
        self.assertIn(f'inference_model_info{{version="{version}"}} 1.0'.encode(), metrics)


class SmokeTests(PredictionChecks):
    def test_ui_and_prediction(self):
        status, html = request("/")
        self.assertEqual(status, 200)
        self.assertIn(b'id="imageFile"', html)
        status, script = request("/static/script.js")
        self.assertEqual(status, 200)
        self.assertIn(b"fetch('/predict'", script)
        self.check_prediction(BASELINE, CAT_LABEL)

    def test_legacy_alias(self):
        status, result = request("/train", FIXTURE.read_bytes(), "image/png")
        self.assertEqual(status, 200, result)
        self.assertEqual(result["predicted_label"], CAT_LABEL)

    def test_invalid_inputs(self):
        cases = (
            (b"not an image", "image/png", 400),
            (b"not an image", "text/plain", 415),
            (b"{}", "application/json", 422),
            (b'{"image_url":"https://example.com/image.png"}', "application/json", 400),
            (oversized_png(), "image/png", 413),
        )
        for body, content_type, expected in cases:
            with self.subTest(content_type=content_type, size=len(body), status=expected):
                status, result = request("/predict", body, content_type)
                self.assertEqual(status, expected, result)

    def test_declared_oversized_body(self):
        connection = HTTPConnection(urlsplit(URL).netloc, timeout=5)
        try:
            connection.request("POST", "/predict", headers={
                "Content-Type": "image/png",
                "Content-Length": str(8 * 1024 * 1024 + 1),
                "Expect": "100-continue",
            })
            with connection.getresponse() as response:
                self.assertEqual(response.status, 413)
        finally:
            connection.close()

    def test_oversized_chunked_body(self):
        connection = HTTPConnection(urlsplit(URL).netloc, timeout=5)
        try:
            chunk = b"10000\r\n" + bytes(65536) + b"\r\n"
            connection.putrequest("POST", "/predict")
            connection.putheader("Content-Type", "image/png")
            connection.putheader("Transfer-Encoding", "chunked")
            connection.endheaders()
            for _ in range(128):
                connection.send(chunk)
            connection.send(b"1\r\nx\r\n")
            with connection.getresponse() as response:
                self.assertEqual(response.status, 413)
        finally:
            connection.close()

    def test_admin_disabled(self):
        self.assertEqual(request("/admin/models")[0], 404)


class RegistryTests(PredictionChecks):
    def test_activation(self):
        self.assertEqual(request("/admin/models")[0], 401)
        self.assertEqual(request("/admin/models/rollback", b"", admin=True)[0], 409)
        self.assertEqual(request("/admin/models/activate", b'{"version":"invalid"}', admin=True)[0], 422)
        self.check_prediction(BASELINE, CAT_LABEL)
        status, state = request("/admin/models/activate", b'{"version":"candidate"}', admin=True)
        self.assertEqual(status, 200, state)
        self.assertEqual(state, {"active_version": CANDIDATE, "previous_version": BASELINE})
        self.assertEqual(request("/admin/models/activate", b'{"version":"invalid"}', admin=True)[0], 422)
        self.check_prediction(CANDIDATE, CANDIDATE_LABEL)

    def test_rollback_after_restart(self):
        self.assertEqual(request("/admin/models", admin=True), (
            200, {"active_version": CANDIDATE, "previous_version": BASELINE},
        ))
        self.check_prediction(CANDIDATE, CANDIDATE_LABEL)
        status, state = request("/admin/models/rollback", b"", admin=True)
        self.assertEqual(status, 200, state)
        self.assertEqual(state, {"active_version": BASELINE, "previous_version": CANDIDATE})
        self.check_prediction(BASELINE, CAT_LABEL)


def prepare_packages(directory):
    labels = json.loads((ASSETS / "imagenet-labels.json").read_text())
    labels[labels.index(CAT_LABEL)] = CANDIDATE_LABEL
    for version, smoke_label in ((CANDIDATE, CANDIDATE_LABEL), ("invalid", "wrong label")):
        package = directory / version
        package.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ASSETS / "efficientnet-lite4-11-int8.onnx", package / "model.onnx")
        shutil.copyfile(FIXTURE, package / "smoke.png")
        (package / "labels.json").write_text(json.dumps(labels))
        (package / "manifest.json").write_text(json.dumps({"smoke_label": smoke_label}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--prepare-packages", type=Path)
    modes.add_argument("--registry", choices=("activate", "rollback"))
    args = parser.parse_args()
    if args.prepare_packages:
        prepare_packages(args.prepare_packages)
    else:
        if args.registry:
            name = "test_activation" if args.registry == "activate" else "test_rollback_after_restart"
            suite = unittest.TestSuite([RegistryTests(name)])
        else:
            suite = unittest.defaultTestLoader.loadTestsFromTestCase(SmokeTests)
        raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
