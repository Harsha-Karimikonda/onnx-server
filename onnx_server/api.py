import json
import logging
import os
import secrets
import socket
import ssl
from contextlib import asynccontextmanager
from http.client import HTTPException as HTTPClientError, HTTPSConnection
from ipaddress import ip_address
from pathlib import Path
from time import monotonic, perf_counter
from urllib.parse import urlsplit

from anyio import CapacityLimiter, fail_after, to_thread
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ValidationError

from .inference import MAX_IMAGE_BYTES, PACKAGE_DIR, Classifier, ImageTooLarge, InvalidImage
from .model_registry import InvalidPackage, ModelConflict, ModelRegistry

logger = logging.getLogger("uvicorn.error")
HTTP_REQUESTS = Counter("py_http_requests_total", "HTTP requests", ["path", "method", "status"])
HTTP_DURATION = Histogram("py_http_request_duration_seconds", "HTTP request duration", ["path"])
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp", "application/octet-stream"}
JSON_LIMIT = 8192
TLS_CONTEXT = ssl.create_default_context()


class ActivationRequest(BaseModel):
    version: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    started = perf_counter()
    app.state.admin_token = os.getenv("MODEL_ADMIN_TOKEN", "")
    state_path = os.getenv("MODEL_STATE_PATH")
    if app.state.admin_token and not state_path:
        raise RuntimeError("MODEL_STATE_PATH is required when model administration is enabled")
    app.state.models = ModelRegistry(
        int(os.getenv("ORT_INTRA_THREADS", "2")),
        Path(os.getenv("MODEL_PACKAGES_PATH", PACKAGE_DIR.parent / "models")),
        Path(state_path) if state_path else None,
    )
    app.state.predictions = CapacityLimiter(int(os.getenv("MAX_INFLIGHT", "4")))
    app.state.image_hosts = frozenset(
        host.strip().lower()
        for host in os.getenv("ALLOWED_IMAGE_HOSTS", "").split(",")
        if host.strip()
    )
    logger.info("Model ready in %.3f seconds", perf_counter() - started)
    yield


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=PACKAGE_DIR / "static"), name="static")


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    started = perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = getattr(route, "path", "unmatched")
        method = request.method if request.method in {"GET", "POST", "HEAD", "OPTIONS"} else "OTHER"
        HTTP_REQUESTS.labels(path, method, str(status)).inc()
        HTTP_DURATION.labels(path).observe(perf_counter() - started)


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(PACKAGE_DIR / "static/index.html")


@app.get("/readyz")
async def readiness():
    return {"status": "ready", "model_version": app.state.models.active.version}


@app.get("/metrics", include_in_schema=False)
async def metrics():
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


async def read_body(request: Request, limit: int) -> bytes:
    content_length = request.headers.get("content-length")
    if content_length is not None and int(content_length) > limit:
        raise HTTPException(413, "Request body is too large")
    payload = bytearray()
    try:
        with fail_after(10):
            async for chunk in request.stream():
                if len(payload) + len(chunk) > limit:
                    raise HTTPException(413, "Request body is too large")
                payload.extend(chunk)
    except TimeoutError as exc:
        raise HTTPException(408, "Request body timed out") from exc
    return bytes(payload)


class PublicHTTPSConnection(HTTPSConnection):
    def connect(self):
        addresses = socket.getaddrinfo(self.host, self.port, type=socket.SOCK_STREAM)
        for family, kind, protocol, _, address in addresses:
            if not ip_address(address[0]).is_global:
                continue
            transport = socket.socket(family, kind, protocol)
            try:
                transport.settimeout(self.timeout)
                transport.connect(address)
                self.sock = TLS_CONTEXT.wrap_socket(transport, server_hostname=self.host)
                return
            except OSError:
                transport.close()
        raise OSError("No reachable public address for the approved host")


def fetch_image(url: str, allowed_hosts: frozenset[str]) -> bytes:
    try:
        parsed = urlsplit(url)
        allowed = (
            parsed.scheme == "https"
            and parsed.hostname in allowed_hosts
            and parsed.netloc.lower() in {parsed.hostname, f"{parsed.hostname}:443"}
        )
    except ValueError:
        allowed = False
    if not allowed:
        raise HTTPException(400, "Use an approved HTTPS image host or upload an image file")

    connection = PublicHTTPSConnection(parsed.hostname, timeout=3, context=TLS_CONTEXT)
    deadline = monotonic() + 10
    try:
        target = parsed.path or "/"
        if parsed.query:
            target += "?" + parsed.query
        connection.request("GET", target, headers={"Accept": "image/*"})
        with connection.getresponse() as response:
            if response.status != 200:
                raise HTTPException(400, "The approved host did not return an image directly")
            if response.headers.get_content_type() not in IMAGE_TYPES:
                raise HTTPException(415, "The remote file must be a JPEG, PNG, or WebP image")
            payload = bytearray()
            while True:
                if monotonic() > deadline:
                    raise HTTPException(504, "Image download timed out")
                chunk = response.read1(65536)
                if not chunk:
                    return bytes(payload)
                if len(payload) + len(chunk) > MAX_IMAGE_BYTES:
                    raise HTTPException(413, "Image exceeds the 8 MiB limit")
                payload.extend(chunk)
    except (HTTPClientError, OSError, ValueError) as exc:
        raise HTTPException(400, "Could not download the image from the approved host") from exc
    finally:
        connection.close()


def run_prediction(classifier: Classifier, payload: bytes, from_url: bool, hosts: frozenset[str]):
    if from_url:
        try:
            document = json.loads(payload)
            url = document["image_url"]
            if not isinstance(url, str):
                raise TypeError
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(422, "Expected a JSON object with an image_url string") from exc
        payload = fetch_image(url, hosts)
    try:
        return classifier.predict(payload)
    except ImageTooLarge as exc:
        raise HTTPException(413, str(exc)) from exc
    except InvalidImage as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/train", deprecated=True)
@app.post("/predict")
async def predict(request: Request):
    content_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    from_url = content_type == "application/json"
    if not from_url and content_type not in IMAGE_TYPES:
        raise HTTPException(415, "Send JPEG, PNG, or WebP bytes, or JSON with image_url")

    limiter = request.app.state.predictions
    try:
        with fail_after(2):
            await limiter.acquire()
    except TimeoutError as exc:
        raise HTTPException(503, "Prediction service is busy", headers={"Retry-After": "1"}) from exc
    try:
        payload = await read_body(request, JSON_LIMIT if from_url else MAX_IMAGE_BYTES)
        return await to_thread.run_sync(
            run_prediction, request.app.state.models.active, payload, from_url, request.app.state.image_hosts
        )
    finally:
        limiter.release()


def authorized_registry(request: Request) -> ModelRegistry:
    token = request.app.state.admin_token
    if not token:
        raise HTTPException(404, "Model administration is disabled")
    supplied = request.headers.get("authorization", "").encode()
    if not secrets.compare_digest(supplied, f"Bearer {token}".encode()):
        raise HTTPException(401, "A valid model administration token is required")
    return request.app.state.models


async def change_model(registry: ModelRegistry, version: str | None = None):
    try:
        return await to_thread.run_sync(registry.change, version)
    except InvalidPackage as exc:
        raise HTTPException(422, str(exc)) from exc
    except ModelConflict as exc:
        raise HTTPException(409, str(exc)) from exc


@app.get("/admin/models", include_in_schema=False)
async def model_status(request: Request):
    return authorized_registry(request).status()


@app.post("/admin/models/activate", include_in_schema=False)
async def activate_model(request: Request):
    registry = authorized_registry(request)
    body = await read_body(request, JSON_LIMIT)
    try:
        version = ActivationRequest.model_validate_json(body).version
    except ValidationError as exc:
        raise HTTPException(422, "Expected a JSON object with a version string") from exc
    return await change_model(registry, version)


@app.post("/admin/models/rollback", include_in_schema=False)
async def rollback_model(request: Request):
    return await change_model(authorized_registry(request))
