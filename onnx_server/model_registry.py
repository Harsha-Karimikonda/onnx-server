import json
import logging
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from prometheus_client import Info
from pydantic import BaseModel, ConfigDict, Field

from .inference import BASELINE_VERSION, MAX_IMAGE_BYTES, PACKAGE_DIR, Classifier, Preprocessing

logger = logging.getLogger("uvicorn.error")
ACTIVE_MODEL = Info("inference_model", "Currently active prediction model")
VERSION_PATTERN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}")


class InvalidPackage(ValueError):
    pass


class ModelConflict(ValueError):
    pass


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    smoke_label: str = Field(min_length=1)
    preprocessing: Preprocessing = Field(default_factory=Preprocessing)


class ModelRegistry:
    def __init__(self, threads: int, packages: Path, state_path: Path | None):
        self.threads = threads
        self.packages = packages.resolve()
        self.state_path = state_path
        self.change_lock = Lock()
        active_version, previous = BASELINE_VERSION, None
        if state_path is not None and state_path.exists():
            state = json.loads(state_path.read_text())
            active_version, previous = state["active_version"], state["previous_version"]
            if previous is not None and not VERSION_PATTERN.fullmatch(previous):
                raise ValueError("Invalid previous model version in saved state")
        self.current = self.load(active_version), previous
        ACTIVE_MODEL.info({"version": active_version})

    @property
    def active(self):
        return self.current[0]

    def status(self):
        classifier, previous = self.current
        return {"active_version": classifier.version, "previous_version": previous}

    def load(self, version: str):
        if not VERSION_PATTERN.fullmatch(version):
            raise InvalidPackage("Invalid model version")
        if version == BASELINE_VERSION:
            assets = PACKAGE_DIR / "assets"
            return Classifier(
                version, assets / "efficientnet-lite4-11-int8.onnx",
                assets / "imagenet-labels.json", Preprocessing(), self.threads,
            )

        package = (self.packages / version).resolve()
        if package.parent != self.packages or not package.is_dir():
            raise InvalidPackage("Model package directory does not exist")
        try:
            manifest = Manifest.model_validate_json((package / "manifest.json").read_bytes())
            with (package / "smoke.png").open("rb") as image:
                smoke = image.read(MAX_IMAGE_BYTES + 1)
            if len(smoke) > MAX_IMAGE_BYTES:
                raise ValueError("Smoke image exceeds the 8 MiB limit")
            candidate = Classifier(
                version, package / "model.onnx", package / "labels.json",
                manifest.preprocessing, self.threads,
            )
            predicted = candidate.predict(smoke)["predicted_label"]
            if predicted != manifest.smoke_label:
                raise ValueError(f"Smoke prediction returned {predicted!r}, expected {manifest.smoke_label!r}")
            return candidate
        except Exception as exc:
            logger.warning("Model package %s failed validation: %s", version, exc)
            raise InvalidPackage("Model package failed validation or smoke prediction") from exc

    def change(self, version: str | None = None):
        if not self.change_lock.acquire(blocking=False):
            raise ModelConflict("A model change is already in progress")
        try:
            active, previous = self.current
            target = version if version is not None else previous
            if target is None:
                raise ModelConflict("No previous model version is available")
            if target == active.version:
                return self.status()
            candidate = self.load(target)
            state = {"active_version": candidate.version, "previous_version": active.version}
            self.save_state(state)
            self.current = candidate, active.version
            ACTIVE_MODEL.info({"version": candidate.version})
            logger.info("Activated model %s (previous: %s)", candidate.version, active.version)
            return state
        finally:
            self.change_lock.release()

    def save_state(self, state):
        if self.state_path is None:
            raise RuntimeError("Persistent model state is required for activation")
        with NamedTemporaryFile(mode="w", dir=self.state_path.parent, delete=False) as stream:
            temporary_path = Path(stream.name)
            try:
                json.dump(state, stream)
                stream.flush()
                os.fsync(stream.fileno())
                os.replace(temporary_path, self.state_path)
            finally:
                temporary_path.unlink(missing_ok=True)
