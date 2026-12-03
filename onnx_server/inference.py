import json
from io import BytesIO
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
from prometheus_client import Histogram
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

PACKAGE_DIR = Path(__file__).resolve().parent
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_IMAGE_PIXELS = 16_000_000
IMAGE_FORMATS = ("JPEG", "PNG", "WEBP")
BASELINE_VERSION = "efficientnet-lite4-int8"

STAGE_DURATION = Histogram(
    "prediction_stage_duration_seconds", "Time spent in prediction stages", ["stage"]
)


class InvalidImage(ValueError):
    pass


class ImageTooLarge(InvalidImage):
    pass


def decode_image(payload: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(payload), formats=IMAGE_FORMATS) as source:
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise ImageTooLarge("Image exceeds the 16 megapixel limit")
            return ImageOps.exif_transpose(source).convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ImageTooLarge("Image exceeds the 16 megapixel limit") from exc
    except InvalidImage:
        raise
    except (OSError, SyntaxError, ValueError) as exc:
        raise InvalidImage("Expected a valid JPEG, PNG, or WebP image") from exc


class Preprocessing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    height: int = Field(default=224, ge=1, le=1024)
    width: int = Field(default=224, ge=1, le=1024)
    layout: Literal["NHWC", "NCHW"] = "NHWC"
    crop_fraction: float = Field(default=0.875, ge=0.05, le=1)
    pixel_offset: tuple[FiniteFloat, FiniteFloat, FiniteFloat] = (127, 127, 127)
    pixel_scale: tuple[FiniteFloat, FiniteFloat, FiniteFloat] = (128, 128, 128)
    output: Literal["probabilities", "logits"] = "probabilities"


class Classifier:
    def __init__(
        self,
        version: str,
        model_path: Path,
        labels_path: Path,
        preprocessing: Preprocessing,
        threads: int,
    ):
        self.version = version
        labels = json.loads(labels_path.read_text())
        if not isinstance(labels, list) or not labels or any(
            not isinstance(label, str) or not label.strip() for label in labels
        ):
            raise ValueError("Labels must be a nonempty JSON array of class names")
        self.labels = labels
        self.preprocessing = preprocessing
        self.offset = np.array(preprocessing.pixel_offset, dtype=np.float32)
        self.scale = np.array(preprocessing.pixel_scale, dtype=np.float32)
        if not np.isfinite(self.offset).all() or not np.isfinite(self.scale).all() or np.any(self.scale <= 0):
            raise ValueError("Pixel normalization requires finite offsets and positive scales")
        options = ort.SessionOptions()
        options.log_severity_level = 3
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(
            str(model_path),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        height, width = preprocessing.height, preprocessing.width
        shape = (1, height, width, 3) if preprocessing.layout == "NHWC" else (1, 3, height, width)
        if len(inputs) != 1 or not self.matches_tensor(inputs[0], shape):
            raise ValueError("Model input must be a float32 RGB tensor matching the declared layout and dimensions")
        if len(outputs) != 1 or not self.matches_tensor(outputs[0], (1, len(labels))):
            raise ValueError("Model output must be a float32 score vector matching the label count")
        self.input_name = inputs[0].name

    @staticmethod
    def matches_tensor(tensor, shape):
        return tensor.type == "tensor(float)" and len(tensor.shape) == len(shape) and all(
            not isinstance(actual, int) or actual == expected
            for actual, expected in zip(tensor.shape, shape)
        )

    def predict(self, payload: bytes) -> dict:
        with STAGE_DURATION.labels("decode").time():
            image = decode_image(payload)
        with STAGE_DURATION.labels("preprocess").time():
            config = self.preprocessing
            crop_width, crop_height = config.width, config.height
            resize_width = int(crop_width / config.crop_fraction)
            resize_height = int(crop_height / config.crop_fraction)
            if image.width * resize_height >= image.height * resize_width:
                width = image.width * resize_height // image.height
                height = resize_height
            else:
                width = resize_width
                height = image.height * resize_width // image.width
            left = (width - crop_width) // 2
            top = (height - crop_height) // 2
            # Sample the center crop directly to avoid allocating a potentially very wide intermediate.
            box = (
                left * image.width / width,
                top * image.height / height,
                (left + crop_width) * image.width / width,
                (top + crop_height) * image.height / height,
            )
            cropped = image.resize((crop_width, crop_height), Image.Resampling.BILINEAR, box=box)
            pixels = np.array(cropped, dtype=np.float32)
            pixels -= self.offset
            pixels /= self.scale
            if config.layout == "NCHW":
                pixels = np.ascontiguousarray(pixels.transpose(2, 0, 1))
        with STAGE_DURATION.labels("inference").time():
            output = self.session.run(None, {self.input_name: pixels[None]})[0]
            if output.shape != (1, len(self.labels)) or not np.isfinite(output).all():
                raise ValueError("Model returned invalid scores")
            scores = output[0]
            if config.output == "logits":
                scores = np.exp(scores.astype(np.float64) - float(np.max(scores)))
                scores /= scores.sum()
            elif np.any(scores < 0) or np.any(scores > 1) or not np.isclose(scores.sum(), 1, atol=1e-3):
                raise ValueError("Model output is not a probability distribution")
        index = int(np.argmax(scores))
        return {
            "predicted_label": self.labels[index],
            "confidence": float(scores[index]),
            "model_version": self.version,
        }
