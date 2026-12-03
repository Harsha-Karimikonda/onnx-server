# ONNX Image Prediction Server

A local, CPU-first image classifier with a browser UI, a FastAPI API, and ONNX Runtime. The default deployment includes EfficientNet-Lite4 INT8 and its full ImageNet label map.

## Run

```sh
docker compose up --build --wait
```

Open [the browser UI](http://localhost:8080/) and choose a JPEG, PNG, or WebP file. The demo binds to loopback. Set `APP_PORT` to use a different local port.

For a Python-only run, use Python 3.12, install `requirements.txt`, then run `python -m uvicorn onnx_server.api:app --port 8080`. The `main:app` entry point also works.

## Repository layout

| Path | Contents |
| --- | --- |
| `onnx_server/` | FastAPI routes, inference, model registry, bundled model and labels, and browser assets |
| `tests/` | Smoke tests and sample images |
| `docker-compose.yml` and `compose.models.yml` | Default deployment and optional model registry |
| `prometheus/` | Configuration for the optional monitoring profile |
| `legacy/go-gateway/` | Archived Go gateway and original template |

## Predict

Send the image bytes as the request body.

```sh
curl --fail-with-body http://localhost:8080/predict \
  -H 'Content-Type: image/png' \
  --data-binary @tests/fixtures/chelsea.png
```

The response includes `predicted_label`, `confidence` from 0 to 1, and `model_version`. The file limit is 8 MiB and the decoded image limit is 16 megapixels. `POST /train` is a deprecated alias for prediction. Use `GET /readyz` for readiness and `GET /metrics` for Prometheus metrics.

Existing JSON clients can send `{"image_url":"https://example.org/photo.png"}` after the operator adds the exact public HTTPS hostname to the comma-separated `ALLOWED_IMAGE_HOSTS` setting. URL fetching is disabled by default. The service accepts direct HTTPS responses from public IP addresses using port 443.

## Activate and roll back model versions

The optional model registry accepts packages staged by the local operator. Keep each package directory immutable while deployed. Use trusted, self-contained ONNX models with one float32 RGB input and one float32 classification output, using a batch size of one.

```text
models/
└── example-v2/
    ├── model.onnx
    ├── labels.json
    ├── manifest.json
    └── smoke.png
```

`labels.json` is an array of class names in output-index order. The manifest requires the expected top label for `smoke.png`. Omit `preprocessing` to use the EfficientNet defaults, or supply settings for the model as shown below.

```json
{
  "smoke_label": "Egyptian cat",
  "preprocessing": {
    "height": 224,
    "width": 224,
    "layout": "NHWC",
    "crop_fraction": 0.875,
    "pixel_offset": [127, 127, 127],
    "pixel_scale": [128, 128, 128],
    "output": "probabilities"
  }
}
```

The server preserves aspect ratio and center-crops the resized image. Channel normalization is `(pixel - pixel_offset) / pixel_scale`. Supported layouts are `NHWC` and `NCHW`. Set `output` to `logits` if the server should apply softmax.

Start the local deployment with the registry override and a private bearer token.

```sh
mkdir -p models
export MODEL_ADMIN_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
docker compose -f docker-compose.yml -f compose.models.yml up --build --wait
```

Activate a staged version and check the active and previous versions.

```sh
curl --fail-with-body http://localhost:8080/admin/models/activate \
  -H "Authorization: Bearer $MODEL_ADMIN_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"version":"example-v2"}'

curl --fail-with-body http://localhost:8080/admin/models \
  -H "Authorization: Bearer $MODEL_ADMIN_TOKEN"

curl --fail-with-body -X POST http://localhost:8080/admin/models/rollback \
  -H "Authorization: Bearer $MODEL_ADMIN_TOKEN"
```

Activation verifies the model tensor contract and runs the smoke prediction before switching sessions. Failed candidates leave the active model serving. In-flight predictions finish with their original session. Active and previous versions survive container restarts in the Compose volume. Keep both package directories available for startup and rollback. The built-in model is available as `efficientnet-lite4-int8`.

## Asset sources

- The bundled [EfficientNet-Lite4 ONNX model](https://huggingface.co/onnxmodelzoo/efficientnet-lite4-11-int8) uses the [published TensorFlow TPU ImageNet label map](https://storage.googleapis.com/cloud-tpu-checkpoints/efficientnet/eval_data/labels_map.txt).
- The [scikit-image test images](https://scikit-image.org/docs/stable/api/skimage.data.html) are Chelsea by Stefan van der Walt (CC0) and NASA's photograph of Eileen Collins (public domain).
