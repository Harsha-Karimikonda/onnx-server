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
| `tests/` and `scripts/` | Smoke tests, sample images, and the benchmark runner |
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

## Verify and measure

```sh
python3 tests/smoke.py
python3 scripts/benchmark.py
docker compose exec -T inference grep VmHWM /proc/1/status
```

The benchmark uses two local images, six warmup requests, and 96 timed predictions at each of three concurrency levels. For comparison, start the same service with `ORT_INTRA_THREADS=0 docker compose up --wait --force-recreate` and repeat with `ORT_INTRA_THREADS=2`. The Compose default limits the service to four CPU cores, 768 MiB of memory, and four in-flight predictions. `MAX_INFLIGHT` and `ORT_INTRA_THREADS` are adjustable. The service logs model load time at startup.

On Apple silicon, each setting was tested in two fresh containers. All runs served both fixtures with the expected labels and zero errors.

| Concurrent clients | Automatic ONNX threading p95 | Two threads p95 | Two threads throughput |
| --- | ---: | ---: | ---: |
| 1 | 88–97 ms | 13 ms | 87 predictions/s |
| 4 | 180–187 ms | 35–36 ms | 164–167 predictions/s |
| 8 | 267–291 ms | 51–52 ms | 182–185 predictions/s |

Peak process RSS was approximately 177 MiB in the thread comparison. The final build measured approximately 188 MiB at peak and a p95 of 51 ms at eight concurrent requests. With the image already built, a fresh container reached Compose readiness in about 2 seconds and initialized the model in about 31 ms. These results describe the local fixtures and Docker allocation.

To start optional monitoring, run `docker compose --profile monitoring up --wait`. Prometheus is on [localhost:19090](http://localhost:19090) and Grafana is on [localhost:3000](http://localhost:3000). In Grafana, use `http://prometheus:9090` as the Prometheus data source URL. Prediction stage timings cover image decoding, preprocessing, and inference.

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

With the same `MODEL_ADMIN_TOKEN` in your shell, use the operator CLI to check status, activate a staged version, or roll back. Each command confirms the active version through the readiness endpoint.

```sh
python scripts/modelctl.py status
python scripts/modelctl.py activate example-v2
python scripts/modelctl.py rollback
```

Use `--url` before the command to select a different server. The same operations are also available through the HTTP API.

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

The registry was also exercised with [MobileNetV2-7 from the ONNX Model Zoo](https://huggingface.co/onnxmodelzoo/mobilenetv2-7). Both models classified Chelsea as Egyptian cat. In a side-by-side run with eight clients, EfficientNet served 161 predictions/s at 61 ms p95 and MobileNet served 138 predictions/s at 74 ms p95. The two fixtures are for throughput and regression checks. Accuracy comparisons require a labeled evaluation set.

## Evaluate accuracy

The evaluation manifest selects ten Oxford-IIIT Pet images for each of five breeds with ImageNet labels. It records the source archive and its SHA-256. The sample measures breed classification under these conditions.

Download `images.tar.gz` from the [Oxford-IIIT Pet dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/). With the Python dependencies installed, run this from the repository root.

```sh
python -m scripts.evaluate --archive /path/to/images.tar.gz --images /tmp/onnx-pets > evaluation.json
```

The evaluator extracts the 50 selected images. It runs inference offline and reports top-1 accuracy, counts by breed, and each prediction with its expected label. To reuse the extracted images, omit `--archive`. To evaluate a staged model, pass `--packages /path/to/models --version VERSION`.

See the [EfficientNet and MobileNetV2 comparison](evaluation/comparison.md) for results and reproduction steps.

The [local workload baseline](evaluation/workload.md) measures the prediction API with all 50 images at three concurrency levels.

## Asset sources

- The bundled [EfficientNet-Lite4 ONNX model](https://huggingface.co/onnxmodelzoo/efficientnet-lite4-11-int8) uses the [published TensorFlow TPU ImageNet label map](https://storage.googleapis.com/cloud-tpu-checkpoints/efficientnet/eval_data/labels_map.txt).
- The [scikit-image test images](https://scikit-image.org/docs/stable/api/skimage.data.html) are Chelsea by Stefan van der Walt (CC0) and NASA's photograph of Eileen Collins (public domain).
