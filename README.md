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
| `tests/fixtures/` | Sample images |
| `docker-compose.yml` | Default deployment and optional monitoring |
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

## Asset sources

- The bundled [EfficientNet-Lite4 ONNX model](https://huggingface.co/onnxmodelzoo/efficientnet-lite4-11-int8) uses the [published TensorFlow TPU ImageNet label map](https://storage.googleapis.com/cloud-tpu-checkpoints/efficientnet/eval_data/labels_map.txt).
- The [scikit-image test images](https://scikit-image.org/docs/stable/api/skimage.data.html) are Chelsea by Stefan van der Walt (CC0) and NASA's photograph of Eileen Collins (public domain).
