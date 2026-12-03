# EfficientNet and MobileNetV2 comparison

Keep EfficientNet-Lite4 INT8 as the default. It classified two more images correctly and served more requests per second at every tested concurrency. MobileNet used about 13 MiB less peak process memory.

## Accuracy

Both models ran offline on the same 50 Oxford-IIIT Pet images. Each of the five breeds contributes ten images. The counts describe this small breed sample.

| Breed | EfficientNet-Lite4 INT8 | MobileNetV2-7 |
| --- | ---: | ---: |
| Persian | 10/10 | 10/10 |
| Siamese | 10/10 | 10/10 |
| Beagle | 9/10 | 7/10 |
| Boxer | 8/10 | 8/10 |
| Pug | 10/10 | 10/10 |
| **Top-1 total** | **47/50 (94%)** | **45/50 (90%)** |

| Image | Expected | EfficientNet | MobileNet |
| --- | --- | --- | --- |
| `beagle_2.jpg` | Beagle | beagle | basset, basset hound |
| `beagle_4.jpg` | Beagle | beagle | Walker hound, Walker foxhound |
| `beagle_10.jpg` | Beagle | muzzle | Walker hound, Walker foxhound |
| `boxer_3.jpg` | Boxer | Border terrier | Brabancon griffon |

## Serving performance

Measured on Apple silicon with four Docker CPUs, a 768 MiB memory limit, two ONNX Runtime threads, and four in-flight requests allowed. Each model started in a fresh server process. The existing API benchmark used two local fixtures, six warmup requests, and 96 timed requests per concurrency level. All timed requests succeeded.

| Concurrent clients | EfficientNet p95 | MobileNet p95 | EfficientNet predictions/s | MobileNet predictions/s |
| --- | ---: | ---: | ---: | ---: |
| 1 | 13.3 ms | 14.5 ms | 84.6 | 77.8 |
| 4 | 27.7 ms | 47.4 ms | 174.1 | 129.2 |
| 8 | 63.2 ms | 65.9 ms | 157.5 | 141.2 |

Peak server process RSS over the three levels, read from Linux `VmHWM`, was 183.3 MiB for EfficientNet and 169.8 MiB for MobileNet.

## Reproduce

Download the published `mobilenetv2-7.onnx`. The evaluated artifact has SHA-256 `c1c513582d56afceff8516c73804e484c81c6a830712ab6d682253f4a3cd042f`. Stage it as `models/mobilenetv2-7/model.onnx`. [ONNX Model Zoo](https://huggingface.co/onnxmodelzoo/mobilenetv2-7)

```sh
cp evaluation/mobilenetv2-7.json models/mobilenetv2-7/manifest.json
cp onnx_server/assets/imagenet-labels.json models/mobilenetv2-7/labels.json
cp tests/fixtures/chelsea.png models/mobilenetv2-7/smoke.png
python -m scripts.evaluate --images /tmp/onnx-pets > efficientnet.json
python -m scripts.evaluate --images /tmp/onnx-pets --version mobilenetv2-7 > mobilenet.json
```

Use the [registry setup and evaluation instructions](../README.md) to prepare the image sample and activate the candidate. Run `python scripts/benchmark.py` on the baseline and `python scripts/benchmark.py --expected-labels 'Egyptian cat' 'barbell'` on the candidate. Start each benchmark with a fresh server process, then read its peak RSS with `docker compose exec -T inference grep VmHWM /proc/1/status`.
