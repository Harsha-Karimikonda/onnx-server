# Local CPU workload baseline

The v0.1.0 release candidate processed all 600 requests. At 128 concurrent clients, successful-request p95 rose to 564 ms while throughput increased to 225 predictions/s. At four clients, p95 was 36 ms at 209 predictions/s.

| Clients | Requests | Correct | p95 | Predictions/s | Busy responses |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 200 | 188 | 10.14 ms | 112.79 | 0 |
| 4 | 200 | 188 | 36.22 ms | 208.54 | 0 |
| 128 | 200 | 188 | 564.03 ms | 224.52 | 0 |

Peak server process RSS across all three runs was 225.8 MiB, as reported by Linux `VmHWM`. The workload sent the same 50 Oxford-IIIT Pet JPEGs four times per level, after five warmup requests. The server ran EfficientNet-Lite4 INT8 on Apple silicon with four Docker CPUs, a 768 MiB memory limit, two ONNX Runtime threads, and four concurrent predictions admitted.

The burst cost far more latency for a modest throughput increase. The next engineering change is to measure how long requests wait for admission and then compare concurrency settings against a defined latency target. This run used one machine and a fixed five-breed sample. Production traffic patterns and accuracy targets still need a use case.

## Reproduce

Prepare the images using the evaluation steps in the README and start the default Compose service.

```sh
python -m scripts.benchmark_workload --images /tmp/onnx-pets
docker compose exec -T inference grep VmHWM /proc/1/status
```

The benchmark reports status counts, correct predictions, p95 among successful requests, and successful predictions per second. It cycles through the same images at every concurrency level.
