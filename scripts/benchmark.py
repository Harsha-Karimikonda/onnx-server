"""Run a repeatable CPU inference benchmark against a running service."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.error import URLError
from urllib.request import Request, urlopen

FIXTURES = Path(__file__).resolve().parents[1] / "tests/fixtures"


def request_prediction(url, payload):
    started = perf_counter()
    try:
        request = Request(url + "/predict", payload, {"Content-Type": "image/png"})
        with urlopen(request, timeout=15) as response:
            result = json.load(response)
        return (perf_counter() - started) * 1000, result["predicted_label"]
    except (URLError, TimeoutError) as exc:
        return None, str(exc)


def metrics(url):
    with urlopen(url + "/metrics", timeout=5) as response:
        return {
            key: float(value)
            for key, value in (line.rsplit(" ", 1) for line in response.read().decode().splitlines()
                               if line and not line.startswith("#"))
        }


def benchmark(url, requests, payloads, expected, concurrency):
    before = metrics(url)
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(
            lambda index: request_prediction(url, payloads[index % len(payloads)]),
            range(requests),
        ))
    elapsed = perf_counter() - started
    after = metrics(url)
    samples = sorted(duration for duration, _ in results if duration is not None)
    labels_differ = sum(
        duration is not None and label != expected[index % len(expected)]
        for index, (duration, label) in enumerate(results)
    )
    averages = {}
    for stage in ("decode", "preprocess", "inference"):
        count = f'prediction_stage_duration_seconds_count{{stage="{stage}"}}'
        total = f'prediction_stage_duration_seconds_sum{{stage="{stage}"}}'
        calls = after.get(count, 0) - before.get(count, 0)
        if calls:
            averages[stage] = round(1000 * (after[total] - before.get(total, 0)) / calls, 2)
    return {
        "concurrency": concurrency,
        "p50_ms": round(median(samples), 2) if samples else None,
        "p95_ms": round(samples[ceil(len(samples) * 0.95) - 1], 2) if samples else None,
        "predictions_per_second": round(len(samples) / elapsed, 2),
        "errors": requests - len(samples),
        "label_mismatches": labels_differ,
        "mean_stage_ms": averages,
        "resident_mib": round(after["process_resident_memory_bytes"] / 1024**2, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--requests", type=int, default=96, help="requests per concurrency level")
    parser.add_argument(
        "--expected-labels", nargs=2, default=("Egyptian cat", "football helmet"),
        metavar=("CHELSEA", "ASTRONAUT"), help="expected top label for each fixture",
    )
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be at least 1")
    payloads = [(FIXTURES / name).read_bytes() for name in ("chelsea.png", "astronaut.png")]
    expected = args.expected_labels
    for _ in range(3):
        for payload, label in zip(payloads, expected):
            duration, result = request_prediction(args.url, payload)
            if duration is None or result != label:
                parser.exit(1, f"Warmup expected {label}, received {result}\n")
    failed = False
    for concurrency in (1, 4, 8):
        result = benchmark(args.url, args.requests, payloads, expected, concurrency)
        print(json.dumps(result), flush=True)
        failed |= bool(result["errors"] or result["label_mismatches"])
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
