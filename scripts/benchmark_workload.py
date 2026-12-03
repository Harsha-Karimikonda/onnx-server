"""Measure the local prediction API with the labeled pet-image sample."""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from math import ceil
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from scripts.evaluate import MANIFEST, selected_images


def predict(url, sample):
    payload, acceptable = sample
    request = Request(url + "/predict", payload, {"Content-Type": "image/jpeg"})
    started = perf_counter()
    try:
        with urlopen(request, timeout=15) as response:
            result = json.load(response)
        return 200, (perf_counter() - started) * 1000, result["predicted_label"] in acceptable
    except HTTPError as exc:
        status = exc.code
        exc.close()
        return status, None, False
    except (URLError, TimeoutError, KeyError, ValueError):
        return "client_error", None, False


def run(url, samples, clients, requests):
    workload = [samples[index % len(samples)] for index in range(requests)]
    started = perf_counter()
    with ThreadPoolExecutor(max_workers=clients) as pool:
        results = list(pool.map(lambda sample: predict(url, sample), workload))
    elapsed = perf_counter() - started
    statuses = Counter(str(status) for status, _, _ in results)
    timings = sorted(duration for _, duration, _ in results if duration is not None)
    return {
        "clients": clients,
        "requests": requests,
        "statuses": dict(statuses),
        "correct": sum(correct for _, _, correct in results),
        "successful_p95_ms": round(timings[ceil(len(timings) * 0.95) - 1], 2) if timings else None,
        "predictions_per_second": round(len(timings) / elapsed, 2),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--images", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    samples = [
        ((args.images / filename).read_bytes(), acceptable)
        for filename, _, acceptable in selected_images(manifest)
    ]
    url = args.url.rstrip("/")
    for sample in samples[:5]:
        if predict(url, sample)[0] != 200:
            parser.exit(1, "Prediction warmup failed\n")
    failed = False
    for clients, requests in ((1, 200), (4, 200), (128, 200)):
        result = run(url, samples, clients, requests)
        print(json.dumps(result), flush=True)
        statuses = result["statuses"]
        failed |= not statuses.get("200") or bool(statuses.keys() - {"200", "503"})
    raise SystemExit(int(failed))


if __name__ == "__main__":
    main()
