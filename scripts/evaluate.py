"""Evaluate a bundled or staged model against the Oxford-IIIT Pet sample."""

import argparse
import hashlib
import json
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "evaluation/pets.json"
BASELINE = "efficientnet-lite4-int8"


def selected_images(manifest):
    for breed, acceptable in manifest["breeds"].items():
        indices = manifest["sample_indices"].get(breed, range(1, manifest["images_per_breed"] + 1))
        for index in indices:
            yield f"{breed}_{index}.jpg", breed, acceptable


def extract_selected(archive, destination, names, expected_sha256):
    digest = hashlib.sha256()
    with archive.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise ValueError("Archive SHA-256 does not match the evaluation manifest")
    pending = {f"images/{name}": name for name in names}
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r|gz") as source:
        for member in source:
            name = pending.get(member.name.removeprefix("./"))
            if name is None or not member.isfile():
                continue
            if member.size > 8 * 1024 * 1024:
                raise ValueError(f"{name} exceeds the image size limit")
            with source.extractfile(member) as image:
                (destination / name).write_bytes(image.read())
            del pending[member.name.removeprefix("./")]
            if not pending:
                return
    raise ValueError(f"Missing archive members: {', '.join(pending)}")


def evaluate(images, samples, packages, version, threads):
    from onnx_server.model_registry import ModelRegistry

    registry = ModelRegistry(threads, packages, None)
    model = registry.active if version == BASELINE else registry.load(version)
    by_breed = {}
    predictions = []
    for filename, breed, acceptable in samples:
        try:
            result = model.predict((images / filename).read_bytes())
        except (OSError, ValueError) as exc:
            raise ValueError(f"{filename}: {exc}") from exc
        label = result["predicted_label"]
        correct = label in acceptable
        counts = by_breed.setdefault(breed, {"correct": 0, "total": 0})
        counts["total"] += 1
        counts["correct"] += correct
        predictions.append({
            "image": filename, "breed": breed, "acceptable_labels": acceptable,
            "label": label, "confidence": result["confidence"], "correct": correct,
        })
    correct = sum(counts["correct"] for counts in by_breed.values())
    return {
        "model_version": version, "threads": threads, "correct": correct,
        "total": len(predictions), "top1_accuracy": correct / len(predictions),
        "by_breed": by_breed, "predictions": predictions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", required=True, type=Path)
    parser.add_argument("--archive", type=Path, help="extract the selected files before evaluating")
    parser.add_argument("--prepare-only", action="store_true", help="extract files without running inference")
    parser.add_argument("--packages", default=Path("models"), type=Path)
    parser.add_argument("--version", default=BASELINE)
    parser.add_argument("--threads", default=2, type=int)
    args = parser.parse_args()
    if args.prepare_only and args.archive is None:
        parser.error("--prepare-only requires --archive")
    if args.threads < 0:
        parser.error("--threads must be nonnegative")
    manifest = json.loads(MANIFEST.read_text())
    samples = list(selected_images(manifest))
    try:
        if args.archive:
            extract_selected(
                args.archive, args.images, (name for name, _, _ in samples), manifest["archive_sha256"]
            )
        if not args.prepare_only:
            report = evaluate(args.images, samples, args.packages, args.version, args.threads)
            print(json.dumps(report, indent=2))
    except (OSError, tarfile.TarError, ValueError) as exc:
        parser.exit(1, f"Evaluation failed: {exc}\n")


if __name__ == "__main__":
    main()
