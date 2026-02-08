"""
Export the first decodable observation image from the first N RLDS episodes.

Usage:
  ./.robosearch/bin/python export_first_100_images.py
  ./.robosearch/bin/python export_first_100_images.py --max-records 100 --output-dir data/first_100_record_images
  ./.robosearch/bin/python export_first_100_images.py --dataset-dir data/droid_100/1.0.0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import tensorflow_datasets as tfds
from PIL import Image


def find_dataset_dir(data_root: Path) -> Path:
    candidates = sorted(
        p.parent for p in data_root.rglob("dataset_info.json") if "_.gstmp" not in str(p)
    )
    if not candidates:
        raise FileNotFoundError(f"No dataset_info.json found under {data_root}")
    return candidates[0]


def to_numpy(value: Any):
    if hasattr(value, "numpy"):
        return value.numpy()
    return value


def export_first_images(dataset_dir: Path, output_dir: Path, max_records: int) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    builder = tfds.builder_from_directory(str(dataset_dir))
    dataset = builder.as_dataset(split="train")

    exported = []
    scanned = 0

    for episode_idx, episode in enumerate(dataset):
        if scanned >= max_records:
            break

        scanned += 1
        steps = episode.get("steps", [])
        saved = False

        for step_idx, step in enumerate(steps):
            observation = step.get("observation", {})
            if not observation:
                continue

            image_keys = [k for k in observation.keys() if "image" in str(k).lower()]
            for key in image_keys:
                arr = to_numpy(observation[key])
                try:
                    image = Image.fromarray(arr)
                except Exception:
                    continue

                out_path = output_dir / f"record_{episode_idx:04d}_first.jpg"
                image.save(out_path)
                exported.append(
                    {
                        "record_index": episode_idx,
                        "step_index": step_idx,
                        "observation_key": str(key),
                        "file": str(out_path),
                    }
                )
                saved = True
                break

            if saved:
                break

    summary = {
        "dataset_dir": str(dataset_dir),
        "output_dir": str(output_dir),
        "requested_records": max_records,
        "records_scanned": scanned,
        "images_exported": len(exported),
        "exports": exported,
    }

    (output_dir / "meta.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export first decodable image from the first N RLDS records."
    )
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Path containing dataset_info.json (e.g. data/droid_100/1.0.0).",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("data"),
        help="Root path to search when --dataset-dir is not provided.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/first_100_record_images"),
        help="Folder to write exported images.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=100,
        help="Number of records (episodes) to process.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_dir = args.dataset_dir if args.dataset_dir else find_dataset_dir(args.data_root)
    result = export_first_images(dataset_dir, args.output_dir, args.max_records)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
