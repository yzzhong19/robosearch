"""
Build text and image indexes locally (no UI flow required).

Usage:
  .robosearch/bin/python build_indexes_local.py
"""
from __future__ import annotations

import json

from image_search_engine import ImageSearchEngine
from metadata_indexer import MetadataIndexer


def main():
    print("Building text metadata index...")
    text_result = MetadataIndexer().build_index(force_rebuild=True)
    print(json.dumps({"text_index": text_result}, indent=2))

    print("\nBuilding image index...")
    image_result = ImageSearchEngine().build_index(force_rebuild=True)
    print(json.dumps({"image_index": image_result}, indent=2))

    if not text_result.get("success") or not image_result.get("success"):
        raise SystemExit(1)

    print("\nAll indexes built successfully.")


if __name__ == "__main__":
    main()
