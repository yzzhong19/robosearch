#!/usr/bin/env python3
"""
Quick text-search test for the image index.

Usage:
  ./.robosearch/bin/python run_text_search_test.py --query "red mug on table" --limit 5
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import config
from image_search_engine import ImageSearchEngine


def test_text_search(query: str, limit: int = 5) -> dict:
    """
    Run a text query against the image index and return the results payload.
    """
    engine = ImageSearchEngine()

    # Use existing index if available; otherwise build from current DATASET_DIR.
    init = engine.initialize()
    if not init.get("success"):
        build = engine.build_index(force_rebuild=True)
        if not build.get("success"):
            return {
                "success": False,
                "error": build.get("error", "Failed to initialize or build image index"),
            }

    results = engine.search_by_text(query, limit=limit)
    return {
        "success": True,
        "query": query,
        "limit": limit,
        "num_results": len(results),
        "results": results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a text-search test against the image index.")
    parser.add_argument("--query", required=True, help="Text query to search")
    parser.add_argument("--limit", type=int, default=5, help="Max results")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=None,
        help="Optional dataset directory used only if index must be rebuilt.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dataset_dir is not None:
        config.DATASET_DIR = args.dataset_dir

    output = test_text_search(args.query, limit=args.limit)
    print(json.dumps(output, indent=2))
    return 0 if output.get("success") else 1


if __name__ == "__main__":
    raise SystemExit(main())
