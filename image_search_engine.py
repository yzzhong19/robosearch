"""
Image embedding index/search for local robotics images.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

import config


class ImageSearchEngine:
    def __init__(self):
        self.model = None
        self.image_metadata: List[Dict] = []
        self.image_embeddings = None
        self.faiss_index = None
        self.is_ready = False

    def load_model(self) -> None:
        if self.model is None:
            self.model = SentenceTransformer(config.IMAGE_EMBEDDING_MODEL)

    @staticmethod
    def _is_image_file(path: Path) -> bool:
        return path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

    def discover_images(self, root: Path | None = None) -> List[Path]:
        root = root or config.DATASET_DIR
        if not root.exists():
            return []
        image_files = [
            path
            for path in root.rglob("*")
            if path.is_file() and self._is_image_file(path)
        ]
        image_files.sort()
        return image_files[: config.MAX_IMAGE_FILES_TO_INDEX]

    @staticmethod
    def _to_numpy(value):
        if hasattr(value, "numpy"):
            return value.numpy()
        return value

    @staticmethod
    def _to_media_relative_path(img_path: Path) -> str:
        """
        Return a path relative to DATA_DIR for Flask media serving.
        """
        data_root = config.DATA_DIR.resolve()
        resolved = img_path.resolve()
        if resolved.is_relative_to(data_root):
            return str(resolved.relative_to(data_root))
        return str(img_path)

    @staticmethod
    def _normalize_relative_path(raw_relative_path: str, raw_path: str = "") -> str:
        """
        Normalize metadata path to be relative to DATA_DIR for `/media/<path>`.
        Handles legacy values like `data/foo.jpg` and absolute paths.
        """
        data_root = config.DATA_DIR.resolve()
        candidate = (raw_relative_path or "").strip()
        fallback = (raw_path or "").strip()

        # If legacy metadata contains "data/<...>", strip the prefix.
        if candidate.startswith("data/"):
            return candidate[len("data/") :]

        # If absolute path under DATA_DIR, convert to data-relative.
        try:
            p = Path(candidate).resolve()
            if p.is_absolute() and p.is_relative_to(data_root):
                return str(p.relative_to(data_root))
        except Exception:
            pass

        # If candidate is already a normal relative path, keep it.
        if candidate:
            return candidate

        # Fall back to raw_path if present.
        try:
            p = Path(fallback).resolve()
            if p.is_absolute() and p.is_relative_to(data_root):
                return str(p.relative_to(data_root))
        except Exception:
            pass

        if fallback.startswith("data/"):
            return fallback[len("data/") :]
        return fallback

    def _discover_rlds_dataset_dirs(self) -> List[Path]:
        return sorted(info.parent for info in config.DATASET_DIR.rglob("dataset_info.json"))

    def _extract_images_from_rlds(self) -> Dict:
        """
        Extract a small number of frames from RLDS TFRecord datasets into IMAGE_FRAME_DIR.
        """
        try:
            import tensorflow_datasets as tfds
            from PIL import Image
        except Exception as exc:
            return {
                "success": False,
                "error": (
                    "No image files found and RLDS decoding dependencies are missing. "
                    f"Install tensorflow + tensorflow-datasets + Pillow. ({exc})"
                ),
            }

        dataset_dirs = self._discover_rlds_dataset_dirs()
        if not dataset_dirs:
            return {"success": False, "error": "No RLDS dataset_info.json found under data directory"}

        saved_count = 0
        episode_count = 0
        config.IMAGE_FRAME_DIR.mkdir(parents=True, exist_ok=True)

        for dataset_dir in dataset_dirs:
            try:
                ds_builder = tfds.builder_from_directory(str(dataset_dir))
                split_data = ds_builder.as_dataset(split="train")
            except Exception:
                continue

            for episode in split_data:
                if episode_count >= config.MAX_IMAGE_EPISODES_TO_EXTRACT:
                    break

                steps = episode.get("steps", [])
                frame_in_episode = 0
                for step_idx, step in enumerate(steps):
                    if frame_in_episode >= config.MAX_IMAGE_FRAMES_PER_EPISODE:
                        break

                    observation = step.get("observation", {})
                    if not observation:
                        continue

                    image_keys = [k for k in observation.keys() if "image" in str(k).lower()]
                    if not image_keys:
                        continue

                    image_value = self._to_numpy(observation[image_keys[0]])
                    if image_value is None:
                        continue

                    try:
                        image = Image.fromarray(image_value)
                    except Exception:
                        continue

                    out_path = config.IMAGE_FRAME_DIR / f"ep{episode_count:05d}_step{step_idx:03d}.jpg"
                    image.save(out_path)
                    saved_count += 1
                    frame_in_episode += 1

                episode_count += 1

        if saved_count == 0:
            return {"success": False, "error": "RLDS decode ran but no frames were extracted"}
        return {"success": True, "num_extracted": saved_count}

    def _index_exists(self) -> bool:
        return (
            config.IMAGE_METADATA_FILE.exists()
            and config.IMAGE_EMBEDDINGS_FILE.exists()
            and config.IMAGE_FAISS_INDEX_FILE.exists()
        )

    def build_index(self, force_rebuild: bool = False) -> Dict:
        if not force_rebuild and self._index_exists():
            return self.load_index()

        image_paths = self.discover_images()
        if not image_paths:
            extract_result = self._extract_images_from_rlds()
            if not extract_result.get("success"):
                return {"success": False, "error": extract_result.get("error")}
            image_paths = self.discover_images(config.IMAGE_FRAME_DIR)
            if not image_paths:
                return {"success": False, "error": "No extracted frames found for image indexing"}

        self.load_model()
        try:
            from PIL import Image  # local import to avoid hard startup failure
        except Exception as exc:
            return {"success": False, "error": f"Pillow is required for image indexing: {exc}"}

        images = []
        metadata = []
        for img_path in image_paths:
            try:
                image = Image.open(img_path).convert("RGB")
                images.append(image)
                metadata.append(
                    {
                        "path": str(img_path.resolve()),
                        "relative_path": self._to_media_relative_path(img_path),
                        "filename": img_path.name,
                    }
                )
            except Exception:
                continue

        if not images:
            return {"success": False, "error": "No readable images found"}

        embeddings = self.model.encode(images, convert_to_numpy=True, show_progress_bar=True)
        embeddings = embeddings.astype("float32")
        faiss.normalize_L2(embeddings)

        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)

        self.image_metadata = metadata
        self.image_embeddings = embeddings
        self.faiss_index = index
        self.is_ready = True
        self._save_index()

        return {
            "success": True,
            "num_images": len(metadata),
            "embedding_dim": embeddings.shape[1],
        }

    def _save_index(self) -> None:
        with open(config.IMAGE_METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(self.image_metadata, f, indent=2)
        np.save(config.IMAGE_EMBEDDINGS_FILE, self.image_embeddings)
        faiss.write_index(self.faiss_index, str(config.IMAGE_FAISS_INDEX_FILE))

    def load_index(self) -> Dict:
        try:
            with open(config.IMAGE_METADATA_FILE, "r", encoding="utf-8") as f:
                self.image_metadata = json.load(f)
            # Normalize legacy metadata paths in-memory (and persist if changed).
            changed = False
            for item in self.image_metadata:
                normalized = self._normalize_relative_path(
                    item.get("relative_path", ""),
                    item.get("path", ""),
                )
                if normalized and item.get("relative_path") != normalized:
                    item["relative_path"] = normalized
                    changed = True
            self.image_embeddings = np.load(config.IMAGE_EMBEDDINGS_FILE)
            self.faiss_index = faiss.read_index(str(config.IMAGE_FAISS_INDEX_FILE))
            self.load_model()
            self.is_ready = True
            if changed:
                with open(config.IMAGE_METADATA_FILE, "w", encoding="utf-8") as f:
                    json.dump(self.image_metadata, f, indent=2)
            return {"success": True, "num_images": len(self.image_metadata)}
        except Exception as exc:
            return {"success": False, "error": f"Failed to load image index: {exc}"}

    def initialize(self) -> Dict:
        load_result = self.load_index()
        if load_result.get("success"):
            return load_result
        return self.build_index(force_rebuild=False)

    def _search_embedding(self, query_embedding: np.ndarray, limit: int) -> List[Dict]:
        if not self.is_ready:
            init_result = self.initialize()
            if not init_result.get("success"):
                return []

        limit = min(limit, config.MAX_IMAGE_SEARCH_LIMIT)
        query_embedding = query_embedding.astype("float32")
        faiss.normalize_L2(query_embedding)
        scores, indices = self.faiss_index.search(query_embedding, min(limit, self.faiss_index.ntotal))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            item = self.image_metadata[idx].copy()
            item["similarity_score"] = float(score)
            results.append(item)
        return results

    def search_by_text(self, text_query: str, limit: int = None) -> List[Dict]:
        if limit is None:
            limit = config.IMAGE_SEARCH_LIMIT
        if not text_query.strip():
            return []
        self.load_model()
        query_embedding = self.model.encode([text_query], convert_to_numpy=True)
        return self._search_embedding(query_embedding, limit)

    def search_by_image(self, image_path: Path, limit: int = None) -> List[Dict]:
        if limit is None:
            limit = config.IMAGE_SEARCH_LIMIT
        self.load_model()
        from PIL import Image
        image = Image.open(image_path).convert("RGB")
        query_embedding = self.model.encode([image], convert_to_numpy=True)
        return self._search_embedding(query_embedding, limit)
