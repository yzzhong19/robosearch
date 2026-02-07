import sys
import tempfile
import types
import unittest
from pathlib import Path


def _install_dependency_stubs() -> None:
    if "numpy" not in sys.modules:
        np_stub = types.ModuleType("numpy")
        np_stub.load = lambda *_args, **_kwargs: []
        np_stub.save = lambda *_args, **_kwargs: None
        sys.modules["numpy"] = np_stub

    if "faiss" not in sys.modules:
        faiss_stub = types.ModuleType("faiss")
        faiss_stub.normalize_L2 = lambda *_args, **_kwargs: None
        faiss_stub.read_index = lambda *_args, **_kwargs: None
        faiss_stub.write_index = lambda *_args, **_kwargs: None
        faiss_stub.IndexFlatIP = object
        sys.modules["faiss"] = faiss_stub

    if "sentence_transformers" not in sys.modules:
        st_stub = types.ModuleType("sentence_transformers")

        class _SentenceTransformer:
            def __init__(self, *_args, **_kwargs):
                pass

            def encode(self, *_args, **_kwargs):
                return [[0.1, 0.2, 0.3]]

        st_stub.SentenceTransformer = _SentenceTransformer
        sys.modules["sentence_transformers"] = st_stub


_install_dependency_stubs()
sys.modules.pop("image_search_engine", None)

from image_search_engine import ImageSearchEngine  # noqa: E402


class ImageSearchEngineTests(unittest.TestCase):
    def test_discover_images_filters_supported_extensions(self):
        engine = ImageSearchEngine()
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "a.jpg").write_text("x", encoding="utf-8")
            (root / "b.png").write_text("x", encoding="utf-8")
            (root / "c.txt").write_text("x", encoding="utf-8")

            discovered = engine.discover_images(root=root)
            names = [p.name for p in discovered]

            self.assertIn("a.jpg", names)
            self.assertIn("b.png", names)
            self.assertNotIn("c.txt", names)

    def test_search_by_text_returns_empty_for_blank_query(self):
        engine = ImageSearchEngine()
        results = engine.search_by_text("   ")
        self.assertEqual(results, [])

    def test_search_by_text_delegates_to_embedding_search(self):
        engine = ImageSearchEngine()
        engine.load_model = lambda: None
        engine.model = types.SimpleNamespace(encode=lambda *_args, **_kwargs: [[0.1, 0.2, 0.3]])
        engine._search_embedding = lambda _query_embedding, limit: [{"filename": "demo.jpg", "similarity_score": 0.9, "limit": limit}]

        results = engine.search_by_text("robot picks cup", limit=7)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["filename"], "demo.jpg")
        self.assertEqual(results[0]["limit"], 7)


if __name__ == "__main__":
    unittest.main()
