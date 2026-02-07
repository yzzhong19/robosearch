import sys
import types
import unittest


def _install_dependency_stubs() -> None:
    """Install lightweight stubs for heavy optional dependencies."""
    if "numpy" not in sys.modules:
        np_stub = types.ModuleType("numpy")

        class _RandomStub:
            @staticmethod
            def choice(population, size=1, replace=False):
                del replace
                return list(range(min(size, population)))

        np_stub.random = _RandomStub()
        sys.modules["numpy"] = np_stub

    if "tensorflow_datasets" not in sys.modules:
        tfds_stub = types.ModuleType("tensorflow_datasets")
        tfds_stub.builder_from_directory = lambda *_args, **_kwargs: None
        sys.modules["tensorflow_datasets"] = tfds_stub

    if "sentence_transformers" not in sys.modules:
        st_stub = types.ModuleType("sentence_transformers")

        class _SentenceTransformer:
            def __init__(self, *_args, **_kwargs):
                pass

            def encode(self, *_args, **_kwargs):
                return []

        st_stub.SentenceTransformer = _SentenceTransformer
        sys.modules["sentence_transformers"] = st_stub

    if "faiss" not in sys.modules:
        faiss_stub = types.ModuleType("faiss")
        faiss_stub.read_index = lambda *_args, **_kwargs: None
        faiss_stub.write_index = lambda *_args, **_kwargs: None
        faiss_stub.IndexFlatL2 = object
        faiss_stub.IndexIVFFlat = object
        sys.modules["faiss"] = faiss_stub


_install_dependency_stubs()
sys.modules.pop("search_engine", None)

from search_engine import DroidSearchEngine  # noqa: E402


class SearchEngineStructuredTests(unittest.TestCase):
    def setUp(self):
        self.engine = DroidSearchEngine()
        self.engine.is_ready = True

    def test_structured_search_strict_filters_all_requested_fields(self):
        self.engine.search = lambda *_args, **_kwargs: [
            {
                "episode_id": 1,
                "combined_text": "pick up mug on kitchen counter",
                "language_instruction": "pick up mug",
                "episode_metadata": {"scene": "kitchen counter"},
            },
            {
                "episode_id": 2,
                "combined_text": "pick up spoon in kitchen",
                "language_instruction": "pick up spoon",
                "episode_metadata": {"scene": "kitchen"},
            },
        ]
        self.engine.search_by_keywords = lambda *_args, **_kwargs: []

        results = self.engine.search_structured(
            query="pick up",
            action="pick up",
            item="mug",
            scene="kitchen",
            limit=10,
            strict=True,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["episode_id"], 1)
        self.assertEqual(set(results[0]["matched_fields"]), {"action", "item", "scene"})

    def test_structured_search_fallback_to_keyword_search(self):
        self.engine.search = lambda *_args, **_kwargs: []
        self.engine.search_by_keywords = lambda *_args, **_kwargs: [
            {
                "episode_id": 3,
                "combined_text": "grasp red cube from shelf",
                "language_instruction": "grasp red cube",
                "episode_metadata": {"scene": "storage shelf"},
            }
        ]

        results = self.engine.search_structured(
            query="grasp",
            item="cube",
            scene="shelf",
            limit=5,
            strict=True,
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["episode_id"], 3)
        self.assertEqual(set(results[0]["matched_fields"]), {"item", "scene"})

    def test_build_searchable_text_includes_episode_metadata(self):
        text = self.engine._build_searchable_text(
            {
                "combined_text": "",
                "language_instruction": "open drawer",
                "episode_metadata": {"room": "kitchen", "surface": "counter"},
            }
        )
        self.assertIn("open drawer", text)
        self.assertIn("kitchen", text)
        self.assertIn("counter", text)


if __name__ == "__main__":
    unittest.main()
