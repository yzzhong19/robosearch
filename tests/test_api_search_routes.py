import sys
import types
import unittest


_INSERTED_STUBS = []


class _ArgsDict(dict):
    def get(self, key, default=None, type=None):  # pylint: disable=redefined-builtin
        value = super().get(key, default)
        if type is not None and value is not None:
            try:
                return type(value)
            except (TypeError, ValueError):
                return default
        return value


def _install_dependency_stubs() -> None:
    """Install lightweight stubs for optional runtime dependencies."""
    if "numpy" not in sys.modules:
        np_stub = types.ModuleType("numpy")

        class _RandomStub:
            @staticmethod
            def choice(population, size=1, replace=False):
                del replace
                return list(range(min(size, population)))

        np_stub.random = _RandomStub()
        sys.modules["numpy"] = np_stub
        _INSERTED_STUBS.append("numpy")

    if "tensorflow_datasets" not in sys.modules:
        tfds_stub = types.ModuleType("tensorflow_datasets")
        tfds_stub.builder_from_directory = lambda *_args, **_kwargs: None
        sys.modules["tensorflow_datasets"] = tfds_stub
        _INSERTED_STUBS.append("tensorflow_datasets")

    if "sentence_transformers" not in sys.modules:
        st_stub = types.ModuleType("sentence_transformers")

        class _SentenceTransformer:
            def __init__(self, *_args, **_kwargs):
                pass

            def encode(self, *_args, **_kwargs):
                return []

        st_stub.SentenceTransformer = _SentenceTransformer
        sys.modules["sentence_transformers"] = st_stub
        _INSERTED_STUBS.append("sentence_transformers")

    if "faiss" not in sys.modules:
        faiss_stub = types.ModuleType("faiss")
        faiss_stub.read_index = lambda *_args, **_kwargs: None
        faiss_stub.write_index = lambda *_args, **_kwargs: None
        faiss_stub.IndexFlatL2 = object
        faiss_stub.IndexIVFFlat = object
        sys.modules["faiss"] = faiss_stub
        _INSERTED_STUBS.append("faiss")

    if "flask" not in sys.modules:
        flask_stub = types.ModuleType("flask")

        class _Flask:
            def __init__(self, *_args, **_kwargs):
                self.secret_key = None

            def route(self, *_args, **_kwargs):
                def _decorator(func):
                    return func

                return _decorator

            def run(self, *_args, **_kwargs):
                return None

        class _Request:
            def __init__(self):
                self.args = _ArgsDict()
                self.form = _ArgsDict()

        def _jsonify(payload):
            return payload

        def _render_template(template, **context):
            return {"template": template, "context": context}

        flask_stub.Flask = _Flask
        flask_stub.request = _Request()
        flask_stub.jsonify = _jsonify
        flask_stub.render_template = _render_template
        flask_stub.redirect = lambda path: {"redirect": path}
        flask_stub.url_for = lambda name, **_kwargs: f"/{name}"
        flask_stub.flash = lambda *_args, **_kwargs: None
        flask_stub.send_file = lambda path: {"send_file": str(path)}
        flask_stub.abort = lambda code: (_ for _ in ()).throw(RuntimeError(f"abort:{code}"))
        sys.modules["flask"] = flask_stub
        _INSERTED_STUBS.append("flask")

    if "dataset_downloader" not in sys.modules:
        downloader_stub = types.ModuleType("dataset_downloader")

        class _DroidDownloader:
            def get_status(self):
                return {"status": "completed"}

            def is_dataset_available(self):
                return True

            def start_download(self, _mode):
                return {"success": True}

        downloader_stub.DroidDownloader = _DroidDownloader
        sys.modules["dataset_downloader"] = downloader_stub
        _INSERTED_STUBS.append("dataset_downloader")

    if "metadata_indexer" not in sys.modules:
        indexer_stub = types.ModuleType("metadata_indexer")

        class _MetadataIndexer:
            metadata_cache = []

            def get_stats(self):
                return {"indexed": True, "num_episodes": 1}

            def build_index(self, force_rebuild=False):
                del force_rebuild
                return {"success": True, "num_episodes": 1}

            def load_index(self):
                return {"success": True}

        indexer_stub.MetadataIndexer = _MetadataIndexer
        sys.modules["metadata_indexer"] = indexer_stub
        _INSERTED_STUBS.append("metadata_indexer")

    if "search_engine" not in sys.modules:
        search_stub = types.ModuleType("search_engine")

        class _DroidSearchEngine:
            def __init__(self):
                self.is_ready = True

            def initialize(self):
                self.is_ready = True
                return {"success": True}

            def search(self, _query, limit=20):
                del limit
                return []

            def search_structured(self, **_kwargs):
                return []

            def get_random_episodes(self, count=10):
                del count
                return []

            def get_episode_by_id(self, _episode_id):
                return None

        search_stub.DroidSearchEngine = _DroidSearchEngine
        sys.modules["search_engine"] = search_stub
        _INSERTED_STUBS.append("search_engine")

    if "dataset_exporter" not in sys.modules:
        export_stub = types.ModuleType("dataset_exporter")

        class _DatasetExporter:
            def list_exports(self):
                return []

            def create_export(self, **_kwargs):
                return {"success": True, "export_name": "test-export"}

            def delete_export(self, _name):
                return {"success": True}

        export_stub.DatasetExporter = _DatasetExporter
        sys.modules["dataset_exporter"] = export_stub
        _INSERTED_STUBS.append("dataset_exporter")

    if "image_search_engine" not in sys.modules:
        image_stub = types.ModuleType("image_search_engine")

        class _ImageSearchEngine:
            def build_index(self, force_rebuild=False):
                del force_rebuild
                return {"success": True, "num_images": 0}

            def search_by_text(self, text_query, limit=20):
                del limit
                return [{"relative_path": "mock/image.jpg", "filename": "image.jpg", "similarity_score": 0.9}] if text_query else []

            def search_by_image(self, _image_path, limit=20):
                del limit
                return [{"relative_path": "mock/image.jpg", "filename": "image.jpg", "similarity_score": 0.88}]

        image_stub.ImageSearchEngine = _ImageSearchEngine
        sys.modules["image_search_engine"] = image_stub
        _INSERTED_STUBS.append("image_search_engine")


_install_dependency_stubs()

import api  # noqa: E402

# Avoid leaking stubbed project modules into other test modules.
for _module_name in ["search_engine", "metadata_indexer", "dataset_downloader", "dataset_exporter", "image_search_engine"]:
    if _module_name in _INSERTED_STUBS:
        sys.modules.pop(_module_name, None)


class _FakeSearchEngine:
    def __init__(self):
        self.is_ready = True
        self.calls = []

    def initialize(self):
        self.is_ready = True
        return {"success": True}

    def search(self, query, limit=20):
        self.calls.append(("search", query, limit))
        return [{"episode_id": 11, "language_instruction": query}]

    def search_structured(self, query="", action="", item="", scene="", limit=20, strict=True):
        self.calls.append(("search_structured", query, action, item, scene, limit, strict))
        return [
            {
                "episode_id": 22,
                "language_instruction": f"{action} {item} in {scene}".strip(),
                "matched_fields": ["action", "item", "scene"],
            }
        ]

    def get_random_episodes(self, count=10):
        return [{"episode_id": 99, "language_instruction": "random"}]

    def get_episode_by_id(self, episode_id):
        return {"episode_id": episode_id}


class _FakeIndexer:
    metadata_cache = []

    def get_stats(self):
        return {"indexed": True, "num_episodes": 1}

    def load_index(self):
        return {"success": True}


class _FakeDownloader:
    def get_status(self):
        return {"status": "completed"}

    def is_dataset_available(self):
        return True


class _FakeExporter:
    def list_exports(self):
        return []


class _FakeImageSearchEngine:
    def build_index(self, force_rebuild=False):
        del force_rebuild
        return {"success": True, "num_images": 3}

    def search_by_text(self, query, limit=20):
        return [{"relative_path": "mock/sample.jpg", "filename": "sample.jpg", "similarity_score": 0.87, "query": query, "limit": limit}]

    def search_by_image(self, _path, limit=20):
        return [{"relative_path": "mock/sample.jpg", "filename": "sample.jpg", "similarity_score": 0.91, "limit": limit}]


class ApiSearchRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        api.search_engine = _FakeSearchEngine()
        api.indexer = _FakeIndexer()
        api.downloader = _FakeDownloader()
        api.exporter = _FakeExporter()
        api.image_search_engine = _FakeImageSearchEngine()

    def setUp(self):
        api.request.args = _ArgsDict()
        api.request.form = _ArgsDict()

    def test_api_search_requires_at_least_one_query_field(self):
        response, status = api.api_search()
        self.assertEqual(status, 400)
        self.assertFalse(response["success"])

    def test_api_search_uses_text_search_when_only_q_is_provided(self):
        api.request.args = _ArgsDict({"q": "open drawer", "limit": "5"})
        response = api.api_search()
        self.assertTrue(response["success"])
        self.assertEqual(response["num_results"], 1)
        self.assertEqual(response["results"][0]["episode_id"], 11)
        self.assertIn(("search", "open drawer", 5), api.search_engine.calls)

    def test_api_search_uses_structured_search_when_filters_present(self):
        api.request.args = _ArgsDict(
            {
                "q": "pick",
                "action": "pick up",
                "item": "mug",
                "scene": "kitchen",
                "strict": "true",
                "limit": "7",
            }
        )
        response = api.api_search()
        self.assertTrue(response["success"])
        self.assertEqual(response["results"][0]["episode_id"], 22)
        self.assertIn(
            ("search_structured", "pick", "pick up", "mug", "kitchen", 7, True),
            api.search_engine.calls,
        )

    def test_html_search_supports_structured_only_query(self):
        api.request.args = _ArgsDict({"action": "pick up", "item": "bottle", "scene": "table", "limit": "3"})
        response = api.search()
        self.assertEqual(response["template"], "search_results.html")
        self.assertEqual(response["context"]["num_results"], 1)
        self.assertEqual(response["context"]["results"][0]["episode_id"], 22)

    def test_api_image_search_requires_query(self):
        api.request.args = _ArgsDict()
        response, status = api.api_search_images()
        self.assertEqual(status, 400)
        self.assertFalse(response["success"])

    def test_api_image_search_with_query(self):
        api.request.args = _ArgsDict({"q": "red mug", "limit": "6"})
        response = api.api_search_images()
        self.assertTrue(response["success"])
        self.assertEqual(response["num_results"], 1)
        self.assertEqual(response["results"][0]["query"], "red mug")


if __name__ == "__main__":
    unittest.main()
