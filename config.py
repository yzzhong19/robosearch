"""
Configuration settings for DROID Dataset Search Engine
"""
import os
from pathlib import Path

# Base directory
BASE_DIR = Path(__file__).parent.absolute()

# Data storage paths
DATA_DIR = BASE_DIR / "data"
# Read robotics dataset directly from the local `data/` folder.
# Expected examples: data/droid_100, data/droid, data/rlds
DATASET_DIR = DATA_DIR
INDEX_DIR = DATA_DIR / "index"
EXPORT_DIR = DATA_DIR / "exports"
IMAGE_UPLOAD_DIR = INDEX_DIR / "uploads"
IMAGE_FRAME_DIR = INDEX_DIR / "image_frames"

# Create directories if they don't exist
for dir_path in [DATA_DIR, DATASET_DIR, INDEX_DIR, EXPORT_DIR, IMAGE_UPLOAD_DIR, IMAGE_FRAME_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Google Cloud Storage settings
GCS_BUCKET = "gs://gresearch/robotics"
DROID_FULL_PATH = f"{GCS_BUCKET}/droid"
DROID_SAMPLE_PATH = f"{GCS_BUCKET}/droid_100"  # 100 episodes for testing

# Dataset download settings
DEFAULT_DOWNLOAD_MODE = "sample"  # 'sample' or 'full'
DOWNLOAD_TIMEOUT = 3600  # seconds
MAX_PARALLEL_DOWNLOADS = 4

# Search index settings
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # Fast and efficient sentence-transformers model
FAISS_INDEX_TYPE = "Flat"  # Can upgrade to IVFFlat for larger datasets
EMBEDDING_DIM = 384  # Dimension for all-MiniLM-L6-v2
IMAGE_EMBEDDING_MODEL = "clip-ViT-B-32"
IMAGE_SEARCH_LIMIT = 20
MAX_IMAGE_SEARCH_LIMIT = 100
MAX_IMAGE_FILES_TO_INDEX = 5000
MAX_IMAGE_EPISODES_TO_EXTRACT = 200
MAX_IMAGE_FRAMES_PER_EPISODE = 2

# Search settings
DEFAULT_SEARCH_LIMIT = 20
MAX_SEARCH_LIMIT = 100
SIMILARITY_THRESHOLD = 0.3  # Minimum similarity score for results
DEFAULT_INDEX_MAX_EPISODES = 10  # Build metadata index from first N episodes

# API settings
API_HOST = "0.0.0.0"
API_PORT = 5000
DEBUG_MODE = True
CORS_ORIGINS = "*"

# Metadata cache
METADATA_CACHE_FILE = INDEX_DIR / "metadata_cache.json"
EMBEDDINGS_FILE = INDEX_DIR / "embeddings.npy"
FAISS_INDEX_FILE = INDEX_DIR / "faiss_index.bin"
EPISODE_INDEX_FILE = INDEX_DIR / "episode_index.json"
IMAGE_METADATA_FILE = INDEX_DIR / "image_metadata.json"
IMAGE_EMBEDDINGS_FILE = INDEX_DIR / "image_embeddings.npy"
IMAGE_FAISS_INDEX_FILE = INDEX_DIR / "image_faiss_index.bin"
