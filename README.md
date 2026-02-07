# DROID Dataset Search Engine

A web-based search engine for the DROID (Distributed Robot Interaction Dataset) robotics dataset. Search through 76,000 robot manipulation episodes using natural language descriptions and create custom training subsets.

## Features

- **Dataset Download** - Download DROID dataset (sample or full) from Google Cloud Storage
- **Semantic Search** - Search episodes using natural language descriptions
- **Text Embedding** - Uses sentence-transformers for semantic similarity
- **Fast Search** - FAISS indexing for efficient similarity search
- **Dataset Export** - Create custom training subsets from search results
- **Web Interface** - Clean, modern web UI (no JavaScript required)

## Architecture

### Backend (Python)
- `config.py` - Configuration settings
- `dataset_downloader.py` - Download DROID from GCS
- `metadata_indexer.py` - Extract metadata and build search index
- `search_engine.py` - Semantic search with FAISS
- `dataset_exporter.py` - Export custom datasets
- `api.py` - Flask web application

### Frontend (Server-side rendered)
- `templates/` - Jinja2 templates
- `static/` - CSS styles

## Installation

### Prerequisites

1. **Python 3.8+**
2. **gsutil** (Google Cloud SDK) for downloading the dataset

Install gsutil:
```bash
# Option 1: Using pip
pip install gsutil

#Option 2: Google Cloud SDK
# Visit: https://cloud.google.com/storage/docs/gsutil_install
```

### Setup

1. **Clone or navigate to the project directory:**
```bash
cd /Users/yizhenzhong/Documents/AI/robotics_search
```

2. **Install Python dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the application:**
```bash
python api.py
```

4. **Open your browser:**
```
http://localhost:5000
```

## Usage

### 1. Download Dataset

Go to the **Download** page and choose:
- **Sample** (2GB, 100 episodes) - for testing
- **Full** (1.7TB, 76K episodes) - complete dataset

The download runs in the background. You can check status on the download page.

### 2. Build Search Index

Once the dataset is downloaded:
1. Go to the main page
2. Click "Build Index"
3. Wait for indexing to complete (this extracts language instructions and builds embeddings)

### 3. Search Episodes

Use natural language to search:
- "pick up cup"
- "open drawer"
- "move object to table"
- "grasp bottle"

Results are ranked by semantic similarity.

### 4. Export Custom Datasets

1. Search for episodes
2. Select episodes you want
3. Click "Export Selected Episodes"
4. Find your export in the **Exports** page

Each export contains:
- `manifest.json` - Complete metadata
- `episode_list.txt` - Episode IDs
- `README.md` - Description

## Project Structure

```
robotics_search/
├── api.py                    # Flask web application
├── config.py                 # Configuration
├── dataset_downloader.py     # Download manager
├── metadata_indexer.py       # Indexing system
├── search_engine.py          # Search functionality
├── dataset_exporter.py       # Export manager
├── requirements.txt          # Python dependencies
├── templates/                # Jinja2 templates
│   ├── index.html
│   ├── search_results.html
│   ├── download.html
│   └── exports.html
├── static/                   # Static files
│   └── styles.css
└── data/                     # Data directory (created automatically)
    ├── droid_dataset/        # Downloaded dataset
    ├── index/                # Search index files
    └── exports/              # Custom exports
```

## CLI Usage

You can also use the backend modules directly:

### Download Dataset
```bash
# Download sample
python dataset_downloader.py download sample

# Check status
python dataset_downloader.py status
```

### Build Index
```bash
# Build search index
python metadata_indexer.py build

# Check stats
python metadata_indexer.py stats
```

### Search
```bash
# Search from command line
python search_engine.py "pick up the cup"
```

### Export
```bash
# Create export with specific episode IDs
python dataset_exporter.py create 1,2,3,4,5 my_custom_export

# List exports
python dataset_exporter.py list
```

## Configuration

Edit `config.py` to customize:

- **Dataset paths** - Where to store data
- **Search parameters** - Embedding model, similarity threshold
- **API settings** - Host, port, debug mode

## Technology Stack

- **Flask** - Web framework
- **Jinja2** - Template engine (server-side rendering)
- **sentence-transformers** - Text embeddings
- **FAISS** - Similarity search
- **TensorFlow Datasets** - RLDS format reading
- **Google Cloud Storage** - Dataset download

## DROID Dataset

The DROID dataset contains:
- **76,000 demonstration episodes**
- **350 hours of interaction data**
- **31,308 unique task descriptions**
- **3 language annotations per episode**
- Collected across 564 scenes and 86 tasks

Learn more: https://droid-dataset.github.io/

## Troubleshooting

### gsutil not found
```bash
pip install gsutil
# or install Google Cloud SDK
```

### Index build fails
Make sure dataset is downloaded first. Check the download page for status.

### Search returns no results
- Build the index first
- Try simpler search terms
- Check that indexed episodes > 0 on main page

### Port 5000 already in use
Edit `config.py` and change `API_PORT` to a different port.

## License

This search engine tool is provided as-is. The DROID dataset has its own license - please refer to the official DROID dataset repository.

## Credits

- DROID Dataset: https://github.com/droid-dataset/droid
- Built with Flask, sentence-transformers, and FAISS
# robosearch
