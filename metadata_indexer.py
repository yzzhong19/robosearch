"""
Metadata indexer for DROID dataset
Extracts language instructions and builds searchable index with embeddings
"""
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional
import tensorflow_datasets as tfds
from sentence_transformers import SentenceTransformer
import faiss
from tqdm import tqdm
import config


class MetadataIndexer:
    """Extract and index DROID dataset metadata for search"""
    
    def __init__(self):
        self.metadata_cache = []
        self.embeddings = None
        self.faiss_index = None
        self.model = None
        self.last_extract_error = None
    
    def load_model(self):
        """Load sentence transformer model for embeddings"""
        if self.model is None:
            print(f"Loading embedding model: {config.EMBEDDING_MODEL}")
            self.model = SentenceTransformer(config.EMBEDDING_MODEL)
            print("Model loaded successfully")

    @staticmethod
    def _to_python_value(value):
        """Convert TF/bytes/scalar values to plain Python types."""
        if hasattr(value, "numpy"):
            value = value.numpy()
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="ignore")
        return value

    @classmethod
    def _to_text(cls, value) -> str:
        value = cls._to_python_value(value)
        if value is None:
            return ""
        return str(value)

    @staticmethod
    def _discover_dataset_dirs(dataset_path: Path) -> List[Path]:
        """Find TFDS dataset roots that contain dataset_info.json."""
        dataset_dirs = sorted({p.parent for p in dataset_path.rglob("dataset_info.json")})
        if dataset_dirs:
            return dataset_dirs

        # Fallback for older layouts
        fallback = []
        for item in dataset_path.iterdir():
            if item.is_dir() and (item.name.startswith("droid") or item.name == "rlds"):
                fallback.append(item)
        return sorted(fallback)
    
    def extract_metadata_from_rlds(
        self,
        dataset_path: Optional[Path] = None,
        max_episodes: Optional[int] = None
    ) -> List[Dict]:
        """
        Extract metadata from RLDS format dataset
        
        Returns:
            List of metadata dicts with episode info and language instructions
        """
        if dataset_path is None:
            # Try to find the dataset in the data directory
            dataset_path = config.DATASET_DIR
        
        metadata_list = []
        self.last_extract_error = None
        
        try:
            # Find RLDS dataset directories (supports nested <name>/<version>/dataset_info.json)
            dataset_dirs = self._discover_dataset_dirs(dataset_path)
            
            if not dataset_dirs:
                print(f"No RLDS dataset found in {dataset_path}")
                self.last_extract_error = f"No RLDS dataset found in {dataset_path}"
                return []
            
            print(f"Found dataset directories: {[d.name for d in dataset_dirs]}")
            
            # Process each dataset directory
            for dataset_dir in dataset_dirs:
                try:
                    # Try to load with tfds
                    ds = tfds.builder_from_directory(str(dataset_dir))
                    split_name = 'train'
                    if max_episodes is not None:
                        split_name = f'train[:{max_episodes}]'
                    split_data = ds.as_dataset(split=split_name)
                    
                    print(f"Processing dataset from {dataset_dir}")
                    
                    for idx, episode in enumerate(tqdm(split_data, desc="Extracting metadata")):
                        if max_episodes is not None and len(metadata_list) >= max_episodes:
                            break
                        try:
                            # Extract episode metadata
                            episode_metadata = episode.get('episode_metadata', {})
                            
                            # Get language instructions from first step
                            steps = episode.get('steps', [])
                            try:
                                first_step = next(iter(steps))
                            except StopIteration:
                                continue
                            
                            # Extract all language instruction variants
                            lang_inst_1 = self._to_text(first_step.get('language_instruction', '')).strip()
                            lang_inst_2 = self._to_text(first_step.get('language_instruction_2', '')).strip()
                            lang_inst_3 = self._to_text(first_step.get('language_instruction_3', '')).strip()
                            
                            # Combine all language instructions
                            all_instructions = [inst for inst in [lang_inst_1, lang_inst_2, lang_inst_3] if inst]
                            
                            if not all_instructions:
                                continue
                            
                            metadata = {
                                'episode_id': idx,
                                'language_instruction': lang_inst_1,
                                'language_instruction_2': lang_inst_2,
                                'language_instruction_3': lang_inst_3,
                                'all_instructions': all_instructions,
                                'combined_text': ' | '.join(all_instructions),  # For embedding
                                'episode_metadata': {
                                    str(k): self._to_text(v)
                                    for k, v in episode_metadata.items()
                                },
                                'num_steps': 0,
                                'dataset_source': str(dataset_dir.relative_to(dataset_path))
                            }
                            
                            metadata_list.append(metadata)
                        
                        except Exception as e:
                            print(f"Error processing episode {idx}: {e}")
                            continue
                
                except Exception as e:
                    print(f"Error loading dataset from {dataset_dir}: {e}")
                    self.last_extract_error = f"Error loading dataset from {dataset_dir}: {e}"
                    continue

                if max_episodes is not None and len(metadata_list) >= max_episodes:
                    break
        
        except Exception as e:
            print(f"Error in extract_metadata_from_rlds: {e}")
            self.last_extract_error = f"Error in extract_metadata_from_rlds: {e}"
        
        return metadata_list
    
    def build_index(self, force_rebuild: bool = False, max_episodes: Optional[int] = None) -> Dict:
        """
        Build search index with embeddings
        
        Args:
            force_rebuild: If True, rebuild even if index exists
        
        Returns:
            Status dict
        """
        # Check if index already exists
        if not force_rebuild and self._index_exists():
            print("Loading existing index...")
            return self.load_index()
        
        print("Building new index...")
        
        # Extract metadata from dataset
        print("Extracting metadata from RLDS dataset...")
        if max_episodes is None:
            max_episodes = config.DEFAULT_INDEX_MAX_EPISODES

        self.metadata_cache = self.extract_metadata_from_rlds(max_episodes=max_episodes)
        
        if not self.metadata_cache:
            detailed_error = self.last_extract_error or "No metadata extracted. Make sure dataset is downloaded."
            return {
                "success": False,
                "error": detailed_error
            }
        
        print(f"Extracted metadata for {len(self.metadata_cache)} episodes")
        
        # Load embedding model
        self.load_model()
        
        # Generate embeddings for all language instructions
        print("Generating text embeddings...")
        texts_to_embed = [meta['combined_text'] for meta in self.metadata_cache]
        self.embeddings = self.model.encode(
            texts_to_embed,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        print(f"Generated embeddings shape: {self.embeddings.shape}")
        
        # Build FAISS index
        print("Building FAISS index...")
        dimension = self.embeddings.shape[1]
        
        if config.FAISS_INDEX_TYPE == "Flat":
            self.faiss_index = faiss.IndexFlatL2(dimension)
        else:
            # For larger datasets, use IVF
            nlist = 100
            quantizer = faiss.IndexFlatL2(dimension)
            self.faiss_index = faiss.IndexIVFFlat(quantizer, dimension, nlist)
            self.faiss_index.train(self.embeddings)
        
        self.faiss_index.add(self.embeddings)
        print(f"FAISS index built with {self.faiss_index.ntotal} vectors")
        
        # Save index to disk
        self.save_index()
        
        return {
            "success": True,
            "num_episodes": len(self.metadata_cache),
            "embedding_dim": dimension,
            "index_size": self.faiss_index.ntotal
        }
    
    def _index_exists(self) -> bool:
        """Check if index files exist"""
        return (
            config.METADATA_CACHE_FILE.exists() and
            config.EMBEDDINGS_FILE.exists() and
            config.FAISS_INDEX_FILE.exists()
        )
    
    def save_index(self):
        """Save index to disk"""
        print("Saving index to disk...")
        
        # Save metadata cache
        with open(config.METADATA_CACHE_FILE, 'w') as f:
            json.dump(self.metadata_cache, f)
        
        # Save embeddings
        np.save(config.EMBEDDINGS_FILE, self.embeddings)
        
        # Save FAISS index
        faiss.write_index(self.faiss_index, str(config.FAISS_INDEX_FILE))
        
        print("Index saved successfully")
    
    def load_index(self) -> Dict:
        """Load index from disk"""
        try:
            print("Loading index from disk...")
            
            # Load metadata cache
            with open(config.METADATA_CACHE_FILE, 'r') as f:
                self.metadata_cache = json.load(f)
            
            # Load embeddings
            self.embeddings = np.load(config.EMBEDDINGS_FILE)
            
            # Load FAISS index
            self.faiss_index = faiss.read_index(str(config.FAISS_INDEX_FILE))
            
            # Load model for new queries
            self.load_model()
            
            print(f"Index loaded: {len(self.metadata_cache)} episodes")
            
            return {
                "success": True,
                "num_episodes": len(self.metadata_cache),
                "index_loaded": True
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to load index: {e}"
            }
    
    def get_stats(self) -> Dict:
        """Get index statistics"""
        if not self.metadata_cache:
            return {"indexed": False}
        
        return {
            "indexed": True,
            "num_episodes": len(self.metadata_cache),
            "num_unique_instructions": len(set(m['language_instruction'] for m in self.metadata_cache)),
            "total_embeddings": len(self.embeddings) if self.embeddings is not None else 0,
            "faiss_index_size": self.faiss_index.ntotal if self.faiss_index else 0
        }


def main():
    """CLI for testing indexer"""
    import sys
    
    indexer = MetadataIndexer()
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "build":
            max_episodes = int(sys.argv[2]) if len(sys.argv) > 2 else None
            result = indexer.build_index(force_rebuild=True, max_episodes=max_episodes)
            print(json.dumps(result, indent=2))
        elif command == "build_first":
            result = indexer.build_index(force_rebuild=True, max_episodes=1)
            print(json.dumps(result, indent=2))
        elif command == "build_10":
            result = indexer.build_index(force_rebuild=True, max_episodes=10)
            print(json.dumps(result, indent=2))
        
        elif command == "load":
            result = indexer.load_index()
            print(json.dumps(result, indent=2))
        
        elif command == "stats":
            stats = indexer.get_stats()
            print(json.dumps(stats, indent=2))
        
        else:
            print("Usage: python metadata_indexer.py [build [max_episodes]|build_first|build_10|load|stats]")
    else:
        print("Usage: python metadata_indexer.py [build [max_episodes]|build_first|build_10|load|stats]")


if __name__ == "__main__":
    main()
