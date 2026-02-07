"""
Search engine for DROID dataset using semantic similarity
"""
import numpy as np
from typing import List, Dict, Optional
from metadata_indexer import MetadataIndexer
import config


class DroidSearchEngine:
    """Semantic search over DROID dataset episodes"""
    
    def __init__(self):
        self.indexer = MetadataIndexer()
        self.is_ready = False
    
    def initialize(self) -> Dict:
        """Initialize search engine by loading index"""
        result = self.indexer.load_index()
        
        if result.get("success"):
            self.is_ready = True
            return {"success": True, "message": "Search engine ready"}
        else:
            # Try to build index if loading failed
            print("Index not found, attempting to build...")
            result = self.indexer.build_index()
            
            if result.get("success"):
                self.is_ready = True
                return {"success": True, "message": "Index built and search engine ready"}
            else:
                return {"success": False, "error": "Failed to initialize search engine"}
    
    def search(
        self,
        query: str,
        limit: int = None,
        threshold: float = None
    ) -> List[Dict]:
        """
        Search for episodes matching the query
        
        Args:
            query: Search query text
            limit: Maximum number of results (default from config)
            threshold: Minimum similarity threshold (default from config)
        
        Returns:
            List of matching episodes with similarity scores
        """
        if not self.is_ready:
            init_result = self.initialize()
            if not init_result.get("success"):
                return []
        
        if limit is None:
            limit = config.DEFAULT_SEARCH_LIMIT
        limit = min(limit, config.MAX_SEARCH_LIMIT)
        
        if threshold is None:
            threshold = config.SIMILARITY_THRESHOLD
        
        try:
            # Generate embedding for query
            query_embedding = self.indexer.model.encode([query], convert_to_numpy=True)
            
            # Search FAISS index
            # Note: FAISS returns L2 distances, we need to convert to similarity
            k = min(limit * 2, self.indexer.faiss_index.ntotal)  # Get more than needed for filtering
            distances, indices = self.indexer.faiss_index.search(query_embedding, k)
            
            # Convert L2 distances to cosine similarity
            # For normalized vectors: similarity = 1 - (L2_distance^2 / 2)
            # Simpler approach: use negative distance as score (lower distance = higher score)
            similarities = -distances[0]  # Negate so higher is better
            
            # Normalize to 0-1 range (rough approximation)
            if len(similarities) > 0:
                max_sim = similarities.max()
                min_sim = similarities.min()
                if max_sim > min_sim:
                    similarities = (similarities - min_sim) / (max_sim - min_sim)
            
            # Filter and format results
            results = []
            for idx, sim_score in zip(indices[0], similarities):
                # Apply threshold
                if sim_score < threshold:
                    continue
                
                metadata = self.indexer.metadata_cache[idx].copy()
                metadata['similarity_score'] = float(sim_score)
                metadata['rank'] = len(results) + 1
                results.append(metadata)
                
                if len(results) >= limit:
                    break
            
            return results
        
        except Exception as e:
            print(f"Search error: {e}")
            return []

    @staticmethod
    def _safe_text(value) -> str:
        """Convert unknown metadata value to a normalized searchable string."""
        if value is None:
            return ""

        if isinstance(value, dict):
            return " ".join(f"{k} {v}" for k, v in value.items())

        if isinstance(value, (list, tuple, set)):
            return " ".join(str(v) for v in value)

        return str(value)

    def _build_searchable_text(self, metadata: Dict) -> str:
        """Compose searchable text from instructions and structured metadata."""
        parts = [
            metadata.get("combined_text", ""),
            metadata.get("language_instruction", ""),
            metadata.get("language_instruction_2", ""),
            metadata.get("language_instruction_3", ""),
            self._safe_text(metadata.get("episode_metadata", {})),
        ]
        return " ".join(p for p in parts if p).lower()

    def search_structured(
        self,
        query: str = "",
        action: str = "",
        item: str = "",
        scene: str = "",
        limit: int = None,
        threshold: float = None,
        strict: bool = True
    ) -> List[Dict]:
        """
        Structured search with dedicated action/item/scene fields.
        """
        if not self.is_ready:
            init_result = self.initialize()
            if not init_result.get("success"):
                return []

        if limit is None:
            limit = config.DEFAULT_SEARCH_LIMIT
        limit = min(limit, config.MAX_SEARCH_LIMIT)

        action = action.strip()
        item = item.strip()
        scene = scene.strip()
        query = query.strip()

        structured_terms = {
            "action": action.lower(),
            "item": item.lower(),
            "scene": scene.lower(),
        }
        active_structured_terms = {k: v for k, v in structured_terms.items() if v}

        if not query and not active_structured_terms:
            return []

        semantic_query_parts = [query, action, item, scene]
        semantic_query = " ".join(part for part in semantic_query_parts if part).strip()

        semantic_results = self.search(
            semantic_query,
            limit=min(limit * 5, config.MAX_SEARCH_LIMIT),
            threshold=0.0 if threshold is None else threshold,
        )

        filtered_results = []
        for result in semantic_results:
            searchable_text = self._build_searchable_text(result)
            matched_fields = [
                field_name
                for field_name, term in active_structured_terms.items()
                if term in searchable_text
            ]

            if active_structured_terms:
                if strict and len(matched_fields) != len(active_structured_terms):
                    continue
                if not strict and not matched_fields:
                    continue

            result_copy = result.copy()
            result_copy["matched_fields"] = matched_fields
            filtered_results.append(result_copy)

            if len(filtered_results) >= limit:
                break

        if filtered_results:
            return filtered_results

        # Fallback when semantic filtering returns no hits.
        keyword_terms = [query, action, item, scene]
        keywords = [term for term in keyword_terms if term]
        fallback_results = self.search_by_keywords(keywords, limit=limit * 3)
        if not fallback_results:
            return []

        final_results = []
        for result in fallback_results:
            searchable_text = self._build_searchable_text(result)
            matched_fields = [
                field_name
                for field_name, term in active_structured_terms.items()
                if term in searchable_text
            ]

            if active_structured_terms:
                if strict and len(matched_fields) != len(active_structured_terms):
                    continue
                if not strict and not matched_fields:
                    continue

            result_copy = result.copy()
            result_copy["matched_fields"] = matched_fields
            final_results.append(result_copy)

            if len(final_results) >= limit:
                break

        return final_results
    
    def search_by_keywords(self, keywords: List[str], limit: int = None) -> List[Dict]:
        """
        Simple keyword-based search fallback
        
        Args:
            keywords: List of keywords to match
            limit: Maximum results
        
        Returns:
            Matching episodes
        """
        if not self.is_ready:
            self.initialize()
        
        if limit is None:
            limit = config.DEFAULT_SEARCH_LIMIT
        
        results = []
        keywords_lower = [k.lower() for k in keywords]
        
        for metadata in self.indexer.metadata_cache:
            combined_text = metadata['combined_text'].lower()
            
            # Count keyword matches
            matches = sum(1 for kw in keywords_lower if kw in combined_text)
            
            if matches > 0:
                metadata_copy = metadata.copy()
                metadata_copy['keyword_matches'] = matches
                metadata_copy['match_score'] = matches / len(keywords_lower)
                results.append(metadata_copy)
        
        # Sort by match score
        results.sort(key=lambda x: x['match_score'], reverse=True)
        
        return results[:limit]
    
    def get_episode_by_id(self, episode_id: int) -> Optional[Dict]:
        """Get specific episode by ID"""
        if not self.is_ready:
            self.initialize()
        
        for metadata in self.indexer.metadata_cache:
            if metadata['episode_id'] == episode_id:
                return metadata
        
        return None
    
    def get_random_episodes(self, count: int = 10) -> List[Dict]:
        """Get random episodes for browsing"""
        if not self.is_ready:
            self.initialize()
        
        if not self.indexer.metadata_cache:
            return []
        
        indices = np.random.choice(
            len(self.indexer.metadata_cache),
            size=min(count, len(self.indexer.metadata_cache)),
            replace=False
        )
        
        return [self.indexer.metadata_cache[i] for i in indices]


def main():
    """CLI for testing search engine"""
    import sys
    import json
    
    engine = DroidSearchEngine()
    
    print("Initializing search engine...")
    result = engine.initialize()
    print(json.dumps(result, indent=2))
    
    if not result.get("success"):
        print("Failed to initialize")
        return
    
    if len(sys.argv) > 1:
        query = ' '.join(sys.argv[1:])
        print(f"\nSearching for: '{query}'")
        
        results = engine.search(query, limit=5)
        
        print(f"\nFound {len(results)} results:\n")
        for r in results:
            print(f"Rank {r['rank']}: (Score: {r['similarity_score']:.3f})")
            print(f"  Instruction: {r['language_instruction']}")
            print(f"  Episode ID: {r['episode_id']}")
            print(f"  Steps: {r['num_steps']}")
            print()
    else:
        print("\nUsage: python search_engine.py <search query>")
        print("\nExample: python search_engine.py pick up the cup")


if __name__ == "__main__":
    main()
