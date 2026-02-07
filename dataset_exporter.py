"""
Dataset exporter for creating custom DROID subsets
"""
import json
import shutil
from pathlib import Path
from typing import List, Dict
import config


class DatasetExporter:
    """Export selected episodes to create custom training datasets"""
    
    def __init__(self):
        self.export_counter = 0
    
    def create_export(
        self,
        episode_ids: List[int],
        export_name: str = None,
        metadata_list: List[Dict] = None
    ) -> Dict:
        """
        Create a new dataset export with selected episodes
        
        Args:
            episode_ids: List of episode IDs to include
            export_name: Name for the export (auto-generated if None)
            metadata_list: Full metadata list (loaded from indexer)
        
        Returns:
            Status dict with export info
        """
        try:
            # Generate export name if not provided
            if export_name is None:
                self.export_counter += 1
                export_name = f"droid_custom_{self.export_counter}"
            
            # Create export directory
            export_dir = config.EXPORT_DIR / export_name
            export_dir.mkdir(parents=True, exist_ok=True)
            
            # Filter metadata for selected episodes
            if metadata_list is None:
                from metadata_indexer import MetadataIndexer
                indexer = MetadataIndexer()
                indexer.load_index()
                metadata_list = indexer.metadata_cache
            
            selected_metadata = [
                m for m in metadata_list
                if m['episode_id'] in episode_ids
            ]
            
            if not selected_metadata:
                return {
                    "success": False,
                    "error": "No episodes found with the given IDs"
                }
            
            # Create manifest file
            manifest = {
                "export_name": export_name,
                "num_episodes": len(selected_metadata),
                "episode_ids": episode_ids,
                "episodes": selected_metadata,
                "source_dataset": config.DATASET_DIR.name,
                "created_at": self._get_timestamp()
            }
            
            manifest_file = export_dir / "manifest.json"
            with open(manifest_file, 'w') as f:
                json.dump(manifest, f, indent=2)
            
            # Create episode list file (compatible with training scripts)
            episode_list_file = export_dir / "episode_list.txt"
            with open(episode_list_file, 'w') as f:
                for ep_id in episode_ids:
                    f.write(f"{ep_id}\n")
            
            # Create README
            readme_file = export_dir / "README.md"
            with open(readme_file, 'w') as f:
                f.write(f"# DROID Custom Dataset: {export_name}\n\n")
                f.write(f"**Created:** {manifest['created_at']}\n\n")
                f.write(f"**Number of Episodes:** {len(selected_metadata)}\n\n")
                f.write(f"**Source Dataset:** {manifest['source_dataset']}\n\n")
                f.write("## Episodes\n\n")
                
                for meta in selected_metadata[:10]:  # Show first 10
                    f.write(f"- Episode {meta['episode_id']}: {meta['language_instruction']}\n")
                
                if len(selected_metadata) > 10:
                    f.write(f"\n... and {len(selected_metadata) - 10} more episodes\n")
                
                f.write("\n## Files\n\n")
                f.write("- `manifest.json`: Complete metadata for all episodes\n")
                f.write("- `episode_list.txt`: List of episode IDs (one per line)\n")
                f.write("- `README.md`: This file\n")
            
            # Optional: Copy actual episode data (can be large)
            # For now, we just create references via manifest
            # To actually copy data, uncomment the following:
            # self._copy_episode_data(selected_metadata, export_dir)
            
            return {
                "success": True,
                "export_name": export_name,
                "export_path": str(export_dir),
                "num_episodes": len(selected_metadata),
                "manifest_file": str(manifest_file),
                "episode_list_file": str(episode_list_file)
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": f"Export failed: {str(e)}"
            }
    
    def _copy_episode_data(self, metadata_list: List[Dict], export_dir: Path):
        """
        Copy actual episode data files (optional, can be large)
        This is a placeholder - actual implementation would depend on
        RLDS directory structure
        """
        # TODO: Implement actual data copying based on RLDS structure
        # This would involve:
        # 1. Reading episode_metadata paths
        # 2. Copying relevant tfrecord files
        # 3. Maintaining RLDS directory structure
        pass
    
    def _get_timestamp(self) -> str:
        """Get current timestamp"""
        from datetime import datetime
        return datetime.now().isoformat()
    
    def list_exports(self) -> List[Dict]:
        """List all existing exports"""
        exports = []
        
        for export_dir in config.EXPORT_DIR.iterdir():
            if export_dir.is_dir():
                manifest_file = export_dir / "manifest.json"
                
                if manifest_file.exists():
                    with open(manifest_file, 'r') as f:
                        manifest = json.load(f)
                    
                    exports.append({
                        "name": export_dir.name,
                        "path": str(export_dir),
                        "num_episodes": manifest.get("num_episodes", 0),
                        "created_at": manifest.get("created_at", "unknown")
                    })
        
        return exports
    
    def delete_export(self, export_name: str) -> Dict:
        """Delete an export"""
        export_dir = config.EXPORT_DIR / export_name
        
        if not export_dir.exists():
            return {
                "success": False,
                "error": f"Export '{export_name}' not found"
            }
        
        try:
            shutil.rmtree(export_dir)
            return {
                "success": True,
                "message": f"Export '{export_name}' deleted"
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Failed to delete export: {str(e)}"
            }


def main():
    """CLI for testing exporter"""
    import sys
    
    exporter = DatasetExporter()
    
    if len(sys.argv) > 1:
        command = sys.argv[1]
        
        if command == "create":
            # Example: python dataset_exporter.py create 1,2,3,4,5 my_export
            if len(sys.argv) < 3:
                print("Usage: python dataset_exporter.py create <episode_ids> [export_name]")
                return
            
            episode_ids = [int(x.strip()) for x in sys.argv[2].split(',')]
            export_name = sys.argv[3] if len(sys.argv) > 3 else None
            
            result = exporter.create_export(episode_ids, export_name)
            print(json.dumps(result, indent=2))
        
        elif command == "list":
            exports = exporter.list_exports()
            print(json.dumps(exports, indent=2))
        
        elif command == "delete":
            if len(sys.argv) < 3:
                print("Usage: python dataset_exporter.py delete <export_name>")
                return
            
            result = exporter.delete_export(sys.argv[2])
            print(json.dumps(result, indent=2))
        
        else:
            print("Usage: python dataset_exporter.py [create|list|delete]")
    else:
        print("Usage: python dataset_exporter.py [create|list|delete]")


if __name__ == "__main__":
    main()
