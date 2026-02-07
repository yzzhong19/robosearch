#!/usr/bin/env python3
"""
Quick verification script to check if the application can start
"""
import sys
import os

def check_imports():
    """Check if all required modules can be imported"""
    print("Checking imports...")
    
    modules = [
        ('flask', 'Flask'),
        ('config', 'Configuration'),
        ('dataset_downloader', 'Dataset Downloader'),
        ('metadata_indexer', 'Metadata Indexer'),
        ('search_engine', 'Search Engine'),
        ('dataset_exporter', 'Dataset Exporter'),
    ]
    
    errors = []
    for module, name in modules:
        try:
            __import__(module)
            print(f"  ✓ {name}")
        except Exception as e:
            print(f"  ✗ {name}: {e}")
            errors.append((name, e))
    
    return len(errors) == 0, errors

def check_directories():
    """Check if required directories exist"""
    print("\nChecking directories...")
    
    dirs = ['templates', 'static', 'data']
    all_exist = True
    
    for d in dirs:
        if os.path.exists(d):
            print(f"  ✓ {d}/")
        else:
            print(f"  ✗ {d}/ (will be created automatically)")
            all_exist = False
    
    return all_exist

def main():
    print("=" * 50)
    print("DROID Search Engine - Verification")
    print("=" * 50)
    
    imports_ok, errors = check_imports()
    dirs_ok = check_directories()
    
    print("\n" + "=" * 50)
    if imports_ok:
        print("✓ All modules loaded successfully!")
        print("\nYou can now run the application:")
        print("  python api.py")
        print("\nThen open: http://localhost:5000")
        return 0
    else:
        print("✗ Some modules failed to load:")
        for name, error in errors:
            print(f"  - {name}: {error}")
        print("\nPlease install dependencies:")
        print("  pip3 install -r requirements.txt")
        return 1

if __name__ == "__main__":
    sys.exit(main())
