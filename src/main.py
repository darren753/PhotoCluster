#!/usr/bin/env python3
"""
PhotoCluster - A tool for organizing photos by faces, themes, and detecting duplicates.
"""
import argparse
import sys
from pathlib import Path
from typing import Optional, List

# Add src directory to path
sys.path.append(str(Path(__file__).parent))

# Import modules
from faces_index import process_images as extract_faces
from clip_index import process_images as extract_clip
from cluster_faces import main as cluster_faces
from cluster_themes import main as cluster_themes
from detect_duplicates import main as detect_duplicates

# Import utility functions
from utils import (
    PHOTOS_DIR,
    WORKSPACE_DIR,
    OUTPUT_DIR,
    OUTPUT_FACES_DIR,
    OUTPUT_THEMES_DIR,
    OUTPUT_DUPLICATES_DIR
)

def print_banner():
    """Print the application banner."""
    banner = """
    ╔══════════════════════════════════════════════╗
    ║           📸  PhotoCluster  📸               ║
    ║  Organize your photos by faces and themes!   ║
    ╚══════════════════════════════════════════════╝
    """
    print(banner)

def print_summary():
    """Print a summary of the project structure and usage."""
    print("\n📁 Project Structure:")
    print(f"  - Input photos:      {PHOTOS_DIR}")
    print(f"  - Workspace:         {WORKSPACE_DIR}")
    print(f"  - Output directory:  {OUTPUT_DIR}")
    print(f"    - Face clusters:   {OUTPUT_FACES_DIR}")
    print(f"    - Theme clusters:  {OUTPUT_THEMES_DIR}")
    print(f"    - Duplicates:      {OUTPUT_DUPLICATES_DIR}")
    
    print("\n🔧 Available commands:")
    print("  extract  - Extract face and theme embeddings")
    print("  cluster  - Cluster photos by faces and themes")
    print("  dedupe   - Find and process duplicate photos")
    print("  all      - Run all steps (extract + cluster + dedupe)")

def command_extract(args):
    """Handle the 'extract' command."""
    print("\n🔍 Extracting face embeddings...")
    extract_faces()
    
    print("\n🎨 Extracting theme embeddings...")
    extract_clip()

def command_cluster(args):
    """Handle the 'cluster' command."""
    print("\n👥 Clustering faces...")
    cluster_faces()
    
    print("\n🌄 Clustering themes...")
    cluster_themes()

def command_dedupe(args):
    """Handle the 'dedupe' command."""
    print("\n🔄 Finding duplicate photos...")
    detect_duplicates()

def command_all(args):
    """Handle the 'all' command."""
    command_extract(args)
    command_cluster(args)
    command_dedupe(args)

def main():
    """Main entry point for the CLI."""
    # Set up argument parser
    parser = argparse.ArgumentParser(
        description="PhotoCluster: Organize photos by faces and themes"
    )
    
    # Add subparsers for different commands
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Extract command
    extract_parser = subparsers.add_parser('extract', help='Extract face and theme embeddings')
    extract_parser.set_defaults(func=command_extract)
    
    # Cluster command
    cluster_parser = subparsers.add_parser('cluster', help='Cluster photos by faces and themes')
    cluster_parser.set_defaults(func=command_cluster)
    
    # Dedupe command
    dedupe_parser = subparsers.add_parser('dedupe', help='Find and process duplicate photos')
    dedupe_parser.set_defaults(func=command_dedupe)
    
    # All command
    all_parser = subparsers.add_parser('all', help='Run all steps (extract + cluster + dedupe)')
    all_parser.set_defaults(func=command_all)
    
    # If no arguments, show help
    if len(sys.argv) == 1:
        print_banner()
        print_summary()
        parser.print_help()
        sys.exit(1)
    
    # Parse arguments
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Execute the appropriate command
    if hasattr(args, 'func'):
        args.func(args)
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()
