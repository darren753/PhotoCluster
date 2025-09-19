import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np
from tqdm import tqdm
import cv2
from PIL import Image
import shutil

# Project directories (support dynamic input/output folder)
PROJECT_ROOT = Path(__file__).parent.parent
PHOTOS_DIR = Path(os.environ.get('PHOTOCLUSTER_PHOTOS', str(PROJECT_ROOT / 'photos')))
WORKSPACE_DIR = PROJECT_ROOT / 'workspace'
EMBEDDINGS_DIR = WORKSPACE_DIR / 'embeddings'
THUMBNAILS_DIR = WORKSPACE_DIR / 'thumbs'
OUTPUT_DIR = Path(os.environ.get('PHOTOCLUSTER_OUTPUT', str(PROJECT_ROOT / 'output')))
OUTPUT_FACES_DIR = OUTPUT_DIR / 'faces'
OUTPUT_THEMES_DIR = OUTPUT_DIR / 'themes'
OUTPUT_DUPLICATES_DIR = OUTPUT_DIR / 'duplicates'

# Create necessary directories
for directory in [
    PHOTOS_DIR, 
    WORKSPACE_DIR, 
    EMBEDDINGS_DIR, 
    THUMBNAILS_DIR, 
    OUTPUT_DIR, 
    OUTPUT_FACES_DIR, 
    OUTPUT_THEMES_DIR, 
    OUTPUT_DUPLICATES_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

def get_image_paths() -> List[Path]:
    """Get all image file paths from the photos directory."""
    extensions = {'.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG'}
    return [p for p in PHOTOS_DIR.glob('*') if p.suffix in extensions]

def load_embedding(file_path: Path) -> Optional[np.ndarray]:
    """Load embeddings from a file."""
    if not file_path.exists():
        return None
    if file_path.suffix == '.npy':
        return np.load(file_path)
    elif file_path.suffix == '.parquet':
        df = pd.read_parquet(file_path)
        return df['embedding'].values[0] if not df.empty else None
    return None

def save_embedding(embedding: np.ndarray, output_path: Path):
    """Save embeddings to a file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix == '.npy':
        np.save(output_path, embedding)
    elif output_path.suffix == '.parquet':
        df = pd.DataFrame({'embedding': [embedding]})
        df.to_parquet(output_path, index=False)

def get_thumbnail_path(image_path: Path) -> Path:
    """Get the path for a thumbnail version of an image."""
    rel_path = image_path.relative_to(PHOTOS_DIR)
    thumb_path = THUMBNAILS_DIR / rel_path.with_suffix('.jpg')
    thumb_path.parent.mkdir(parents=True, exist_ok=True)
    return thumb_path

def create_thumbnail(image_path: Path, max_size: int = 256) -> Path:
    """Create a thumbnail for an image if it doesn't exist."""
    thumb_path = get_thumbnail_path(image_path)
    if thumb_path.exists():
        return thumb_path
        
    try:
        img = Image.open(image_path)
        img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
        img.convert('RGB').save(thumb_path, 'JPEG', quality=85)
    except Exception as e:
        print(f"Error creating thumbnail for {image_path}: {e}")
        return None
    return thumb_path

def copy_to_output(image_path: Path, group_name: str, output_dir: Path) -> Path:
    """Copy an image to an output directory under a group subdirectory."""
    group_dir = output_dir / group_name
    group_dir.mkdir(parents=True, exist_ok=True)
    dest_path = group_dir / image_path.name
    
    if not dest_path.exists():
        shutil.copy2(image_path, dest_path)
    return dest_path

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def get_embedding_path(image_path: Path, embedding_type: str) -> Path:
    """Get the path for an embedding file."""
    rel_path = image_path.relative_to(PHOTOS_DIR)
    return EMBEDDINGS_DIR / embedding_type / rel_path.with_suffix('.parquet')
