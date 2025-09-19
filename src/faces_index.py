import os
from pathlib import Path
import numpy as np
import cv2
from tqdm import tqdm
import insightface
from insightface.app import FaceAnalysis
from typing import List, Dict, Any, Optional, Tuple
import pandas as pd

from utils import (
    get_image_paths, 
    get_embedding_path, 
    save_embedding,
    create_thumbnail,
    EMBEDDINGS_DIR
)
from clip_face import CLIPFaceEmbedder

class FaceEmbeddingExtractor:
    def __init__(self, det_size=(640, 640)):
        """Initialize the face embedding extractor.
        
        Args:
            det_size: Detection size for the face detector. Larger values are more accurate but slower.
        """
        self.det_size = det_size
        self.app = FaceAnalysis(
            name='buffalo_l',
            providers=['CPUExecutionProvider'],
            allowed_modules=['detection', 'recognition']
        )
        self.app.prepare(ctx_id=0, det_size=det_size)
    
    def extract_face_embeddings(self, image_path: Path) -> List[Dict[str, Any]]:
        """Extract face embeddings from an image.
        
        Args:
            image_path: Path to the image file.
            
        Returns:
            List of dictionaries containing face information (embedding, bbox, score, etc.)
        """
        try:
            # Read image in BGR format (OpenCV default)
            img = cv2.imread(str(image_path))
            if img is None:
                print(f"Warning: Could not read image {image_path}")
                return []
                
            # Convert to RGB (InsightFace expects RGB)
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Detect faces and extract embeddings
            faces = self.app.get(img_rgb)
            
            # Convert to list of dictionaries for serialization
            result = []
            for face in faces:
                result.append({
                    'embedding': face.embedding.astype(np.float32),
                    'bbox': face.bbox.astype(np.float32).tolist(),
                    'score': float(face.det_score),
                    'landmark': face.kps.astype(np.float32).tolist() if hasattr(face, 'kps') else None,
                    'gender': int(face.gender) if hasattr(face, 'gender') else -1,
                    'age': int(face.age) if hasattr(face, 'age') else -1
                })
                
            return result
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return []

def process_images():
    """Process all images in the photos directory and save face embeddings."""
    # Create output directory
    (EMBEDDINGS_DIR / 'faces').mkdir(parents=True, exist_ok=True)
    
    # Initialize face extractor and CLIP face embedder
    extractor = FaceEmbeddingExtractor()
    clip_face_embedder = CLIPFaceEmbedder()
    
    # Get all image paths
    image_paths = get_image_paths()
    print(f"Found {len(image_paths)} images to process")
    
    # Process each image
    for img_path in tqdm(image_paths, desc="Processing images"):
        # Skip if already processed
        output_path = get_embedding_path(img_path, 'faces')
        if output_path.exists():
            continue
        # Create thumbnail first (for potential visualization)
        create_thumbnail(img_path)
        # Extract face embeddings
        faces = extractor.extract_face_embeddings(img_path)
        # Read image (RGB for CLIP)
        img = cv2.cvtColor(cv2.imread(str(img_path)), cv2.COLOR_BGR2RGB)
        # Save results
        if faces:
            for i, face in enumerate(faces):
                # Crop face region for CLIP
                x1, y1, x2, y2 = map(int, face['bbox'])
                face_crop = img[y1:y2, x1:x2]
                if face_crop.size > 0:
                    clip_emb = clip_face_embedder.embed_face(face_crop)
                else:
                    clip_emb = None
                face_save = dict(face)
                face_save['clip_embedding'] = clip_emb
                face_output_path = output_path.with_stem(f"{output_path.stem}_face_{i}")
                save_embedding(face_save, face_output_path)
        else:
            save_embedding({'faces': []}, output_path)
    print("Face embedding extraction complete!")


if __name__ == "__main__":
    process_images()
