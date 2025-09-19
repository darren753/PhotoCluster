import os
from pathlib import Path
from typing import List, Dict, Any, Optional
import torch
import open_clip
from PIL import Image
from tqdm import tqdm
import numpy as np

from utils import (
    get_image_paths, 
    get_embedding_path, 
    save_embedding,
    create_thumbnail,
    EMBEDDINGS_DIR
)

class CLIPEmbeddingExtractor:
    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "laion2b_s34b_b79k"):
        """Initialize the CLIP embedding extractor.
        
        Args:
            model_name: Name of the CLIP model to use.
            pretrained: Pretrained weights to use.
        """
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Using device: {self.device}")
        
        # Load CLIP model
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, 
            pretrained=pretrained,
            device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)
    
    def extract_embedding(self, image_path: Path) -> Optional[Dict[str, Any]]:
        """Extract CLIP embedding from an image.
        
        Args:
            image_path: Path to the image file.
            
        Returns:
            Dictionary containing the CLIP embedding and metadata, or None if failed.
        """
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert("RGB")
            image = self.preprocess(image).unsqueeze(0).to(self.device)
            
            # Extract features
            with torch.no_grad(), torch.cuda.amp.autocast():
                image_features = self.model.encode_image(image)
                image_features /= image_features.norm(dim=-1, keepdim=True)
            
            # Convert to numpy array and return
            embedding = image_features.cpu().numpy().astype(np.float32)[0]
            
            return {
                'embedding': embedding,
                'model': 'CLIP',
                'model_version': 'ViT-B/32',
                'embedding_dim': len(embedding)
            }
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            return None

def process_images():
    """Process all images in the photos directory and save CLIP embeddings."""
    # Create output directory
    (EMBEDDINGS_DIR / 'clip').mkdir(parents=True, exist_ok=True)
    
    # Initialize CLIP extractor
    extractor = CLIPEmbeddingExtractor()
    
    # Get all image paths
    image_paths = get_image_paths()
    print(f"Found {len(image_paths)} images to process")
    
    # Process each image
    for img_path in tqdm(image_paths, desc="Processing images"):
        # Skip if already processed
        output_path = get_embedding_path(img_path, 'clip')
        if output_path.exists():
            continue
            
        # Create thumbnail first (for potential visualization)
        create_thumbnail(img_path)
        
        # Extract CLIP embedding
        result = extractor.extract_embedding(img_path)
        
        # Save results
        if result is not None:
            save_embedding(result, output_path)
    
    print("CLIP embedding extraction complete!")

if __name__ == "__main__":
    process_images()
