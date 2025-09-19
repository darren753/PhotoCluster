import os
from pathlib import Path
from typing import List, Dict, Any, Tuple, Set, Optional
import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2
import imagehash
from PIL import Image
import shutil
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

from utils import (
    get_image_paths,
    copy_to_output,
    OUTPUT_DUPLICATES_DIR,
    PHOTOS_DIR,
    cosine_similarity
)

@dataclass
class DuplicatePair:
    """Class to store information about duplicate image pairs."""
    image1: Path
    image2: Path
    similarity: float
    hash_distance: int
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            'image1': str(self.image1.relative_to(PHOTOS_DIR)),
            'image2': str(self.image2.relative_to(PHOTOS_DIR)),
            'similarity': self.similarity,
            'hash_distance': self.hash_distance
        }

def compute_phash(image_path: Path) -> Optional[imagehash.ImageHash]:
    """Compute perceptual hash for an image."""
    try:
        with Image.open(image_path) as img:
            return imagehash.phash(img)
    except Exception as e:
        print(f"Error computing phash for {image_path}: {e}")
        return None

def compute_phash_batch(image_paths: List[Path]) -> List[Tuple[Path, Optional[imagehash.ImageHash]]]:
    """Compute perceptual hashes for a batch of images."""
    return [(path, compute_phash(path)) for path in image_paths]

def find_duplicate_pairs(
    image_paths: List[Path],
    phashes: Dict[Path, imagehash.ImageHash],
    similarity_threshold: float = 0.9,
    max_hash_distance: int = 10
) -> List[DuplicatePair]:
    """Find potential duplicate pairs based on perceptual hashing."""
    potential_pairs = []
    n = len(image_paths)
    
    for i in tqdm(range(n), desc="Finding potential duplicates"):
        path1 = image_paths[i]
        hash1 = phashes.get(path1)
        if hash1 is None:
            continue
            
        for j in range(i + 1, n):
            path2 = image_paths[j]
            hash2 = phashes.get(path2)
            if hash2 is None:
                continue
                
            # Compare hashes
            hamming_distance = hash1 - hash2
            
            if hamming_distance <= max_hash_distance:
                # For potential duplicates, compute more accurate similarity
                similarity = 1 - (hamming_distance / 64.0)  # phash is 64 bits
                if similarity >= similarity_threshold:
                    potential_pairs.append(DuplicatePair(path1, path2, similarity, hamming_distance))
    
    return potential_pairs

def compute_histogram(image_path: Path, bins: int = 8) -> Optional[np.ndarray]:
    """Compute color histogram for an image."""
    try:
        img = cv2.imread(str(image_path))
        if img is None:
            return None
            
        # Convert to HSV color space
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        # Compute 3D histogram in the HSV color space
        hist = cv2.calcHist(
            [hsv], 
            [0, 1, 2],  # Use all channels
            None,  # No mask
            [bins] * 3,  # Bins for each channel
            [0, 180, 0, 256, 0, 256]  # Ranges for H, S, V
        )
        
        # Normalize the histogram
        hist = cv2.normalize(hist, hist).flatten()
        return hist
    except Exception as e:
        print(f"Error computing histogram for {image_path}: {e}")
        return None

def verify_duplicates(pair: DuplicatePair, similarity_threshold: float = 0.9) -> Optional[DuplicatePair]:
    """Verify if a potential duplicate pair is actually a duplicate using histogram comparison."""
    hist1 = compute_histogram(pair.image1)
    hist2 = compute_histogram(pair.image2)
    
    if hist1 is None or hist2 is None:
        return None
    
    # Compute histogram correlation
    correlation = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
    
    # Update similarity score
    if correlation >= similarity_threshold:
        pair.similarity = (pair.similarity + correlation) / 2  # Average of phash and histogram similarity
        return pair
    
    return None

def process_duplicates(duplicates: List[DuplicatePair], output_dir: Path):
    """Process and save duplicate groups."""
    # Group duplicates
    groups = []
    used = set()
    
    for pair in sorted(duplicates, key=lambda x: -x.similarity):
        if pair.image1 in used and pair.image2 in used:
            continue
            
        # Find or create a group
        group = None
        for g in groups:
            if pair.image1 in g or pair.image2 in g:
                group = g
                break
                
        if group is None:
            group = set()
            groups.append(group)
            
        group.add(pair.image1)
        group.add(pair.image2)
        used.add(pair.image1)
        used.add(pair.image2)
    
    # Save duplicate groups
    for i, group in enumerate(groups):
        group_dir = output_dir / f"group_{i:03d}"
        group_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy images to group directory
        for img_path in group:
            copy_to_output(img_path, f"group_{i:03d}", output_dir)
    
    return groups

def main():
    """Main function to detect and process duplicate images."""
    # Create output directory
    if OUTPUT_DUPLICATES_DIR.exists():
        shutil.rmtree(OUTPUT_DUPLICATES_DIR)
    OUTPUT_DUPLICATES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Get all image paths
    image_paths = get_image_paths()
    print(f"Found {len(image_paths)} images to process")
    
    # Step 1: Compute perceptual hashes for all images
    print("Computing perceptual hashes...")
    phashes = {}
    
    # Process in parallel for better performance
    batch_size = 100
    with ProcessPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
        futures = []
        
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i:i + batch_size]
            futures.append(executor.submit(compute_phash_batch, batch))
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing images"):
            batch_results = future.result()
            for path, phash_value in batch_results:
                if phash_value is not None:
                    phashes[path] = phash_value
    
    print(f"Computed hashes for {len(phashes)}/{len(image_paths)} images")
    
    # Step 2: Find potential duplicates using phash
    print("Finding potential duplicates...")
    potential_pairs = find_duplicate_pairs(
        sorted(phashes.keys()),  # Sort for consistent ordering
        phashes,
        similarity_threshold=0.9,
        max_hash_distance=10
    )
    
    print(f"Found {len(potential_pairs)} potential duplicate pairs")
    
    # Step 3: Verify duplicates using more accurate methods
    print("Verifying duplicates...")
    verified_duplicates = []
    
    with ProcessPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
        futures = [
            executor.submit(verify_duplicates, pair, 0.85)
            for pair in potential_pairs
        ]
        
        for future in tqdm(as_completed(futures), total=len(futures), desc="Verifying duplicates"):
            result = future.result()
            if result is not None:
                verified_duplicates.append(result)
    
    print(f"Found {len(verified_duplicates)} verified duplicate pairs")
    
    # Step 4: Process and save duplicate groups
    print("Processing duplicate groups...")
    duplicate_groups = process_duplicates(verified_duplicates, OUTPUT_DUPLICATES_DIR)
    
    # Save duplicate pairs to CSV
    df = pd.DataFrame([d.to_dict() for d in verified_duplicates])
    df.to_csv(OUTPUT_DUPLICATES_DIR / 'duplicates.csv', index=False)
    
    # Print summary
    print(f"\nDuplicate detection complete!")
    print(f"- Total images processed: {len(image_paths)}")
    print(f"- Images with valid hashes: {len(phashes)}")
    print(f"- Verified duplicate pairs: {len(verified_duplicates)}")
    print(f"- Duplicate groups: {len(duplicate_groups)}")
    print(f"\nResults saved to: {OUTPUT_DUPLICATES_DIR}")

if __name__ == "__main__":
    main()
