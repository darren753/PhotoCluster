import os
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from tqdm import tqdm
import hdbscan
from sklearn.preprocessing import StandardScaler
import shutil

from utils import (
    get_image_paths,
    get_embedding_path,
    load_embedding,
    copy_to_output,
    OUTPUT_FACES_DIR,
    PHOTOS_DIR,
    EMBEDDINGS_DIR
)

def load_face_embeddings(alpha: float = 0.5) -> Tuple[List[Path], np.ndarray]:
    """Load all face embeddings from the embeddings directory and combine with CLIP face embeddings.
    Args:
        alpha: Weight for insightface embedding (0~1), (1-alpha) for CLIP embedding.
    Returns:
        Tuple of (image_paths, embeddings) where:
        - image_paths: List of Path objects to the original images
        - embeddings: 2D numpy array of shape (n_faces, embedding_dim)
    """
    embedding_paths = list((EMBEDDINGS_DIR / 'faces').rglob('*.parquet'))
    all_embeddings = []
    all_image_paths = []
    for emb_path in tqdm(embedding_paths, desc="Loading face embeddings"):
        if '_face_' not in emb_path.stem:
            continue
        img_stem = '_'.join(emb_path.stem.split('_face_')[:-1])
        img_path = next(PHOTOS_DIR.rglob(f"{img_stem}.*"), None)
        if img_path is None:
            continue
        face_data = load_embedding(emb_path)
        if not face_data or 'embedding' not in face_data or 'clip_embedding' not in face_data or face_data['clip_embedding'] is None:
            continue
        emb1 = np.array(face_data['embedding']).astype(np.float32)
        emb2 = np.array(face_data['clip_embedding']).astype(np.float32)
        # Normalize
        emb1 = emb1 / (np.linalg.norm(emb1) + 1e-8)
        emb2 = emb2 / (np.linalg.norm(emb2) + 1e-8)
        # Combine
        emb = alpha * emb1 + (1 - alpha) * emb2
        emb = emb / (np.linalg.norm(emb) + 1e-8)
        all_embeddings.append(emb)
        all_image_paths.append((img_path, emb_path.stem))
    if not all_embeddings:
        return [], np.array([])
    return all_image_paths, np.vstack(all_embeddings)


def cluster_faces(embeddings: np.ndarray, min_cluster_size: int = 3, **hdbscan_kwargs) -> np.ndarray:
    """Cluster face embeddings using HDBSCAN.
    
    Args:
        embeddings: 2D numpy array of shape (n_samples, n_features)
        min_cluster_size: Minimum size of clusters
        **hdbscan_kwargs: Additional arguments to pass to HDBSCAN
        
    Returns:
        Array of cluster labels, where -1 indicates noise/outliers
    """
    # Standardize features
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)
    
    # Default HDBSCAN parameters
    default_params = {
        'min_cluster_size': min_cluster_size,
        'min_samples': 1,
        'metric': 'euclidean',
        'cluster_selection_method': 'eom',
        'prediction_data': True
    }
    
    # Update with any user-provided parameters
    params = {**default_params, **hdbscan_kwargs}
    
    # Cluster
    clusterer = hdbscan.HDBSCAN(**params)
    cluster_labels = clusterer.fit_predict(embeddings_scaled)
    
    return cluster_labels

def organize_faces_by_cluster(image_paths: List[Tuple[Path, str]], 
                            cluster_labels: np.ndarray) -> Dict[int, List[Tuple[Path, str]]]:
    """Organize image paths by their cluster labels.
    
    Args:
        image_paths: List of (image_path, face_id) tuples
        cluster_labels: Array of cluster labels from clustering
        
    Returns:
        Dictionary mapping cluster IDs to lists of (image_path, face_id) tuples
    """
    clusters = {}
    
    for (img_path, face_id), label in zip(image_paths, cluster_labels):
        if label not in clusters:
            clusters[label] = []
        clusters[label].append((img_path, face_id))
    
    return clusters

def save_clustered_faces(clusters: Dict[int, List[Tuple[Path, str]]]):
    """Save clustered faces to output directories."""
    # Clear existing output
    if OUTPUT_FACES_DIR.exists():
        shutil.rmtree(OUTPUT_FACES_DIR)
    OUTPUT_FACES_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save clusters
    for label, faces in clusters.items():
        if label == -1:  # Noise/outliers
            group_name = "unclustered"
        else:
            group_name = f"person_{label:03d}"
        
        for img_path, face_id in faces:
            # Copy original image to cluster directory
            copy_to_output(img_path, group_name, OUTPUT_FACES_DIR)

def main():
    """Main function to cluster faces and organize them into directories."""
    # Allow user to set alpha via environment variable (default 0.5)
    try:
        alpha = float(os.environ.get("FACE_CLUSTER_ALPHA", "0.5"))
    except Exception:
        alpha = 0.5
    print(f"Using alpha={alpha} for face/clip embedding fusion")
    # Load embeddings
    image_paths, embeddings = load_face_embeddings(alpha=alpha)
    if not image_paths:
        print("No face embeddings found. Please run faces_index.py first.")
        return
    print(f"Clustering {len(embeddings)} faces...")
    # Cluster faces
    cluster_labels = cluster_faces(embeddings, min_cluster_size=3)
    # Organize by cluster
    clusters = organize_faces_by_cluster(image_paths, cluster_labels)
    # Save results
    save_clustered_faces(clusters)
    # Print summary
    n_clusters = len([k for k in clusters.keys() if k != -1])
    n_noise = len(clusters.get(-1, []))
    print(f"Found {n_clusters} distinct people")
    print(f"{n_noise} faces could not be clustered")
    # Save cluster info to CSV
    cluster_info = []
    for label, faces in clusters.items():
        group_name = f"person_{label:03d}" if label != -1 else "unclustered"
        for img_path, face_id in faces:
            cluster_info.append({
                'image_path': str(img_path.relative_to(PHOTOS_DIR)),
                'face_id': face_id,
                'cluster_id': label,
                'group_name': group_name
            })
    df = pd.DataFrame(cluster_info)
    df.to_csv(OUTPUT_FACES_DIR / 'face_clusters.csv', index=False)
    print(f"Cluster information saved to {OUTPUT_FACES_DIR / 'face_clusters.csv'}")


if __name__ == "__main__":
    main()
