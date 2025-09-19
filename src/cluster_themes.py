import os
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import pandas as pd
from tqdm import tqdm
import hdbscan
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import shutil
import umap.umap_ as umap

from utils import (
    get_image_paths,
    get_embedding_path,
    load_embedding,
    copy_to_output,
    OUTPUT_THEMES_DIR,
    PHOTOS_DIR,
    EMBEDDINGS_DIR
)

def load_clip_embeddings() -> Tuple[List[Path], np.ndarray]:
    """Load all CLIP embeddings from the embeddings directory.
    
    Returns:
        Tuple of (image_paths, embeddings) where:
        - image_paths: List of Path objects to the original images
        - embeddings: 2D numpy array of shape (n_images, embedding_dim)
    """
    embedding_paths = list((EMBEDDINGS_DIR / 'clip').rglob('*.parquet'))
    
    all_embeddings = []
    all_image_paths = []
    
    for emb_path in tqdm(embedding_paths, desc="Loading CLIP embeddings"):
        # Get the original image path
        img_stem = emb_path.stem
        img_path = next(PHOTOS_DIR.rglob(f"{img_stem}.*"), None)
        if img_path is None:
            continue
            
        # Load the embedding
        clip_data = load_embedding(emb_path)
        if not clip_data or 'embedding' not in clip_data:
            continue
            
        all_embeddings.append(clip_data['embedding'])
        all_image_paths.append(img_path)
    
    if not all_embeddings:
        return [], np.array([])
        
    return all_image_paths, np.vstack(all_embeddings)

def reduce_dimensionality(embeddings: np.ndarray, n_components: int = 32) -> np.ndarray:
    """Reduce dimensionality of embeddings using UMAP.
    
    Args:
        embeddings: 2D numpy array of shape (n_samples, n_features)
        n_components: Target number of dimensions
        
    Returns:
        Reduced embeddings with shape (n_samples, n_components)
    """
    # First standardize the data
    scaler = StandardScaler()
    embeddings_scaled = scaler.fit_transform(embeddings)
    
    n_samples = embeddings_scaled.shape[0]
    n_features = embeddings_scaled.shape[1]
    safe_n_components = min(n_components, n_samples - 1, n_features - 1)
    if safe_n_components < n_components:
        print(f"[Warning] Too few images for requested n_components={n_components}. Using n_components={safe_n_components}.")
    if safe_n_components < 2:
        print("[Warning] Too few images to run UMAP. Skipping dimensionality reduction.")
        return embeddings_scaled
    
    # Reduce dimensionality with UMAP
    reducer = umap.UMAP(
        n_components=safe_n_components,
        n_neighbors=min(15, n_samples - 1),
        min_dist=0.0,
        metric='cosine',
        random_state=42
    )
    
    return reducer.fit_transform(embeddings_scaled)


def cluster_themes(embeddings: np.ndarray, min_cluster_size: int = 5, **hdbscan_kwargs) -> np.ndarray:
    """Cluster theme embeddings using HDBSCAN.
    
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

from theme_describe import ThemeDescriber
from collections import defaultdict

def get_theme_names(cluster_labels: np.ndarray, image_paths: list) -> Dict[int, str]:
    """Auto-name clusters by scene using CLIP zero-shot. Merge similar clusters."""
    describer = ThemeDescriber()
    label_to_paths = defaultdict(list)
    for img_path, label in zip(image_paths, cluster_labels):
        if label != -1:
            label_to_paths[label].append(str(img_path))
    # 產生語意名稱
    label_to_name = {}
    name_to_labels = defaultdict(list)
    for label, paths in label_to_paths.items():
        name = describer.describe(paths, topk=2)
        label_to_name[label] = name
        name_to_labels[name].append(label)
    # 合併同名主題
    merged_label_map = {}
    for name, labels in name_to_labels.items():
        for l in labels:
            merged_label_map[l] = name
    return merged_label_map


def save_clustered_themes(image_paths: List[Path], cluster_labels: np.ndarray, theme_names: Dict[int, str]):
    """Incremental: Save clustered themes, merging clusters with the same scene name, and do not delete existing folders/images."""
    OUTPUT_THEMES_DIR.mkdir(parents=True, exist_ok=True)
    # Map theme name to all images (merge clusters with same name)
    name_to_paths = defaultdict(list)
    for img_path, label in zip(image_paths, cluster_labels):
        if label == -1:
            name_to_paths["unclustered"].append(img_path)
        else:
            group_name = theme_names.get(label, f"theme_{label:03d}")
            name_to_paths[group_name].append(img_path)
    # Save clusters (only copy if not already present)
    for group_name, img_paths in name_to_paths.items():
        group_dir = OUTPUT_THEMES_DIR / group_name
        group_dir.mkdir(parents=True, exist_ok=True)
        existing = set(p.name for p in group_dir.glob("*"))
        for img_path in img_paths:
            if img_path.name not in existing:
                copy_to_output(img_path, group_name, OUTPUT_THEMES_DIR)


def main():
    """Main function to cluster themes and organize them into directories."""
    # Load embeddings
    image_paths, embeddings = load_clip_embeddings()
    if not image_paths:
        print("No CLIP embeddings found. Please run clip_index.py first.")
        return
    print(f"Reducing dimensionality of {len(embeddings)} image embeddings...")
    # Reduce dimensionality for better clustering
    reduced_embeddings = reduce_dimensionality(embeddings, n_components=32)
    print("Clustering images by theme...")
    # Cluster themes
    cluster_labels = cluster_themes(reduced_embeddings, min_cluster_size=5)
    # Auto-name clusters and merge similar
    theme_names = get_theme_names(cluster_labels, image_paths)
    # Save clusters
    save_clustered_themes(image_paths, cluster_labels, theme_names)
    # Save cluster info to CSV (merged by group name)
    cluster_info = []
    for img_path, label in zip(image_paths, cluster_labels):
        group_name = theme_names.get(label, f"theme_{label:03d}") if label != -1 else "unclustered"
        cluster_info.append({
            'image_path': str(img_path.relative_to(PHOTOS_DIR)),
            'cluster_id': label,
            'group_name': group_name
        })
    df = pd.DataFrame(cluster_info)
    df.to_csv(OUTPUT_THEMES_DIR / 'theme_clusters.csv', index=False)
    print(f"Cluster information saved to {OUTPUT_THEMES_DIR / 'theme_clusters.csv'}")


if __name__ == "__main__":
    main()
