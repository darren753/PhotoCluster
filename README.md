# 📸 PhotoCluster

A powerful local photo organization tool that automatically groups your photos by faces, themes, and detects duplicates using advanced computer vision and machine learning.

## ✨ Features

- **Face Clustering** - Automatically group photos by the people in them
- **Theme Detection** - Organize photos by visual themes and scenes
- **Duplicate Detection** - Find and manage duplicate or near-duplicate photos
- **Privacy-First** - All processing happens locally on your machine
- **Fast & Efficient** - Optimized for large photo libraries

## 🚀 Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/PhotoCluster.git
   cd PhotoCluster
   ```

2. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## 🖼️ Quick Start

1. **Add your photos** to the `photos/` directory
2. **Run the full pipeline**:
   ```bash
   python -m src.main all
   ```
3. **View results** in the `output/` directory:
   - `output/faces/` - Photos grouped by people
   - `output/themes/` - Photos grouped by visual themes
   - `output/duplicates/` - Groups of duplicate photos

## 🛠️ Commands

```bash
# Extract face and theme embeddings
python -m src.main extract

# Cluster photos by faces and themes
python -m src.main cluster

# Find and process duplicate photos
python -m src.main dedupe

# Run all steps (extract + cluster + dedupe)
python -m src.main all
```

## 📂 Project Structure

```
PhotoCluster/
├── photos/                # Input photos (add your photos here)
├── workspace/            
│   ├── embeddings/        # Cached face and theme embeddings
│   └── thumbs/            # Thumbnails for faster processing
├── output/               
│   ├── faces/            # Face clusters
│   ├── themes/           # Theme clusters
│   └── duplicates/       # Duplicate groups
└── src/                  # Source code
    ├── clip_index.py     # Extract CLIP embeddings
    ├── cluster_faces.py  # Cluster by faces
    ├── cluster_themes.py # Cluster by themes
    ├── detect_duplicates.py # Find duplicates
    ├── faces_index.py    # Extract face embeddings
    ├── main.py          # Main CLI interface
    └── utils.py         # Shared utilities
```

## 🛠️ Technical Details

- **Face Detection & Recognition**: Uses `insightface` for state-of-the-art face detection and feature extraction
- **Theme Analysis**: Leverages OpenAI's CLIP model for semantic understanding of image content
- **Clustering**: Utilizes HDBSCAN for density-based clustering of similar images
- **Duplicate Detection**: Combines perceptual hashing and color histogram analysis

## ⚙️ Requirements

- Python 3.8+
- 8GB+ RAM recommended for large photo collections
- NVIDIA GPU recommended for faster processing (but works on CPU too)

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [InsightFace](https://github.com/deepinsight/insightface) for face recognition
- [OpenAI CLIP](https://github.com/openai/CLIP) for image understanding
- [HDBSCAN](https://hdbscan.readthedocs.io/) for clustering
- [ImageHash](https://github.com/JohannesBuchner/imagehash) for duplicate detection
