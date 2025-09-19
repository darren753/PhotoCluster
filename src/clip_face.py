import torch
import open_clip
import numpy as np
from PIL import Image

class CLIPFaceEmbedder:
    def __init__(self, model_name="ViT-B-32", pretrained="laion2b_s34b_b79k"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device)
        self.model.eval()
    def embed_face(self, img: np.ndarray) -> np.ndarray:
        pil_img = Image.fromarray(img.astype(np.uint8))
        image = self.preprocess(pil_img).unsqueeze(0).to(self.device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            image_features = self.model.encode_image(image)
            image_features /= image_features.norm(dim=-1, keepdim=True)
        return image_features.cpu().numpy().astype(np.float32)[0]
