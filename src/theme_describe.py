import torch
import open_clip
from PIL import Image
import numpy as np
from typing import List

# 支援的主題關鍵詞，可自行擴充
CHINESE_THEME_LABELS = [
    "泳池", "戶外", "室內", "人像", "沙灘", "山景", "夜景", "運動", "聚會", "自拍", "婚禮", "寵物", "美食", "風景", "建築", "藝術", "展覽", "表演", "活動", "親子", "合照", "旅行", "日落", "海邊", "公園", "商店", "車站"
]

class ThemeDescriber:
    def __init__(self, model_name="ViT-B-32", pretrained="laion2b_s34b_b79k"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device)
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def describe(self, image_paths: List[str], topk: int = 2) -> str:
        # 取 cluster 代表圖（最多5張平均）
        images = [Image.open(p).convert("RGB") for p in image_paths[:5]]
        images_pre = torch.cat([self.preprocess(img).unsqueeze(0) for img in images]).to(self.device)
        with torch.no_grad(), torch.cuda.amp.autocast():
            feats = self.model.encode_image(images_pre)
            feats /= feats.norm(dim=-1, keepdim=True)
            mean_feat = feats.mean(dim=0, keepdim=True)
        # Zero-shot label
        texts = [f"{label}" for label in CHINESE_THEME_LABELS]
        text_tokens = open_clip.tokenize(texts).to(self.device)
        with torch.no_grad():
            text_features = self.model.encode_text(text_tokens)
            text_features /= text_features.norm(dim=-1, keepdim=True)
        # 相似度
        sims = (mean_feat @ text_features.T).cpu().numpy().flatten()
        idxs = np.argsort(sims)[::-1][:topk]
        return "_".join([CHINESE_THEME_LABELS[i] for i in idxs])
