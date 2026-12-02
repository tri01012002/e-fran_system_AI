import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import math
from PIL import Image
from ._load_model import _load_database
from raiki_sdk.utils.vector_search import VectorIndex

# ==================== ArcFace Loss ====================
class ArcFaceLoss(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.50, easy_margin=False):
        super(ArcFaceLoss, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.easy_margin = easy_margin

        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, embeddings, labels):
        embeddings = F.normalize(embeddings, p=2, dim=1)
        weight_norm = F.normalize(self.weight, p=2, dim=1)

        cosine = F.linear(embeddings, weight_norm)
        sine = torch.sqrt(1.0 - torch.pow(cosine, 2))
        phi = cosine * self.cos_m - sine * self.sin_m

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros(cosine.size(), device=embeddings.device)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)

        output = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        output *= self.s

        return output


# ==================== MViT + ArcFace Model ====================
# NOTE: Kiến trúc này phải khớp CHÍNH XÁC với code training đã tạo ra
# best_model.pth (bao gồm cả best_model_weights_only.pth), nếu không
# load_state_dict() sẽ báo lỗi missing/unexpected keys.
class MViTArcFaceModel(nn.Module):
    def __init__(self, num_classes, embedding_size=512, pretrained=True,
                 model_name="vit_base_patch16_dinov3.lvd1689m",
                 s=30.0, m=0.20, img_size=256,
                 drop_path_rate=0.1, embedding_dropout=0.3):
        super(MViTArcFaceModel, self).__init__()
        self.backbone = timm.create_model(
            model_name, pretrained=pretrained, num_classes=0, img_size=img_size,
            drop_path_rate=drop_path_rate      # stochastic depth - phạt backbone
        )
        feat_dim = self.backbone.num_features
        self.bn_feat = nn.BatchNorm1d(feat_dim)
        self.drop_feat = nn.Dropout(embedding_dropout)   # dropout trước embedding
        self.embedding = nn.Linear(feat_dim, embedding_size, bias=False)
        self.bn_emb = nn.BatchNorm1d(embedding_size)
        self.arcface = ArcFaceLoss(embedding_size, num_classes, s=s, m=m)

    def set_margin(self, m: float):
        self.arcface.m = m
        self.arcface.cos_m = math.cos(m)
        self.arcface.sin_m = math.sin(m)
        self.arcface.th = math.cos(math.pi - m)
        self.arcface.mm = math.sin(math.pi - m) * m

    def forward(self, x, labels=None):
        feat = self.bn_feat(self.backbone(x))
        feat = self.drop_feat(feat)
        emb = self.bn_emb(self.embedding(feat))
        if labels is None:
            return F.normalize(emb, p=2, dim=1)
        return self.arcface(emb, labels)

    @torch.no_grad()
    def predict_logits(self, x):
        emb = self.forward(x)
        weight_norm = F.normalize(self.arcface.weight, p=2, dim=1)
        return emb @ weight_norm.t()


# ==================== Rolex P00 Classifier Model ====================
class FaceRecognizerBrand:
    """Singleton Face Recognition class with mechanism to save multiple vectors / person and Top-K Recognition"""

    _instance = None  # Keep only one instance
    _embeddings_db = None  # Cache embeddings to avoid reloading
    _vector_index = None  # Stacked DB for the similarity search

    def __new__(cls, model=None, transform=None, vector_db_file = None, device='cuda'):
        # If instance already exists, return it (skip new initialization)
        if cls._instance is not None:
            return cls._instance

        # If not, create new instance
        instance = super(FaceRecognizerBrand, cls).__new__(cls)
        cls._instance = instance  # Save singleton
        return instance

    def __init__(self, model=None, transform=None, vector_db_file=None,  device='cuda'):
        # Only init once (avoid re-init if called again)
        if hasattr(self, "_initialized") and self._initialized:
            return

        self.model = model.to(device)
        self.model.eval()
        self.transform = transform
        self.device = device

        # Load embeddings only once
        if FaceRecognizerBrand._embeddings_db is None:
            FaceRecognizerBrand._embeddings_db = _load_database(vector_db_file,device)
        self.embeddings_db = FaceRecognizerBrand._embeddings_db
        # One matmul per query instead of one .item() per stored vector (REVUE_AI-670)
        if FaceRecognizerBrand._vector_index is None:
            FaceRecognizerBrand._vector_index = VectorIndex(FaceRecognizerBrand._embeddings_db)
        self.vector_index = FaceRecognizerBrand._vector_index
        self.idx_to_class = {}

        self._initialized = True  # Mark as initialized

    # ---------------- EMBEDDING EXTRACTION ----------------
    def extract_embedding_from_pil(self, pil_image: Image.Image) -> torch.Tensor:
        """Extract embedding from PIL image"""
        img_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.model(img_tensor)
        return emb.squeeze(0)

    # ---------------- COSINE SIMILARITY ----------------
    def cosine_similarity(self, emb1: torch.Tensor, emb2: torch.Tensor) -> float:
        """Calculate cosine similarity between two vectors"""
        emb1 = F.normalize(emb1, p=2, dim=0)
        emb2 = F.normalize(emb2, p=2, dim=0)
        return torch.dot(emb1, emb2).item()

    # ---------------- RECOGNITION ----------------
    def recognize_pil(self, pil_image: Image.Image, top_k: int = 3, N_closest: int = 3, return_all_scores: bool = False):
        """Recognize face from PIL image"""
        query_embedding = self.extract_embedding_from_pil(pil_image)
        query_embedding = F.normalize(query_embedding, p=2, dim=0)

        sorted_results = self.vector_index.search(query_embedding, N_closest)
        if return_all_scores:
            return sorted_results
        return sorted_results[:top_k]


    def recognize_pil_double(
            self,
            pil_image: Image.Image,
            top_k: int = 3,
        N_closest: int = 3
        ):
        """Query original image + grayscale image but filter by key type before merge"""

        # --- 1. Embedding original image ---
        q_color = self.extract_embedding_from_pil(pil_image)
        q_color = F.normalize(q_color, p=2, dim=0)

        # --- 2. Convert to grayscale ---
        gray_image =  pil_image.convert("L").convert("RGB")

        # --- 3. Embedding grayscale image ---
        q_gray = self.extract_embedding_from_pil(gray_image)
        q_gray = F.normalize(q_gray, p=2, dim=0)

        # --- 4-6. Score color/gray queries, merge by base name, average ---
        final_results = self.vector_index.search_double(q_color, q_gray, N_closest)

        return final_results[:top_k]