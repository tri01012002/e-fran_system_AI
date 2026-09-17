import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm


# ============================================================
# ArcFace
# ============================================================

class ArcFaceLoss(nn.Module):
    """
    ArcFace classification head.

    Checkpoint LV-250:
        arcface.weight.shape = (249, 250)

    Therefore:
        in_features  = 250
        out_features = 249
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        s: float = 30.0,
        m: float = 0.50,
        easy_margin: bool = False,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.easy_margin = easy_margin

        self.weight = nn.Parameter(
            torch.FloatTensor(
                out_features,
                in_features,
            )
        )

        nn.init.xavier_uniform_(self.weight)

        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(
        self,
        embeddings: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:

        # Normalize embedding
        embeddings = F.normalize(
            embeddings,
            p=2,
            dim=1,
        )

        # Normalize ArcFace weights
        weight_norm = F.normalize(
            self.weight,
            p=2,
            dim=1,
        )

        # Cosine similarity
        cosine = F.linear(
            embeddings,
            weight_norm,
        )

        # Numerical stability
        cosine = cosine.clamp(
            -1.0 + 1e-7,
            1.0 - 1e-7,
        )

        sine = torch.sqrt(
            torch.clamp(
                1.0 - torch.pow(cosine, 2),
                min=1e-7,
            )
        )

        # ArcFace margin
        phi = (
            cosine * self.cos_m
            - sine * self.sin_m
        )

        if self.easy_margin:

            phi = torch.where(
                cosine > 0,
                phi,
                cosine,
            )

        else:

            phi = torch.where(
                cosine > self.th,
                phi,
                cosine - self.mm,
            )

        # One-hot labels
        one_hot = torch.zeros_like(cosine)

        one_hot.scatter_(
            1,
            labels.view(-1, 1).long(),
            1.0,
        )

        # Replace target logits with phi
        output = (
            one_hot * phi
            + (1.0 - one_hot) * cosine
        )

        # Scale logits
        output = output * self.s

        return output


# ============================================================
# DINOv3 + Embedding + BN + ArcFace
# ============================================================

class MViTArcFaceModel(nn.Module):
    """
    LV P00 v1.8 Architecture

    Expected checkpoint structure:

        embedding.weight : (250, 768)
        embedding.bias   : (250,)

        bn.weight        : (250,)
        bn.bias          : (250,)
        bn.running_mean  : (250,)
        bn.running_var   : (250,)

        arcface.weight   : (249, 250)


    Inference pipeline:

        image
          ↓
        DINOv3 Backbone
          ↓
        768-D features
          ↓
        Linear(768 -> 250)
          ↓
        BatchNorm1d(250)
          ↓
        L2 Normalize
          ↓
        250-D embedding
    """

    def __init__(
        self,
        num_classes: int,
        embedding_size: int = 250,
        pretrained: bool = True,
        model_name: str = "vit_base_patch16_dinov3.lvd1689m",
        s: float = 30.0,
        m: float = 0.50,
        img_size: int = 256,
    ):
        super().__init__()

        # ----------------------------------------------------
        # Backbone
        # ----------------------------------------------------

        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            img_size=img_size,
        )

        # ----------------------------------------------------
        # Get backbone feature dimension
        # ----------------------------------------------------

        with torch.no_grad():

            dummy_input = torch.randn(
                1,
                3,
                img_size,
                img_size,
            )

            dummy_output = self.backbone(
                dummy_input
            )

            if isinstance(
                dummy_output,
                (tuple, list),
            ):
                dummy_output = dummy_output[0]

            backbone_features = (
                dummy_output.shape[-1]
            )

        print(
            f"Backbone features: "
            f"{backbone_features}"
        )

        # ----------------------------------------------------
        # Embedding layer
        #
        # LV checkpoint:
        # embedding.weight = (250, 768)
        # ----------------------------------------------------

        self.embedding = nn.Linear(
            backbone_features,
            embedding_size,
        )

        # ----------------------------------------------------
        # BatchNorm
        #
        # MUST exist because checkpoint contains:
        #
        # bn.weight
        # bn.bias
        # bn.running_mean
        # bn.running_var
        # ----------------------------------------------------

        self.bn = nn.BatchNorm1d(
            embedding_size
        )

        # ----------------------------------------------------
        # ArcFace
        # ----------------------------------------------------

        self.arcface = ArcFaceLoss(
            in_features=embedding_size,
            out_features=num_classes,
            s=s,
            m=m,
        )

    # ========================================================
    # EXTRACT RAW EMBEDDING
    # ========================================================

    def forward_features(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract embedding before L2 normalization.

        Pipeline:

            Backbone
                ↓
            Linear
                ↓
            BatchNorm

        Output:
            [batch_size, embedding_size]
        """

        features = self.backbone(x)

        if isinstance(
            features,
            (tuple, list),
        ):
            features = features[0]

        embedding = self.embedding(
            features
        )

        embedding = self.bn(
            embedding
        )

        return embedding

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        x: torch.Tensor,
        labels=None,
    ) -> torch.Tensor:
        """
        Training:
            model(images, labels)
                -> ArcFace logits

        Inference:
            model(images)
                -> normalized 250-D embedding
        """

        embeddings = self.forward_features(x)

        # ----------------------------------------------------
        # INFERENCE
        # ----------------------------------------------------

        if labels is None:

            return F.normalize(
                embeddings,
                p=2,
                dim=1,
            )

        # ----------------------------------------------------
        # TRAINING
        # ----------------------------------------------------

        return self.arcface(
            embeddings,
            labels,
        )