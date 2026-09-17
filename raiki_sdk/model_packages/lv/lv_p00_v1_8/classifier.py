from raiki_sdk.base import ClassificatorBase, ClassificationResultProb

from .config import (
    CLASSIFY_WEIGHTS,
    NUM_CLASSES,
    CLASSIFY_MODEL_NAME,
    CLASSIFY_MODEL_VERSION,
    YOLO_MODEL_VERSION,
    EMBEDDING_SIZE,
    TARGET_SIZE,
    VECTOR_STORAGE_PKL,
)

import torch
import torch.nn.functional as F

from PIL import Image

from .preprocessor import get_transform

from .architecture import MViTArcFaceModel

from .vector_storage import VectorStorageManager

from typing import Any


class LVP00Classificator(ClassificatorBase):

    def __init__(self, device: str):

        self.device = device

        # ====================================================
        # LOAD MODEL
        # ====================================================

        self.model = self._load_model()

        # ====================================================
        # PREPROCESSOR
        # ====================================================

        self.transform = get_transform()

        # ====================================================
        # VECTOR STORAGE
        # ====================================================

        self.vector_storage_manager = VectorStorageManager(
            model=self.model,
            transform=self.transform,
            vector_db_file=VECTOR_STORAGE_PKL,
            device=device,
        )

        # ====================================================
        # METADATA
        # ====================================================

        self.metadata = {
            "auth_model_name": CLASSIFY_MODEL_NAME,
            "auth_model_version": CLASSIFY_MODEL_VERSION,
            "yolo_model_version": YOLO_MODEL_VERSION,
        }

    # ========================================================
    # LOAD MODEL
    # ========================================================

    def _load_model(self) -> MViTArcFaceModel:

        # ----------------------------------------------------
        # IMPORTANT
        #
        # Database:
        #   250 LV product classes
        #
        # Embedding:
        #   250-D
        #
        # Checkpoint ArcFace:
        #   (249, 250)
        #
        # Therefore the ArcFace head must have:
        #   num_classes = 249
        # ----------------------------------------------------

        ARC_FACE_CLASSES = 249

        model = MViTArcFaceModel(
            num_classes=ARC_FACE_CLASSES,
            embedding_size=EMBEDDING_SIZE,
            pretrained=False,
            model_name="vit_base_patch16_dinov3.lvd1689m",
            img_size=TARGET_SIZE,
        )

        # ----------------------------------------------------
        # LOAD CHECKPOINT
        # ----------------------------------------------------

        checkpoint = torch.load(
            CLASSIFY_WEIGHTS,
            map_location=self.device,
        )

        # ----------------------------------------------------
        # Support:
        #
        # 1. raw state_dict
        #
        # 2. {
        #       "state_dict": ...
        #    }
        # ----------------------------------------------------

        if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]
        else:
            state_dict = checkpoint

        # ----------------------------------------------------
        # Remove possible "module." prefix
        # from DataParallel / DistributedDataParallel
        # ----------------------------------------------------

        cleaned_state_dict = {}

        for key, value in state_dict.items():

            if key.startswith("module."):
                key = key[len("module."):]

            cleaned_state_dict[key] = value

        state_dict = cleaned_state_dict

        # ----------------------------------------------------
        # Check checkpoint shapes before loading
        # ----------------------------------------------------

        model_state = model.state_dict()

        compatible_state_dict = {}
        skipped_keys = []

        for key, value in state_dict.items():

            if key not in model_state:
                skipped_keys.append(
                    (key, "unexpected_key")
                )
                continue

            if model_state[key].shape != value.shape:
                skipped_keys.append(
                    (
                        key,
                        f"shape mismatch: "
                        f"checkpoint={tuple(value.shape)} "
                        f"model={tuple(model_state[key].shape)}",
                    )
                )
                continue

            compatible_state_dict[key] = value

        # ----------------------------------------------------
        # Load compatible weights
        # ----------------------------------------------------

        load_result = model.load_state_dict(
            compatible_state_dict,
            strict=False,
        )

        # ----------------------------------------------------
        # LOG
        # ----------------------------------------------------

        print("=" * 70)
        print("LOAD LV P00 CLASSIFICATION MODEL")
        print("=" * 70)

        print(
            f"Checkpoint keys: "
            f"{len(state_dict)}"
        )

        print(
            f"Compatible keys loaded: "
            f"{len(compatible_state_dict)}"
        )

        print(
            f"Missing keys: "
            f"{len(load_result.missing_keys)}"
        )

        print(
            f"Unexpected keys: "
            f"{len(load_result.unexpected_keys)}"
        )

        if skipped_keys:

            print("\nSkipped keys:")

            for key, reason in skipped_keys:
                print(
                    f"  {key}: {reason}"
                )

        # ----------------------------------------------------
        # MODEL DEVICE
        # ----------------------------------------------------

        model = model.to(self.device)

        # ----------------------------------------------------
        # INFERENCE MODE
        # ----------------------------------------------------

        model.eval()

        print("\n✓ Model loaded successfully")

        print(
            f"✓ Embedding size: "
            f"{EMBEDDING_SIZE}"
        )

        print(
            f"✓ ArcFace classes: "
            f"{ARC_FACE_CLASSES}"
        )

        print("=" * 70)

        return model

    # ========================================================
    # FORWARD
    # ========================================================

    def forward(
        self,
        image: Image.Image,
    ) -> torch.Tensor:

        # ----------------------------------------------------
        # Transform image
        # ----------------------------------------------------

        img_tensor = (
            self.transform(image)
            .unsqueeze(0)
            .to(self.device)
        )

        # ----------------------------------------------------
        # Extract embedding
        #
        # Architecture:
        #
        # DINOv3
        #    ↓
        # Linear 768 -> 250
        #    ↓
        # BatchNorm
        #    ↓
        # L2 Normalize
        #
        # Output:
        #    [1, 250]
        # ----------------------------------------------------

        with torch.no_grad():

            vector = self.model(
                img_tensor
            )

        # ----------------------------------------------------
        # Remove batch dimension
        #
        # [1, 250]
        #    ↓
        # [250]
        # ----------------------------------------------------

        vector = vector.squeeze(0)

        # ----------------------------------------------------
        # Final normalization
        #
        # Ensures VectorStorageManager receives
        # a unit-length vector.
        # ----------------------------------------------------

        vector = F.normalize(
            vector,
            p=2,
            dim=0,
        )

        return vector

    # ========================================================
    # LV CODE CONVERSION
    # ========================================================

    def convert_code_lv(self, code):

        convert_code_lv = {

            # REVUE_AI-394: DATA OCT

            "M59162": "M41142",
            "M92216": "M92314",

            # REVUE_AI-411: DATA NOV

            "M60008": "N60008",
            "M40932": "M40959",
            "N51182": "N51282",
            "M41138": "M41139",
            "M61857": "M60072",
            "M42244": "M42243",

            # REVUE_AI-479

            "N41534": "N40608",
            "N41531": "N41575",
        }

        if code in convert_code_lv:
            return convert_code_lv[code]

        return code

    # ========================================================
    # NORMALIZE OUTPUT
    # ========================================================

    def normalize_output(
        self,
        results: list,
        topk: int,
    ) -> ClassificationResultProb:

        topk_probs = []

        set_label = set()

        # ----------------------------------------------------
        # Hard code:
        #
        # M41418 <-> M41428
        # ----------------------------------------------------

        for name, sim in results:

            # ------------------------------------------------
            # Merge multi version
            # ------------------------------------------------

            name = (
                name
                .split("_")[0]
                .split("-")[0]
            )

            # ------------------------------------------------
            # LV code conversion
            # ------------------------------------------------

            name = self.convert_code_lv(
                name
            )

            # ------------------------------------------------
            # Add unique label
            # ------------------------------------------------

            if name not in set_label:

                topk_probs.append(
                    {
                        "name": name,
                        "prob": sim,
                    }
                )

                set_label.add(name)

            # ------------------------------------------------
            # M41418 <-> M41428
            # ------------------------------------------------

            if (
                name == "M41418"
                and "M41428" not in set_label
            ):

                topk_probs.append(
                    {
                        "name": "M41428",
                        "prob": sim,
                    }
                )

                set_label.add("M41428")

            if (
                name == "M41428"
                and "M41418" not in set_label
            ):

                topk_probs.append(
                    {
                        "name": "M41418",
                        "prob": sim,
                    }
                )

                set_label.add("M41418")

        # ----------------------------------------------------
        # Return Top-K
        # ----------------------------------------------------

        return ClassificationResultProb(
            topk_probs=topk_probs[:topk],
            metadata=self.metadata,
        )

    # ========================================================
    # GET TOP-K
    # ========================================================

    def get_topk(
        self,
        result_model: Any,
        topk: int = 3,
    ) -> ClassificationResultProb:

        results = (
            self.vector_storage_manager.search_vector(
                result_model,
                return_all_scores=True,
            )
        )

        return self.normalize_output(
            results,
            topk=topk,
        )

    # ========================================================
    # HEATMAP
    # ========================================================

    def generate_heatmap(self) -> Image.Image:
        pass