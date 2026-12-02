"""
Configuration for Cartier P00 Models Version 1.4
"""
from raiki_sdk.utils import download_file_from_hf

# Model version
CLASSIFIER_MODEL_VERSION = "v1_4"
YOLO_MODEL_VERSION = "v1_1"

# Model weights paths (relative to package root or absolute)
# YOLO_WEIGHTS = download_file_from_hf(
#     repo_id="rikai-ai/brand_detector_v1.5",
#     filename="brand_detector_rolex_omg_ctr_lv_yolo26_sizeL_20260224_v1.5.pt"
# )

# CLASSIFIER_WEIGHTS = download_file_from_hf(
#     repo_id="rikai-ai/ctr_p00_classify_v1_4",
#     filename="ctr_p00_classify_v1.3_dinov3-arcface_106_classes_20261008.pth"
# )

# EMBEDDING_STORAGE_PKL = download_file_from_hf(
#     repo_id="rikai-ai/ctr_p00_classify_v1_4",
#     filename="ctr_p00_0810_vit-arcface_vector-storage.pkl"
# )


CLASSIFIER_WEIGHTS = download_file_from_hf(
    repo_id="rikai-ai/ctr_p00_classify_v1_4",
    filename="best_model_weights_only_ctr.pth"
)

EMBEDDING_STORAGE_PKL = download_file_from_hf(
    repo_id="rikai-ai/ctr_p00_classify_v1_4",
    filename="ctr_p00_2309_vit-arcface_vector-storage.pkl"
)



# Classifier model parametersctr_p00_2309_vit-arcface_vector-storage.pkl
TARGET_SIZE = 256
CLASSIFIER_MODEL_NAME = "vit_base_patch16_dinov3.lvd1689m"
CLASSIFIER_NUM_CLASSES = 106
CLASSIFIER_EMBEDDING_SIZE = 512


# Metadata
CATEGORY = "ctr"
PART = "P00"

# Package name
PACKAGE_NAME = "ctr_p00_v1_4"

# YOLO parameters
YOLO_CONF = 0.55
YOLO_IMGSZ = 640
PADD_CROP = 0.05

# Resize parameters
COLOR_PADDING = (255, 255, 255)