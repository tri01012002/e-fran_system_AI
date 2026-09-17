from raiki_sdk import DetectorBase, YoloResult, YoloValidation
from raiki_sdk import padding_crop_yolo

from .config import (
    YOLO_CONF,
    YOLO_IMGSZ,
    PADD_CROP,
    COLOR_PADDING,
    TARGET_SIZE,
)

from PIL import Image
import cv2

from raiki_sdk.services import get_brand_detection_service

class LVP00Detector(DetectorBase):
    """
    LVP00Detector
    ---------------
    YOLO-based detector for Louis Vuitton P00 bags.

    Pipeline:
        detect()
            ↓
        validate()
            ↓
        crop() [optional]
            ↓
        YoloValidation
    """

    def __init__(self, device: str):
        """
        Initialize detector.

        Args:
            device: Device to run detection on ('cpu' or 'cuda').
        """

        self.model = get_brand_detection_service(device=device)

        # YOLO configuration
        self.yolo_conf = YOLO_CONF
        self.yolo_imgsz = YOLO_IMGSZ
        self.padd_crop = PADD_CROP

        # Image processing configuration
        self.color_padding = COLOR_PADDING
        self.output_size = TARGET_SIZE

        # Runtime states
        self.image_detect = None
        self.iqa_image = None

    # ============================================================
    # DETECT
    # ============================================================

    def detect(self, image) -> YoloResult:
        """
        Perform object detection.

        Args:
            image: Input image.

        Returns:
            YoloResult
        """

        return self.model.detect(image=image)

    # ============================================================
    # VALIDATE
    # ============================================================

    def validate(self, results) -> YoloValidation:
        """
        Validate YOLO detection result.

        Only accepts category == 'bag-lv'.
        """

        # No detection
        if results is None:
            return YoloValidation(
                is_valid=False,
                position=None,
                class_id=None,
            )

        # Get category safely
        category = getattr(results, "category", None)

        # Wrong category
        if category != "bag-lv":
            return YoloValidation(
                is_valid=False,
                position=None,
                class_id=None,
            )

        # Valid detection
        return YoloValidation(
            is_valid=True,
            position=getattr(results, "bbox", None),
            class_id=None,
            image_crop=getattr(results, "cropped_image", None),
        )

    # ============================================================
    # CROP
    # ============================================================

    def crop(self, image, position) -> Image.Image:
        """
        Crop detected object with padding.

        Args:
            image:
                OpenCV BGR image.

            position:
                [x_min, y_min, x_max, y_max]

        Returns:
            PIL.Image in RGB format.
        """

        cropped_image = padding_crop_yolo(
            image,
            position,
            p=self.padd_crop,
        )

        self.image_detect = cropped_image

        return Image.fromarray(
            cv2.cvtColor(
                self.image_detect,
                cv2.COLOR_BGR2RGB,
            )
        )

    # ============================================================
    # FULL PIPELINE
    # ============================================================

    def run_pipeline(
        self,
        image: any,
        is_crop: bool = True,
    ) -> YoloValidation:
        """
        Execute:

            detect → validate → optional crop

        Args:
            image:
                Input image.

            is_crop:
                Whether to crop detected region.

        Returns:
            YoloValidation
        """

        # --------------------------------------------------------
        # 1. DETECT
        # --------------------------------------------------------

        results = self.detect(image)

        # --------------------------------------------------------
        # 2. VALIDATE
        # --------------------------------------------------------

        validation = self.validate(results)

        if not validation.is_valid:
            return validation

        # --------------------------------------------------------
        # 3. OPTIONAL CROP
        # --------------------------------------------------------

        if is_crop:
            position = validation.position

            if position is not None:
                try:
                    validation.image_crop = self.crop(
                        image,
                        position,
                    )
                except Exception as e:
                    print(
                        f"⚠️ Crop failed: {e}"
                    )

                    return YoloValidation(
                        is_valid=False,
                        position=position,
                        class_id=None,
                        image_crop=None,
                    )

        return validation