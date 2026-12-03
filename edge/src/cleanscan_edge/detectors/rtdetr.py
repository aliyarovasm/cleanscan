"""RT-DETRv2 detector via Hugging Face transformers (Apache-2.0 code and weights)."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForObjectDetection

from cleanscan_edge.device import best_device
from cleanscan_edge.hub import from_pretrained
from cleanscan_edge.types import Detection

DEFAULT_MODEL = "PekingU/rtdetr_v2_r18vd"


class RTDetrDetector:
    """General-purpose COCO detector. `classes` limits output, e.g. {"person"}."""

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        threshold: float = 0.5,
        classes: set[str] | None = None,
        device: str | None = None,
    ) -> None:
        self.threshold = threshold
        self.classes = classes
        self.device = best_device(device)
        self.processor = from_pretrained(AutoImageProcessor, model_id)
        self.model = from_pretrained(AutoModelForObjectDetection, model_id).to(self.device).eval()
        self.id2label: dict[int, str] = self.model.config.id2label

    @torch.inference_mode()
    def predict(self, image: np.ndarray) -> list[Detection]:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        height, width = image.shape[:2]
        result = self.processor.post_process_object_detection(
            outputs, target_sizes=[(height, width)], threshold=self.threshold
        )[0]

        detections = []
        for score, label_id, box in zip(
            result["scores"].tolist(), result["labels"].tolist(), result["boxes"].tolist(), strict=True
        ):
            label = self.id2label[label_id]
            if self.classes is None or label in self.classes:
                detections.append(Detection(label=label, confidence=score, box=tuple(box)))
        return detections
