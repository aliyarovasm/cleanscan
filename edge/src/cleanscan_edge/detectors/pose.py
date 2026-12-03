"""Body keypoints from ViTPose, so the privacy blur on a close-up stops at the shoulders.

A person cut off by the bottom of the picture is close to the camera, and their box
does not say where the head ends: arms stretched out to a sink make the box wide, and
a blur sized from the box then hides the hands as well. ViTPose finds the 17 COCO
keypoints in a person box; `annotate.blur_box` uses only the shoulders and the head
points.

Cropping and decoding are done here with OpenCV and NumPy, so the model needs no
other image library.
"""

from __future__ import annotations

import cv2
import numpy as np

from cleanscan_edge.hub import from_pretrained
from cleanscan_edge.types import Box

MODEL = "usyd-community/vitpose-base-simple"
WIDTH, HEIGHT = 192, 256  # model input; the heatmaps are a quarter of this
PAD = 1.25  # context around the person box, as in ViTPose training
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

# A pose is (points, scores): 17 x 2 image coordinates and 17 confidences, in COCO order
# (nose, eyes, ears, shoulders, elbows, wrists, hips, knees, ankles).
Pose = tuple[np.ndarray, np.ndarray]


def crop_person(rgb: np.ndarray, box: Box) -> tuple[np.ndarray, tuple[float, float, float]]:
    """The model's 192 x 256 input for one person, and (left, top, pixels per heatmap cell)
    to map heatmap cells back to the picture."""
    x1, y1, x2, y2 = box
    cx, cy, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
    if w * HEIGHT > h * WIDTH:
        h = w * HEIGHT / WIDTH
    else:
        w = h * WIDTH / HEIGHT
    w, h = w * PAD, h * PAD
    left, top, scale = cx - w / 2, cy - h / 2, WIDTH / w
    warp = np.array([[scale, 0, -left * scale], [0, scale, -top * scale]], np.float32)
    crop = cv2.warpAffine(rgb, warp, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR)
    return crop, (left, top, 4 / scale)


def decode(heatmaps: np.ndarray, frame: tuple[float, float, float]) -> Pose:
    """Each keypoint at its heatmap peak, in picture coordinates; the peak value is its score."""
    left, top, cell = frame
    flat = heatmaps.reshape(len(heatmaps), -1)
    rows, cols = np.unravel_index(flat.argmax(1), heatmaps.shape[1:])
    points = np.stack([left + cols * cell, top + rows * cell], axis=1).astype(np.float32)
    return points, flat.max(1).astype(np.float32)


class PoseEstimator:
    def __init__(self, model_id: str = MODEL, device: str | None = None) -> None:
        from transformers import VitPoseForPoseEstimation

        from cleanscan_edge.device import best_device

        self.device = best_device(device)
        self.model = from_pretrained(VitPoseForPoseEstimation, model_id).to(self.device).eval()

    def __call__(self, image: np.ndarray, boxes: list[Box]) -> list[Pose]:
        """Keypoints for each person box in a BGR picture."""
        if not boxes:
            return []
        import torch

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        crops, frames = zip(*(crop_person(rgb, box) for box in boxes), strict=True)
        pixels = (np.stack(crops).astype(np.float32) / 255 - MEAN) / STD
        tensor = torch.from_numpy(pixels).permute(0, 3, 1, 2).to(self.device)
        with torch.inference_mode():
            heatmaps = self.model(pixel_values=tensor).heatmaps.float().cpu().numpy()
        return [decode(maps, frame) for maps, frame in zip(heatmaps, frames, strict=True)]
