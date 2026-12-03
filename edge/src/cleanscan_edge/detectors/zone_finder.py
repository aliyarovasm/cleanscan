"""Find sinks and bins in a camera picture, so setup can propose zones instead of asking for them.

An open-vocabulary detector takes text queries ("a kitchen sink", "a trash can")
and returns boxes. It runs once per camera during setup, not on every frame, so
speed does not matter much. Setup shows the boxes numbered, and the owner says
which sink is for hand-washing and which bins to watch: a detector cannot tell
a hand-wash sink from a dish sink, and a wrong zone would make every alert wrong.

Measured in ml/eval_zone_finder.py (see ml/EVAL.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from cleanscan_edge.hub import from_pretrained

OWLV2 = "google/owlv2-base-patch16-ensemble"
GROUNDING_DINO = "IDEA-Research/grounding-dino-tiny"
DEFAULT_MODEL = OWLV2

QUERIES = {
    "sink": ["a sink", "a kitchen sink", "a hand washing sink"],
    "bin": ["a trash can", "a waste bin", "a garbage bin"],
}
# OWLv2: the highest threshold that still finds the sink in 95% of the Commons sink photos (42/44),
# chosen on those photos, not on the kitchen scenes. Grounding DINO: its usual default.
THRESHOLDS = {OWLV2: 0.2, GROUNDING_DINO: 0.35}
MAX_PER_KIND = 4
# When the owner taps a sink or bin the finder missed, weaker boxes count too: the tap has
# already said where the object is, the box only has to say how big it is.
TAP_THRESHOLD = 0.05
# With no box under the tap, the zone is a square this fraction of the picture's shorter side.
TAP_SQUARE = 0.2


@dataclass(frozen=True, slots=True)
class FoundZone:
    kind: str
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 as fractions of the picture
    score: float


def _overlap(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    """Intersection over the smaller box: 1.0 when one box lies inside the other."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy / smaller if smaller > 0 else 0.0


def merge(found: list[FoundZone], overlap: float = 0.5, per_kind: int = MAX_PER_KIND) -> list[FoundZone]:
    """Keep the best box where several queries, or the basin and its tap, found the same object;
    at most `per_kind` of each kind."""
    kept: list[FoundZone] = []
    for z in sorted(found, key=lambda z: z.score, reverse=True):
        same_kind = [k for k in kept if k.kind == z.kind]
        if len(same_kind) < per_kind and all(_overlap(z.box, k.box) < overlap for k in same_kind):
            kept.append(z)
    return kept


def zone_at(
    x: float, y: float, kind: str, candidates: list[FoundZone], aspect: float
) -> tuple[float, float, float, float]:
    """The zone for a tap at (x, y), in fractions of a picture `aspect` times wider than tall:
    the best-scoring box of that kind under the tap, else a square centred on it. Boxes over
    half the picture are skipped, so a weak box around a whole counter cannot win."""
    under = [
        z
        for z in candidates
        if z.kind == kind
        and z.box[0] <= x <= z.box[2]
        and z.box[1] <= y <= z.box[3]
        and (z.box[2] - z.box[0]) * (z.box[3] - z.box[1]) <= 0.5
    ]
    if under:
        return max(under, key=lambda z: z.score).box
    w, h = (TAP_SQUARE / aspect, TAP_SQUARE) if aspect >= 1 else (TAP_SQUARE, TAP_SQUARE * aspect)
    x1 = min(max(0.0, x - w / 2), 1.0 - w)
    y1 = min(max(0.0, y - h / 2), 1.0 - h)
    return (round(x1, 3), round(y1, 3), round(x1 + w, 3), round(y1 + h, 3))


class ZoneFinder:
    def __init__(
        self, model_id: str = DEFAULT_MODEL, device: str | None = None, threshold: float | None = None
    ) -> None:
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        from cleanscan_edge.device import best_device

        self.model_id = model_id
        self.threshold = threshold if threshold is not None else THRESHOLDS.get(model_id, 0.2)
        self.device = best_device(device)
        self.processor = from_pretrained(AutoProcessor, model_id)
        self.model = from_pretrained(AutoModelForZeroShotObjectDetection, model_id).to(self.device).eval()
        self.is_owl = "owl" in model_id.lower()
        self.labels = [(kind, q) for kind, queries in QUERIES.items() for q in queries]

    def find(self, image: np.ndarray) -> list[FoundZone]:
        """Sinks and bins in a BGR picture, best first, overlapping duplicates removed."""
        return merge(self.boxes(image))

    def boxes(self, image: np.ndarray, threshold: float | None = None) -> list[FoundZone]:
        """Every box above the threshold (the finder's own by default), duplicates kept."""
        import torch

        with torch.inference_mode():
            return self._boxes(image, self.threshold if threshold is None else threshold)

    def _boxes(self, image: np.ndarray, threshold: float) -> list[FoundZone]:
        height, width = image.shape[:2]
        pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if self.is_owl:
            texts = [[q for _, q in self.labels]]
            inputs = self.processor(text=texts, images=pil, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            # OWLv2 pads the picture to a square, so its boxes are relative to that square.
            side = max(height, width)
            result = self.processor.post_process_grounded_object_detection(
                outputs, threshold=threshold, target_sizes=[(side, side)]
            )[0]
            kinds = [self.labels[i][0] for i in result["labels"].tolist()]
        else:
            text = ". ".join(q for _, q in self.labels) + "."
            inputs = self.processor(images=pil, text=text, return_tensors="pt").to(self.device)
            outputs = self.model(**inputs)
            result = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs["input_ids"],
                threshold=threshold,
                text_threshold=0.25,
                target_sizes=[(height, width)],
            )[0]
            # With no boxes, some versions still return one empty label.
            kinds = [self._kind_of(label) for label in result["text_labels"][: len(result["scores"])]]
        found = []
        for kind, score, box in zip(kinds, result["scores"].tolist(), result["boxes"].tolist(), strict=True):
            if kind is None:
                continue
            x1, y1, x2, y2 = box
            norm = (
                min(1.0, max(0.0, x1 / width)),
                min(1.0, max(0.0, y1 / height)),
                min(1.0, max(0.0, x2 / width)),
                min(1.0, max(0.0, y2 / height)),
            )
            if norm[2] - norm[0] > 0.01 and norm[3] - norm[1] > 0.01:
                found.append(FoundZone(kind, norm, round(score, 3)))
        return found

    @staticmethod
    def _kind_of(label: str) -> str | None:
        """Grounding DINO returns the matched words, e.g. "kitchen sink" or "trash can"."""
        words = label.lower()
        if "sink" in words or "basin" in words:
            return "sink"
        if any(w in words for w in ("trash", "bin", "garbage", "waste", "can")):
            return "bin"
        return None
