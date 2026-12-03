"""Shared zero-shot image-text model (SigLIP 2) used by every "is it X or Y?" check.

Each check (head covering, gloves, sink, bin, cutting boards) asks the same model a different
question by comparing an image crop with "good" and "bad" text prompts. The
model is loaded once and shared, so adding a check costs no extra memory.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

from cleanscan_edge.device import best_device
from cleanscan_edge.hub import from_pretrained

# Chosen with ml/eval_head_cover.py; see ml/EVAL.md for the comparison.
DEFAULT_MODEL = "google/siglip2-base-patch16-224"


class ZeroShotModel:
    def __init__(self, model_id: str = DEFAULT_MODEL, device: str | None = None) -> None:
        self.model_id = model_id
        self.device = best_device(device)
        self.processor = from_pretrained(AutoProcessor, model_id)
        self.model = from_pretrained(AutoModel, model_id).to(self.device).eval()

    @staticmethod
    def _normalise(features: torch.Tensor | object) -> torch.Tensor:
        if not isinstance(features, torch.Tensor):  # some versions return a model output object
            features = features.pooler_output
        return features / features.norm(dim=-1, keepdim=True)

    @torch.inference_mode()
    def embed_text(self, prompts: list[str]) -> torch.Tensor:
        """Embed prompts once; checks keep the result because prompts never change."""
        # SigLIP models were trained on text padded to 64 tokens.
        pad = {"padding": "max_length", "max_length": 64} if "siglip" in self.model_id else {"padding": True}
        text = self.processor(text=prompts, return_tensors="pt", **pad).to(self.device)
        return self._normalise(self.model.get_text_features(**text))

    @torch.inference_mode()
    def embed_images(self, crops: list[np.ndarray]) -> torch.Tensor:
        """Normalised image embeddings for BGR crops, on the model's device."""
        images = [Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB)) for c in crops]
        pixels = self.processor(images=images, return_tensors="pt").to(self.device)
        return self._normalise(self.model.get_image_features(**pixels))

    @torch.inference_mode()
    def probs_from_embeddings(self, image_emb: torch.Tensor, text_emb: torch.Tensor) -> torch.Tensor:
        logits = image_emb @ text_emb.T * self.model.logit_scale.exp()
        return logits.softmax(dim=-1).cpu()  # the bias term cancels out in a softmax

    def probs(self, crops: list[np.ndarray], text_emb: torch.Tensor) -> torch.Tensor:
        """Softmax over the prompts for each BGR crop: shape (crops, prompts), on the CPU."""
        return self.probs_from_embeddings(self.embed_images(crops), text_emb)

    def p_first(self, crops: list[np.ndarray], text_emb: torch.Tensor, n_first: int) -> list[float]:
        """Probability mass on the first `n_first` prompts, for each BGR crop."""
        return self.probs(crops, text_emb)[:, :n_first].sum(dim=-1).tolist()


class PromptPair:
    """A yes/no question for the zero-shot model: is the crop more like `bad` or `good`?

    Optional `unclear` prompts (e.g. "hands not visible") soak up probability
    when the crop cannot answer the question, so it is not flagged as bad.
    """

    def __init__(
        self, model: ZeroShotModel, bad: list[str], good: list[str], unclear: list[str] | None = None
    ) -> None:
        self.model = model
        self.n_bad = len(bad)
        self._text_emb = model.embed_text(bad + good + (unclear or []))

    def p_bad(self, crops: list[np.ndarray]) -> list[float]:
        return self.model.p_first(crops, self._text_emb, self.n_bad) if crops else []
