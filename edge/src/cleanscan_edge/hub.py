"""Load Hugging Face models from the local cache first, downloading only when missing.

Kitchens often have slow internet; once weights are cached the worker should
start without any network calls.
"""

from __future__ import annotations

from typing import Any


def from_pretrained(cls: Any, model_id: str, **kwargs: Any) -> Any:
    try:
        return cls.from_pretrained(model_id, local_files_only=True, **kwargs)
    except OSError:
        return cls.from_pretrained(model_id, **kwargs)
