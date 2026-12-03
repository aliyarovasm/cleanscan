from pathlib import Path

import cv2
import numpy as np
import pytest


@pytest.fixture
def synthetic_video(tmp_path: Path) -> Path:
    """A 2-second, 10 fps video of a white square moving across a grey background."""
    path = tmp_path / "synthetic.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120))
    for i in range(20):
        image = np.full((120, 160, 3), 80, dtype=np.uint8)
        x = 10 + i * 5
        image[40:80, x : x + 30] = 255
        writer.write(image)
    writer.release()
    return path
