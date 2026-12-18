"""Frame size lookup (aspect ratio x resolution) and nearest-aspect selection."""

import math
from typing import Literal, get_args

AspectRatio = Literal["16:9", "1:1", "9:16"]
Resolution = Literal["512p", "768p", "1080p"]

FRAME_SIZES: dict[tuple[AspectRatio, Resolution], tuple[int, int]] = {
    ("16:9", "512p"): (896, 512),
    ("16:9", "768p"): (1344, 768),
    ("16:9", "1080p"): (1920, 1088),
    ("1:1", "512p"): (512, 512),
    ("1:1", "768p"): (768, 768),
    ("1:1", "1080p"): (1088, 1088),
    ("9:16", "512p"): (512, 896),
    ("9:16", "768p"): (768, 1344),
    ("9:16", "1080p"): (1088, 1920),
}

_ASPECT_VALUES: dict[AspectRatio, float] = {"16:9": 16 / 9, "1:1": 1.0, "9:16": 9 / 16}


def frame_size(aspect: AspectRatio, resolution: Resolution) -> tuple[int, int]:
    """Return the (width, height) in pixels for an aspect ratio and resolution."""
    return FRAME_SIZES[(aspect, resolution)]


def nearest_aspect(width: int, height: int) -> AspectRatio:
    """Return the supported aspect ratio closest to ``width / height`` in log space."""
    log_ratio = math.log(width / height)
    return min(
        get_args(AspectRatio),
        key=lambda name: abs(log_ratio - math.log(_ASPECT_VALUES[name])),
    )
