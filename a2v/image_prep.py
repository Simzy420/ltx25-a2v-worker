"""Prepare the conditioning image: orient, flatten alpha, cover-scale and center-crop."""

import uuid
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from a2v.errors import ErrorMessage, InputError


EXIF_ORIENTATION_TAG = 0x0112
ROTATED_ORIENTATIONS = (5, 6, 7, 8)  # EXIF orientations that swap width and height


def oriented_size(path: str) -> tuple[int, int]:
    """Return the image's (width, height) after EXIF orientation, reading only the header.

    Raises ``InputError(ErrorMessage.IMAGE_UNREADABLE)`` if the file cannot be opened.
    """
    try:
        with Image.open(path) as opened:
            width, height = opened.size
            orientation = opened.getexif().get(EXIF_ORIENTATION_TAG, 1)
    except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError) as exc:
        raise InputError(ErrorMessage.IMAGE_UNREADABLE) from exc
    return (height, width) if orientation in ROTATED_ORIENTATIONS else (width, height)


def _load_rgb(src_path: str) -> Image.Image:
    """Open an image, apply EXIF orientation and flatten transparency onto white."""
    try:
        with Image.open(src_path) as opened:
            image = ImageOps.exif_transpose(opened)
            image.load()
    except (OSError, UnidentifiedImageError, ValueError, Image.DecompressionBombError) as exc:
        raise InputError(ErrorMessage.IMAGE_UNREADABLE) from exc

    if image.mode in ("RGBA", "LA", "P", "PA"):
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(background, rgba).convert("RGB")
    return image.convert("RGB")


def _cover_crop(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Scale to cover ``size`` (never stretching) and crop the center."""
    target_w, target_h = size
    scale = max(target_w / image.width, target_h / image.height)
    new_w = max(target_w, round(image.width * scale))
    new_h = max(target_h, round(image.height * scale))
    scaled = image.resize((new_w, new_h), Image.Resampling.LANCZOS)
    left = (new_w - target_w) // 2
    top = (new_h - target_h) // 2
    return scaled.crop((left, top, left + target_w, top + target_h))


def prepare_image(src_path: str, size: tuple[int, int], out_dir: str) -> str:
    """Return the path of a PNG of exactly ``size`` (width, height) cropped from the source.

    Raises ``InputError(ErrorMessage.IMAGE_UNREADABLE)`` if the file cannot be decoded.
    """
    result = _cover_crop(_load_rgb(src_path), size)
    out_path = Path(out_dir) / f"frame_{uuid.uuid4().hex}.png"
    result.save(out_path, format="PNG")
    return str(out_path)
