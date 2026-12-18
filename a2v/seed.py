"""Seed generation and validation."""

import math
import secrets

from a2v.errors import ErrorMessage, InputError

MAX_SEED = 2**31 - 1

SEED_HELP_TEXT = (
    "A fixed seed gives similar quality. If a random seed gave you a video you're happy with, "
    "keep it for your next video. Whole numbers from 0 to 2147483647."
)


def random_seed() -> int:
    """Return a random seed in ``0..MAX_SEED``."""
    return secrets.randbelow(MAX_SEED + 1)


def validate_seed(value: float | int | None) -> int | None:
    """Validate a user seed; ``None`` stays ``None``, integral floats become ``int``.

    Raises:
        InputError: if the value is not a whole number within ``0..MAX_SEED``.
    """
    if value is None:
        return None
    if isinstance(value, bool) or (isinstance(value, float) and not math.isfinite(value)):
        raise InputError(ErrorMessage.SEED_INVALID)
    if value != int(value) or not 0 <= value <= MAX_SEED:
        raise InputError(ErrorMessage.SEED_INVALID)
    return int(value)
