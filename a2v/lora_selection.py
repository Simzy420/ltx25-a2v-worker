"""Validation of the user's LoRA choice (torch-free)."""

import math
from collections.abc import Mapping

from a2v.errors import ErrorMessage, InputError
from a2v.lora_catalog import LORA_CATALOG, LoraSpec

LoraChoice = tuple[tuple[str, float], ...]


def _validated_strength(lora_id: str, value: object, spec: LoraSpec) -> float:
    invalid = InputError(
        ErrorMessage.LORA_STRENGTH_INVALID.format(
            lora_id=lora_id, min=spec.min_strength, max=spec.max_strength
        )
    )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise invalid
    try:
        strength = float(value)
    except OverflowError:
        raise invalid from None
    if not math.isfinite(strength) or not spec.min_strength <= strength <= spec.max_strength:
        raise invalid
    return strength


def normalize_loras(
    value: Mapping[str, object] | None,
    catalog: Mapping[str, LoraSpec] = LORA_CATALOG,
) -> LoraChoice:
    """Validate ``{lora_id: strength}``; return non-zero choices sorted by id.

    ``None`` and ``{}`` mean no LoRA; a strength of 0 is the same as disabled.

    Raises:
        InputError: if the selection is not an object, an id is unknown, or a
            strength is not a finite number within the LoRA's range.
    """
    if value is None:
        return ()
    if not isinstance(value, Mapping):
        raise InputError(ErrorMessage.LORA_SELECTION_INVALID)
    chosen: list[tuple[str, float]] = []
    for lora_id, raw in value.items():
        if not isinstance(lora_id, str):
            raise InputError(ErrorMessage.LORA_SELECTION_INVALID)
        spec = catalog.get(lora_id)
        if spec is None:
            available = ", ".join(repr(known) for known in catalog) or "none"
            raise InputError(ErrorMessage.LORA_UNKNOWN.format(lora_id=lora_id, available=available))
        strength = _validated_strength(lora_id, raw, spec)
        if strength != 0.0:
            chosen.append((lora_id, strength))
    return tuple(sorted(chosen))
