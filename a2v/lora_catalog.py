"""Curated style LoRAs offered by the app (torch-free)."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class LoraSpec:
    """One downloadable style LoRA pinned to an exact repository revision."""

    id: str
    label: str
    repo: str
    revision: str
    filename: str
    min_strength: float
    max_strength: float
    step: float
    default_strength: float
    author: str
    url: str


_SPECS = (
    LoraSpec(
        id="soft-enhance",
        label="Soft Enhance",
        repo="vrgamedevgirl84/LTX_2.3_Soft_Enhance_Style_LoRa",
        revision="53c45045b8a229b49904f74d2640f30a6ae8a9bb",
        filename="LTX2.3_Soft_Enhance.safetensors",
        min_strength=0.0,
        max_strength=1.5,
        step=0.05,
        default_strength=1.0,
        author="vrgamedevgirl84",
        url="https://huggingface.co/vrgamedevgirl84/LTX_2.3_Soft_Enhance_Style_LoRa",
    ),
)

# Insertion order is the display order.
LORA_CATALOG: Mapping[str, LoraSpec] = MappingProxyType({spec.id: spec for spec in _SPECS})
