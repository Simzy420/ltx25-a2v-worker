"""LoRA assets for the GPU pipeline: download, factor loading and the hook module op.

Runs at module scope (from ``a2v.models``) so the factors are moved to "cuda"
before ZeroGPU packs the startup state, like the registry's retained weights.

Private ltx-core / ltx-pipelines APIs used here (``DiffusionStage._transformer_builder``,
``ltx_core.loader.shell.create_shell``, ``SimpleBuilder.with_module_ops``) are only
stable at the pinned commit 4f521619; re-check them when bumping.
"""

import logging
import os
from collections.abc import Mapping
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from ltx_core.loader.module_ops import ModuleOps
from ltx_core.loader.shell import create_shell
from ltx_pipelines.utils.blocks import DiffusionStage

from a2v.lora_catalog import LORA_CATALOG, LoraSpec
from a2v.lora_runtime import LORA_HOOK_OP_NAME, LoraBank, install_lora_hooks, load_lora_factors

logger = logging.getLogger(__name__)

CUDA = torch.device("cuda")
DTYPE = torch.bfloat16
_TRANSFORMER_ROOT_ATTRIBUTE = "transformer_blocks"


def download_lora_files(catalog: Mapping[str, LoraSpec] = LORA_CATALOG) -> dict[str, Path]:
    """Download every catalog LoRA at its pinned revision; return lora id -> local file."""
    token = os.environ.get("HF_TOKEN")
    return {
        lora_id: Path(hf_hub_download(spec.repo, spec.filename, revision=spec.revision, token=token))
        for lora_id, spec in catalog.items()
    }


def _transformer_shell(stage: DiffusionStage) -> torch.nn.Module:
    """The stage's bare ``LTXModel`` on "meta" (never the ``X0Model`` wrapper); private APIs, pinned 4f521619."""
    builder = stage._transformer_builder
    mapping = builder.registry.mapping(builder.paths, builder.sd_ops)
    return create_shell(builder.configurator, dict(mapping.checkpoint_metadata)).shell


def build_lora_bank(stage: DiffusionStage, paths: Mapping[str, Path]) -> LoraBank:
    """Load each LoRA's factors onto the GPU, validated against the stage's transformer layout."""
    shell = _transformer_shell(stage)
    factors = {lora_id: load_lora_factors(path, shell, device=CUDA, dtype=DTYPE) for lora_id, path in paths.items()}
    for lora_id, modules in factors.items():
        logger.info("Loaded LoRA %s: %d target modules", lora_id, len(modules))
    return LoraBank(factors)


def _is_transformer_root(model: torch.nn.Module) -> bool:
    return hasattr(model, _TRANSFORMER_ROOT_ATTRIBUTE)


def lora_module_op(bank: LoraBank) -> ModuleOps:
    """Shell op that registers the bank's forward hooks on every transformer the builder creates."""
    return ModuleOps(LORA_HOOK_OP_NAME, matcher=_is_transformer_root, mutator=install_lora_hooks(bank))
