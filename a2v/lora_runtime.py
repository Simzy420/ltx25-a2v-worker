"""Runtime side of LoRA support: factor loading (torch + safetensors only, no ltx_core)."""

from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from a2v.lora_selection import LoraChoice

_KEY_PREFIX = "diffusion_model."
_DOWN_SUFFIX = ".lora_A.weight"
_UP_SUFFIX = ".lora_B.weight"


@dataclass(frozen=True)
class LoraFactors:
    """Low-rank pair for one Linear: ``down`` is (rank, in), ``up`` is (out, rank)."""

    down: torch.Tensor
    up: torch.Tensor


def _split_key(key: str) -> tuple[str, str]:
    name = key.removeprefix(_KEY_PREFIX)
    for suffix in (_DOWN_SUFFIX, _UP_SUFFIX):
        if name.endswith(suffix):
            return name.removesuffix(suffix), suffix
    raise ValueError(f"Unsupported LoRA key {key!r}: expected lora_A/lora_B weight")


def _linear_for(model: nn.Module, module_name: str, key: str) -> nn.Linear:
    try:
        module = model.get_submodule(module_name)
    except AttributeError as error:
        raise ValueError(f"LoRA key {key!r} targets no module {module_name!r}") from error
    if not isinstance(module, nn.Linear):
        raise ValueError(f"LoRA key {key!r} targets {module_name!r}, which is not a Linear")
    return module


def _check_shapes(name: str, linear: nn.Linear, down: torch.Tensor, up: torch.Tensor) -> None:
    valid = (
        down.ndim == 2
        and up.ndim == 2
        and down.shape[1] == linear.in_features
        and up.shape == (linear.out_features, down.shape[0])
    )
    if not valid:
        raise ValueError(
            f"LoRA factor shape mismatch for {name!r}: lora_A {tuple(down.shape)}, "
            f"lora_B {tuple(up.shape)}, Linear is "
            f"({linear.in_features} -> {linear.out_features})"
        )


def load_lora_factors(
    path: Path, model: nn.Module, device: torch.device, dtype: torch.dtype
) -> dict[str, LoraFactors]:
    """Read a LoRA safetensors file into per-module factors validated against ``model``."""
    pairs: dict[str, dict[str, torch.Tensor]] = defaultdict(dict)
    for key, tensor in load_file(str(path)).items():
        name, suffix = _split_key(key)
        _linear_for(model, name, key)
        pairs[name][suffix] = tensor
    factors: dict[str, LoraFactors] = {}
    for name, pair in pairs.items():
        for suffix in (_DOWN_SUFFIX, _UP_SUFFIX):
            if suffix not in pair:
                raise ValueError(f"LoRA module {name!r} is missing its {suffix[1:-7]} weight")
        down, up = pair[_DOWN_SUFFIX], pair[_UP_SUFFIX]
        _check_shapes(name, _linear_for(model, name, name), down, up)
        factors[name] = LoraFactors(down.to(device, dtype), up.to(device, dtype))
    return factors


LORA_HOOK_OP_NAME = "style-lora-hooks"


class LoraBank:
    """Holds loaded LoRA factors and the per-run active selection."""

    def __init__(self, factors: Mapping[str, Mapping[str, LoraFactors]]) -> None:
        self._factors = {lora_id: dict(modules) for lora_id, modules in factors.items()}
        self._module_names = frozenset(
            name for modules in self._factors.values() for name in modules
        )
        self._active: dict[str, list[tuple[LoraFactors, float]]] | None = None

    def module_names(self) -> frozenset[str]:
        return self._module_names

    @contextmanager
    def active(self, choice: LoraChoice) -> Iterator[None]:
        """Activate ``choice`` for one run; always resets on exit."""
        if self._active is not None:
            raise RuntimeError("LoRA selection is already active")
        by_module: dict[str, list[tuple[LoraFactors, float]]] = defaultdict(list)
        for lora_id, strength in choice:
            for name, factors in self._factors[lora_id].items():
                by_module[name].append((factors, strength))
        self._active = by_module
        try:
            yield
        finally:
            self._active = None

    def applies(self, module_name: str) -> bool:
        """True when a LoRA is active for ``module_name``."""
        return bool((self._active or {}).get(module_name))

    def delta(self, module_name: str, x: torch.Tensor) -> torch.Tensor | None:
        """Summed low-rank update for ``module_name``, or None when nothing applies."""
        pairs = (self._active or {}).get(module_name)
        if not pairs:
            return None
        total = None
        for factors, strength in pairs:
            term = F.linear(F.linear(x, factors.down), factors.up) * strength
            total = term if total is None else total + term
        return total


def install_lora_hooks(bank: LoraBank) -> Callable[[nn.Module], nn.Module]:
    """Return a mutator registering one LoRA forward hook per targeted module."""

    def mutate(model: nn.Module) -> nn.Module:
        modules = dict(model.named_modules())
        for name in bank.module_names():
            modules[name].register_forward_hook(
                _make_hook(bank, name), with_kwargs=True
            )
        return model

    return mutate


def _make_hook(bank: LoraBank, name: str):
    def hook(
        _module: nn.Module, args: tuple, kwargs: dict, output: torch.Tensor
    ) -> torch.Tensor | None:
        if not bank.applies(name):
            return None
        x = args[0] if args else kwargs["input"]
        return output + bank.delta(name, x)

    return hook
