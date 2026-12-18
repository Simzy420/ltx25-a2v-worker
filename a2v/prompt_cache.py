"""LRU cache of prompt embeddings in front of the pipeline's ``PromptEncoder``.

Each cache miss runs Gemma; a hit costs nothing. The cache lives in the GPU
worker and is lost when the worker is evicted.
"""

from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

DEFAULT_MAX_ENTRIES = 32


class CachedPromptEncoder:
    """Drop-in replacement for ``PromptEncoder.__call__`` that reuses past encodings.

    Only the prompts not yet cached are sent to ``inner``, in one batch. Calls
    that ask for prompt enhancement bypass the cache because their output is
    not a pure function of the prompt text.
    """

    def __init__(self, inner: Callable[..., Sequence[Any]], max_entries: int = DEFAULT_MAX_ENTRIES) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self.inner = inner
        self.max_entries = max_entries
        self._entries: OrderedDict[str, Any] = OrderedDict()

    def contains(self, prompt: str) -> bool:
        """Return True when ``prompt`` is cached (does not refresh its LRU position)."""
        return prompt in self._entries

    def __call__(self, prompts: Sequence[str], **kwargs: Any) -> list[Any]:
        if kwargs.get("enhance_first_prompt"):
            return list(self.inner(list(prompts), **kwargs))
        missing = [prompt for prompt in dict.fromkeys(prompts) if prompt not in self._entries]
        if missing:
            encoded = self.inner(missing, **kwargs)
            for prompt, embedding in zip(missing, encoded, strict=True):
                self._entries[prompt] = embedding
        results = [self._entries[prompt] for prompt in prompts]
        for prompt in dict.fromkeys(prompts):
            self._entries.move_to_end(prompt)
        self._evict_overflow()
        return results

    def _evict_overflow(self) -> None:
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)
