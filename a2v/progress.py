"""Torch-free generation progress model.

``GenerationProgress`` wraps a ``gr.Progress``-style callable ``fn(fraction, desc=...)``
and maps engine phases onto one monotonic 0..1 fraction. Failures of ``fn`` (for example
a disconnected client) are logged and swallowed so reporting never breaks a generation.
"""

import logging
from collections.abc import Callable
from typing import Literal

logger = logging.getLogger(__name__)

ProgressFn = Callable[..., object]

PREPARING = 0.0
STAGE_1 = (0.05, 0.65)
STAGE_2 = (0.65, 0.85)
WRITING = 0.85

_STAGE_BANDS = {1: STAGE_1, 2: STAGE_2}
_STAGE_LABELS = {1: "Denoising stage 1", 2: "Refining stage 2"}


class GenerationProgress:
    """Reports preparing / denoising / writing phases to ``fn``; picklable (holds only ``fn``)."""

    def __init__(self, fn: ProgressFn | None) -> None:
        self._fn = fn

    def preparing(self, estimate_s: int) -> None:
        self._report(PREPARING, f"Preparing (estimated GPU time: {estimate_s} s)")

    def denoise_step(self, stage: Literal[1, 2], done: int, total: int) -> None:
        lo, hi = _STAGE_BANDS[stage]
        clamped_total = max(total, 0)
        clamped_done = min(max(done, 0), clamped_total)
        fraction = lo if clamped_total == 0 else lo + (hi - lo) * clamped_done / clamped_total
        self._report(fraction, f"{_STAGE_LABELS[stage]} ({clamped_done}/{clamped_total})")

    def writing(self) -> None:
        self._report(WRITING, "Writing video")

    def _report(self, fraction: float, desc: str) -> None:
        if self._fn is None:
            return
        try:
            self._fn(fraction, desc=desc)
        except Exception:
            logger.warning("Progress report failed; continuing without it", exc_info=True)


NULL_PROGRESS = GenerationProgress(None)
