"""Torch-free helpers behind the GPU engine (``a2v.engine``).

Everything here is plain Python so it can be unit-tested on a CPU machine; the
engine injects the GPU specifics (CUDA synchronisation, tensor copies) at the call site.
"""

import shutil
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Protocol, TypeVar

T = TypeVar("T")


class FrameBatch(Protocol):
    """A ``(frames, H, W, C)`` batch: a torch tensor in the engine, a numpy array in tests."""

    shape: tuple[int, ...]

    def __getitem__(self, index: int) -> Any: ...


# --------------------------------------------------------------------------- output pruning
def prune_old_run_dirs(parent: Path, max_age_s: float, now: float | None = None) -> list[Path]:
    """Delete run directories under ``parent`` last modified more than ``max_age_s`` ago.

    Plain files and a missing ``parent`` are ignored, and so is a directory that a
    concurrent run removes while this one inspects it. Returns the removed directories.
    """
    if not parent.is_dir():
        return []
    cutoff = (time.time() if now is None else now) - max_age_s
    removed = []
    for entry in parent.iterdir():
        try:
            is_stale = entry.is_dir() and entry.stat().st_mtime < cutoff
        except FileNotFoundError:
            continue  # pruned by a concurrent run between listing and stat
        if is_stale:
            shutil.rmtree(entry, ignore_errors=True)
            removed.append(entry)
    return removed


# --------------------------------------------------------------------------- phase timing
def _no_sync() -> None:
    return None


class PhaseTimings:
    """Per-run phase durations in seconds.

    ``sync`` runs at both edges of every phase (``torch.cuda.synchronize`` in the
    engine) so asynchronous GPU work is charged to the phase that queued it.
    """

    def __init__(
        self, sync: Callable[[], None] = _no_sync, clock: Callable[[], float] = time.perf_counter
    ) -> None:
        self.phases: dict[str, float] = {}
        self._sync = sync
        self._clock = clock

    def add(self, name: str, seconds: float) -> None:
        self.phases[name] = round(self.phases.get(name, 0.0) + seconds, 3)

    @contextmanager
    def phase(self, name: str) -> Iterator[None]:
        self._sync()
        start = self._clock()
        try:
            yield
        finally:
            self._sync()
            self.add(name, self._clock() - start)

    def timed(self, name: str, fn: Callable[..., T]) -> Callable[..., T]:
        """Return ``fn`` wrapped so each call adds to phase ``name``."""

        def call(*args: Any, **kwargs: Any) -> T:
            with self.phase(name):
                return fn(*args, **kwargs)

        return call

    def exclude(self, outer: str, nested: str) -> None:
        """Remove the time of phase ``nested`` that ran inside ``outer`` from ``outer``."""
        inner = self.phases.get(nested, 0.0)
        self.phases[outer] = round(max(0.0, self.phases.get(outer, 0.0) - inner), 3)


# --------------------------------------------------------------------------- denoise step reporting
class StepReportingDenoiser:
    """Forward calls to ``inner`` and report the 1-based count of completed calls.

    The ltx-pipelines sampler calls its denoiser exactly once per step, so the
    call count is the step count. A call that raises is not reported.
    """

    def __init__(self, inner: Callable[..., T], on_step: Callable[[int], None]) -> None:
        self._inner = inner
        self._on_step = on_step
        self._done = 0

    def __call__(self, *args: Any, **kwargs: Any) -> T:
        result = self._inner(*args, **kwargs)
        self._done += 1
        self._on_step(self._done)
        return result


# --------------------------------------------------------------------------- last-frame capture
B = TypeVar("B", bound=FrameBatch)


class LastFrameCapture:
    """Pass-through over decoded frame batches that keeps a copy of only the last frame.

    ``copy_frame`` detaches the frame from its batch (``Tensor.clone`` in the
    engine) so the batch itself can be freed once the encoder has consumed it.
    """

    def __init__(self, copy_frame: Callable[[Any], Any]) -> None:
        self._copy_frame = copy_frame
        self.last_frame: Any | None = None
        self.frame_count = 0

    def wrap(self, batches: Iterable[B]) -> Iterator[B]:
        for batch in batches:
            self.last_frame = self._copy_frame(batch[-1])
            self.frame_count += batch.shape[0]
            yield batch
