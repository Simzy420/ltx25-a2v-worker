"""Audio preparation: decode, trim to the supported range, pad with silence to the frame grid.

PyAV decoding runs in a short-lived subprocess (``_audio_decode_worker.py``):
PyAV resamplers leave native threads in the calling process, and threads alive
at fork time deadlock the next ZeroGPU worker. This module never calls PyAV.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np

from a2v.errors import ErrorMessage, InputError

FRAME_RATE = 24
MIN_AUDIO_SECONDS = 1.0
MAX_AUDIO_SECONDS = 15.0
_FRAME_GRID_STEP = 8
_EPSILON = 1e-6
_OUTPUT_NAME = "prepared_audio.wav"
_PCM16_SAMPLE_WIDTH = 2
AUDIO_DECODE_TIMEOUT_S = 30
_WORKER_SCRIPT = Path(__file__).resolve().with_name("_audio_decode_worker.py")
_WORKER_SAMPLES_FILE = "samples.npy"
_WORKER_META_FILE = "meta.json"


class AudioDecodeError(Exception):
    """Internal: the decode subprocess failed; the message carries diagnostics (stderr)."""


@dataclass(frozen=True)
class PreparedAudio:
    """Audio ready for generation; ``path`` is a PCM16 WAV padded to ``video_seconds``."""

    path: str
    used_seconds: float
    num_frames: int
    video_seconds: float


def frames_for_duration(seconds: float) -> int:
    """Return the smallest ``8k + 1`` frame count at 24 fps covering ``seconds``.

    Computed in exact rational arithmetic so float noise can never yield a
    video shorter than the audio.
    """
    exact_frames = Fraction(seconds) * FRAME_RATE
    steps = max(1, math.ceil((exact_frames - 1) / _FRAME_GRID_STEP))
    return steps * _FRAME_GRID_STEP + 1


def _run_decode_worker(src_path: str, work_dir: str) -> None:
    """Run the PyAV decode worker in an isolated interpreter; raise ``AudioDecodeError`` on failure."""
    command = [
        sys.executable,
        "-I",
        str(_WORKER_SCRIPT),
        os.path.abspath(src_path),
        work_dir,
        repr(MAX_AUDIO_SECONDS),
    ]
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=AUDIO_DECODE_TIMEOUT_S, check=False
        )
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError(
            f"decode worker timed out after {AUDIO_DECODE_TIMEOUT_S} s; stderr: {exc.stderr!r}"
        ) from exc
    if result.returncode != 0:
        raise AudioDecodeError(
            f"decode worker exited with {result.returncode}; stderr: {result.stderr.strip()}"
        )


def _decode(src_path: str) -> tuple[np.ndarray, int]:
    """Decode up to ``MAX_AUDIO_SECONDS`` to int16 stereo ``(samples, 2)`` at the source rate."""
    with tempfile.TemporaryDirectory(prefix="a2v-audio-") as work_dir:
        try:
            _run_decode_worker(src_path, work_dir)
            with open(os.path.join(work_dir, _WORKER_META_FILE), encoding="utf-8") as fh:
                meta = json.load(fh)
            samples = np.load(os.path.join(work_dir, _WORKER_SAMPLES_FILE))
            rate = int(meta["sample_rate"])
            channels = meta["channels"]
        except (AudioDecodeError, OSError, ValueError, KeyError, TypeError) as exc:
            raise InputError(ErrorMessage.AUDIO_UNREADABLE) from exc
    if samples.ndim != 2 or samples.shape[1] != channels or len(samples) == 0 or rate <= 0:
        raise InputError(ErrorMessage.AUDIO_UNREADABLE) from AudioDecodeError(
            f"decode worker returned inconsistent output: shape={samples.shape} meta={meta}"
        )
    return samples, rate


def _write_wav(path: str, samples: np.ndarray, rate: int) -> None:
    """Write interleaved int16 ``(n, channels)`` samples as a PCM16 WAV (stdlib only)."""
    with wave.open(path, "wb") as wav:
        wav.setnchannels(samples.shape[1])
        wav.setsampwidth(_PCM16_SAMPLE_WIDTH)
        wav.setframerate(rate)
        wav.writeframes(np.ascontiguousarray(samples, dtype="<i2").tobytes())


def prepare_audio(src_path: str, out_dir: str) -> PreparedAudio:
    """Decode ``src_path``, keep at most 15 s, pad with silence to the frame grid.

    The sample rate is preserved; the output is always stereo (see
    ``_audio_decode_worker``). Raises ``InputError`` when the
    file cannot be decoded or holds less than one second of audio.
    """
    samples, rate = _decode(src_path)
    max_samples = round(MAX_AUDIO_SECONDS * rate)
    samples = samples[:max_samples]
    used_seconds = len(samples) / rate
    if used_seconds < MIN_AUDIO_SECONDS - _EPSILON:
        raise InputError(ErrorMessage.AUDIO_TOO_SHORT)

    num_frames = frames_for_duration(used_seconds)
    video_seconds = num_frames / FRAME_RATE
    total_samples = max(len(samples), math.ceil(video_seconds * rate))
    padding = np.zeros((total_samples - len(samples), samples.shape[1]), dtype=np.int16)
    padded = np.concatenate([samples, padding], axis=0)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, _OUTPUT_NAME)
    _write_wav(out_path, padded, rate)
    return PreparedAudio(out_path, used_seconds, num_frames, video_seconds)
