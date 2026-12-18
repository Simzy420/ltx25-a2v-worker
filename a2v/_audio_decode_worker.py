"""Standalone PyAV decode worker, run as ``python -I _audio_decode_worker.py SRC OUT_DIR MAX_SECONDS``.

PyAV resampling leaves native threads alive; in the Space main process they
deadlock the next forked ZeroGPU worker. This script therefore runs in a
short-lived subprocess and must import only the stdlib, ``av`` and ``numpy``
(``-I`` drops this directory from ``sys.path``, so ``a2v`` is not importable).

It decodes the first ``MAX_SECONDS`` of audio at the source sample rate to
interleaved int16 stereo and writes ``samples.npy`` (shape ``(n, 2)``) and
``meta.json`` into ``OUT_DIR``. The LTX-2.5 audio VAE only accepts two
channels: mono is duplicated sample-exactly (FFmpeg's upmix would attenuate
it by 3 dB) and layouts with more channels are downmixed by FFmpeg. Any failure exits
non-zero with the reason on stderr.
"""

import json
import os
import sys

import av
import numpy as np

SAMPLES_FILE = "samples.npy"
META_FILE = "meta.json"
_USAGE_EXIT_CODE = 64
_DECODE_FAILED_EXIT_CODE = 2
_STEREO_CHANNELS = 2


def decode(src_path: str, max_seconds: float) -> tuple[np.ndarray, int]:
    """Return ``(samples[n, 2], sample_rate)`` for the first ``max_seconds``."""
    with av.open(src_path) as container:
        if not container.streams.audio:
            raise ValueError("no audio stream")
        stream = container.streams.audio[0]
        rate = stream.rate
        channels = len(stream.layout.channels)
        if not rate or not channels:
            raise ValueError(f"invalid stream: rate={rate} channels={channels}")
        max_samples = round(max_seconds * rate)
        if channels > _STEREO_CHANNELS:
            channels = _STEREO_CHANNELS
            layout = "stereo"
        else:
            layout = stream.layout
        resampler = av.AudioResampler(format="s16", layout=layout, rate=rate)
        chunks: list[np.ndarray] = []
        collected = 0
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunk = out.to_ndarray().reshape(-1, channels)
                chunks.append(chunk)
                collected += len(chunk)
            if collected >= max_samples:
                break
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1, channels))
    if not chunks:
        raise ValueError("no audio samples decoded")
    samples = np.concatenate(chunks, axis=0)[:max_samples]
    if channels == 1:
        samples = np.repeat(samples, _STEREO_CHANNELS, axis=1)
    return samples, rate


def main(argv: list[str]) -> int:
    if len(argv) != 4:
        print("usage: _audio_decode_worker.py SRC OUT_DIR MAX_SECONDS", file=sys.stderr)
        return _USAGE_EXIT_CODE
    src_path, out_dir, max_seconds = argv[1], argv[2], float(argv[3])
    try:
        samples, rate = decode(src_path, max_seconds)
    except (av.error.FFmpegError, ValueError, OSError) as exc:
        print(f"decode failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return _DECODE_FAILED_EXIT_CODE
    np.save(os.path.join(out_dir, SAMPLES_FILE), np.ascontiguousarray(samples, dtype=np.int16))
    meta = {"sample_rate": rate, "channels": samples.shape[1]}
    with open(os.path.join(out_dir, META_FILE), "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
