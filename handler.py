"""RunPod Serverless worker for LTX-2.5 Image + Audio to Video (48 GB GPU, FP8).

Runs on ephemeral container disk ($0 idle when workersMin=0, no network volume).
Uses ltx-pipelines A2VidPipelineTwoStage with FP8 weight casting (fp8_cast) and
default ModelRegistry retention + AllocatorTrimStrategy.TRIM so peak VRAM stays
comfortably inside a 48 GB GPU (A40 / A6000 / L40S).
"""

from __future__ import annotations

import base64
import copy
import gc
import logging
import os
import shutil
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("HF_HOME", "/tmp/hf_cache")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(process)d %(name)s %(levelname)s %(message)s",
)
logger = logging.getLogger("ltx25-runpod-worker")

import numpy as np
import requests
import runpod
import torch
from huggingface_hub import snapshot_download
from ltx_core.allocator_trim_strategy import AllocatorTrimStrategy
from ltx_core.components.guiders import MultiModalGuider, MultiModalGuiderParams
from ltx_core.loader.registry import ModelRegistry
from ltx_core.model.transformer.attention import AttentionFunction
from ltx_core.model.video_vae import AUTO_TILING
from ltx_core.quantization import fp8_cast
from ltx_core.types import VideoPixelShape
from ltx_pipelines.a2vid_two_stage import A2VidPipelineTwoStage
from ltx_pipelines.chunks import (
    Chunk,
    PlaybackSegment,
    denoise_chunks,
    generate_uniform_chunks,
    replace_chunks_audio,
    spatially_upsample_chunks,
)
from ltx_pipelines.utils.blocks import DiffusionStage
from ltx_pipelines.utils.constants import DISTILLED_SIGMAS, STAGE_2_DISTILLED_SIGMAS
from ltx_pipelines.utils.denoisers import GuidedDenoiser, SimpleDenoiser
from ltx_pipelines.utils.media_io import encode_media_segments
from ltx_pipelines.utils.model_paths import ModelPaths
from ltx_pipelines.utils.types import ImageConditioningInput, VideoAudio
from PIL import Image

from a2v.audio_prep import FRAME_RATE, prepare_audio
from a2v.calibration import DEFAULT_RESOLUTION
from a2v.engine_support import LastFrameCapture, PhaseTimings
from a2v.image_prep import oriented_size, prepare_image
from a2v.lora_assets import build_lora_bank, download_lora_files
from a2v.lora_runtime import LoraBank, lora_module_op
from a2v.lora_selection import normalize_loras
from a2v.prompts import DEFAULT_PROMPT
from a2v.seed import random_seed, validate_seed
from a2v.sizing import frame_size, nearest_aspect

MODEL_REPO = "Lightricks/LTX-2.5"
MODEL_FILES = {
    "transformer": "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "video_vae": "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    "audio_vae": "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "upsampler": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
}
X264_PRESET = "veryfast"
IMAGE_STRENGTH = 1.0
NEGATIVE_PROMPT = ""

_PIPELINE: A2VidPipelineTwoStage | None = None
_LORA_BANK: LoraBank | None = None


def _hf_token() -> str | None:
    return (os.environ.get("HF_TOKEN") or "").strip() or None


def _with_lora_hooks(stage: DiffusionStage, bank: LoraBank) -> DiffusionStage:
    builder = stage._transformer_builder
    return stage.with_builder(builder.with_module_ops((*builder.module_ops, lora_module_op(bank))))


def _ensure_pipeline() -> tuple[A2VidPipelineTwoStage, LoraBank]:
    global _PIPELINE, _LORA_BANK
    if _PIPELINE is not None and _LORA_BANK is not None:
        return _PIPELINE, _LORA_BANK

    t0 = time.perf_counter()
    token = _hf_token()
    logger.info("Downloading %s model files to %s...", MODEL_REPO, os.environ.get("HF_HOME"))
    model_dir = Path(
        snapshot_download(
            MODEL_REPO,
            allow_patterns=list(MODEL_FILES.values()),
            token=token,
            max_workers=8,
        )
    )
    logger.info("Model files ready in %.1fs", time.perf_counter() - t0)

    paths = {name: str(model_dir / filename) for name, filename in MODEL_FILES.items()}
    quant_policy = fp8_cast.build_policy(paths["transformer"])
    registry = ModelRegistry()  # default retention: unloads inactive stages to fit 48 GB VRAM

    pipeline = A2VidPipelineTwoStage(
        model_paths=ModelPaths.from_split(
            transformer_path=paths["transformer"],
            text_encoder_path=paths["text_encoder"],
            video_vae_path=paths["video_vae"],
            audio_vae_path=paths["audio_vae"],
        ),
        distilled_lora=[],
        spatial_upsampler_path=paths["upsampler"],
        loras=[],
        quantization=quant_policy,
        registry=registry,
        alloc_trim_strategy=AllocatorTrimStrategy.TRIM,
    )

    lora_paths = download_lora_files()
    bank = build_lora_bank(pipeline.stage_1, lora_paths)
    pipeline.stage_1 = _with_lora_hooks(pipeline.stage_1, bank)
    pipeline.stage_2 = _with_lora_hooks(pipeline.stage_2, bank)

    _PIPELINE = pipeline
    _LORA_BANK = bank
    logger.info("FP8 A2V pipeline initialized in %.1fs total", time.perf_counter() - t0)
    return _PIPELINE, _LORA_BANK


def _write_input_file(b64_data: str | None, url: str | None, dest: Path) -> Path:
    if b64_data:
        dest.write_bytes(base64.b64decode(b64_data))
        return dest
    if url:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
        return dest
    raise ValueError(f"Missing required input for {dest.name}")


def _save_frame_png(frame: torch.Tensor, path: Path) -> None:
    pixels = (frame.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()
    Image.fromarray(np.ascontiguousarray(pixels)).save(path, format="PNG")


def _playback(pipeline: A2VidPipelineTwoStage, refined: list[Chunk], ctx: Any, capture: LastFrameCapture) -> Iterator[PlaybackSegment]:
    batches = pipeline.video_decoder(refined[0].video, ctx.tiling_config, ctx.generator, dtype=ctx.vae_dtype)
    decoded = (PlaybackSegment(video=batch) for batch in capture.wrap(batches))
    return replace_chunks_audio(decoded, ctx.source_audio, FRAME_RATE)


def handler(job: dict[str, Any]) -> dict[str, Any]:
    start = time.perf_counter()
    inp = job.get("input") or {}
    work_dir = Path(tempfile.mkdtemp(prefix="ltx25-rp-"))
    try:
        pipeline, lora_bank = _ensure_pipeline()

        raw_img = _write_input_file(inp.get("image_b64"), inp.get("image_url"), work_dir / "in_image")
        audio_ext = str(inp.get("audio_ext") or ".wav")
        if not audio_ext.startswith("."):
            audio_ext = "." + audio_ext
        raw_aud = _write_input_file(inp.get("audio_b64"), inp.get("audio_url"), work_dir / f"in_audio{audio_ext}")

        prompt = inp.get("prompt")
        prompt_str = DEFAULT_PROMPT if prompt is None else str(prompt)
        aspect_ratio = inp.get("aspect_ratio") or None
        resolution = str(inp.get("resolution") or DEFAULT_RESOLUTION)
        seed_val = validate_seed(inp.get("seed"))
        seed = random_seed() if seed_val is None else seed_val
        loras = normalize_loras(inp.get("loras"))

        img_size = oriented_size(str(raw_img))
        aspect = aspect_ratio or nearest_aspect(*img_size)
        width, height = frame_size(aspect, resolution)  # type: ignore[arg-type]

        prep_audio = prepare_audio(str(raw_aud), str(work_dir))
        prep_img = prepare_image(str(raw_img), (width, height), str(work_dir))

        torch.cuda.reset_peak_memory_stats()
        timings = PhaseTimings(sync=torch.cuda.synchronize)

        with torch.inference_mode():
            stage_1 = pipeline.stage_1.with_attention(AttentionFunction.SDPA_FLASH)
            stage_2 = pipeline.stage_2.with_attention(AttentionFunction.SDPA_FLASH)

            run = copy.copy(pipeline)
            ctx = run._prepare_run(
                prompt=prompt_str,
                negative_prompt=NEGATIVE_PROMPT,
                seed=seed,
                height=height,
                width=width,
                num_frames=prep_audio.num_frames,
                frame_rate=FRAME_RATE,
                images=[ImageConditioningInput.at(prep_img, 0, IMAGE_STRENGTH)],
                color_space=None,
                audio_path=prep_audio.path,
                audio_start_time=0.0,
                audio_max_duration=None,
                vae_dtype=None,
                tiling_config=AUTO_TILING,
                enhance_prompt=False,
                enhance_static_cache=False,
            )

            device = pipeline.device
            sigmas = DISTILLED_SIGMAS.to(dtype=torch.float32, device=device)
            sigmas_2 = STAGE_2_DISTILLED_SIGMAS.to(dtype=torch.float32, device=device)
            denoiser = GuidedDenoiser(
                video_guider=MultiModalGuider(params=MultiModalGuiderParams(), negative_context=ctx.v_context_n),
                audio_guider=MultiModalGuider(params=MultiModalGuiderParams()),
            )

            chunks = generate_uniform_chunks(
                target=VideoPixelShape(
                    batch=1,
                    frames=ctx.num_frames,
                    height=ctx.stage_1_height,
                    width=ctx.stage_1_width,
                    fps=FRAME_RATE,
                ),
                context=VideoAudio(video=ctx.v_context_p, audio=ctx.a_context_p),
                device=device,
                dtype=ctx.dtype,
                config=ctx.chunk_config,
                video_scale_factors=stage_1.video_scale_factors,
                audio_latent=ctx.encoded_audio_latent,
                make_video_conditionings=pipeline._video_conditionings(ctx.images, ctx.num_frames),
            )

            with lora_bank.active(loras):
                with timings.phase("stage1"):
                    base = list(
                        denoise_chunks(
                            chunks,
                            stage_1,
                            sigmas=sigmas,
                            noiser=ctx.noiser,
                            fps=FRAME_RATE,
                            denoiser=denoiser,
                            freeze_audio=True,
                        )
                    )
                with timings.phase("upsample"):
                    upscaled = list(spatially_upsample_chunks(iter(base), pipeline.upsampler))
                del base
                with timings.phase("stage2"):
                    refined = list(
                        denoise_chunks(
                            iter(upscaled),
                            stage_2,
                            sigmas=sigmas_2,
                            noiser=ctx.noiser,
                            fps=FRAME_RATE,
                            denoiser=SimpleDenoiser(),
                            freeze_audio=True,
                        )
                    )
                del upscaled

            video_path = work_dir / "video.mp4"
            last_frame_path = work_dir / "last_frame.png"
            capture = LastFrameCapture(copy_frame=torch.Tensor.clone)
            with timings.phase("decode_encode"):
                encode_media_segments(
                    _playback(pipeline, refined, ctx, capture),
                    fps=FRAME_RATE,
                    output_path=video_path,
                    video_chunks_number=None,
                    preset=X264_PRESET,
                )
            if capture.last_frame is None:
                raise RuntimeError("Pipeline produced no video frames")
            _save_frame_png(capture.last_frame, last_frame_path)

        peak_gb = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "unknown"
        elapsed = round(time.perf_counter() - start, 2)
        logger.info("Done %dx%d x %df in %.1fs peak=%.1fGB gpu=%s", width, height, prep_audio.num_frames, elapsed, peak_gb, gpu_name)

        return {
            "video_b64": base64.b64encode(video_path.read_bytes()).decode("ascii"),
            "last_frame_b64": base64.b64encode(last_frame_path.read_bytes()).decode("ascii"),
            "seed": int(seed),
            "elapsed_s": elapsed,
            "gpu_name": gpu_name,
            "peak_vram_gb": peak_gb,
            "backend": "runpod-fp8-48gb",
        }
    except Exception as exc:
        logger.exception("RunPod LTX-2.5 worker failed")
        return {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
