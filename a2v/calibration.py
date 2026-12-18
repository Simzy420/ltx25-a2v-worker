"""GPU-time calibration measured on the ZeroGPU Space.

Measured by the feasibility spike (plan Task 2, see ``spike/RESULTS.md``) on a
ZeroGPU ``xlarge`` worker with the distilled 8+3-step two-stage A2V pipeline.

Re-checked on the deployed Space (2026-11-09, plan Task 10) against GPU job
times logged by the engine: 768p 16:9 / 10 s 28-35 s (request 71-77 s),
1080p 16:9 / 10 s 84 s (request 135 s), 1080p 9:16 / 15 s 141 s (request 191 s).
The linear estimate over-counts mid sizes and under-counts the 1080p / 15 s
edge (attention cost grows faster than linear), but every measured run stays
within its request (smallest request / actual ratio about 1.3), so the
coefficients are kept.

LoRA overhead per active adapter: 0.10, the largest measured overhead rounded
up (LoRA spike: 768p 9:16 / 10 s +8.0%, 1080p 16:9 / 15 s +9.6%; see
``spike/RESULTS.md``).
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Calibration:
    """Coefficients of the per-run GPU time estimate, in seconds."""

    fixed_s: float
    prompt_encode_s: float
    per_megapixel_frame_s: float
    min_request_s: int
    per_call_cap_s: int
    attention_backend: str
    lora_overhead_fraction: float


CALIBRATION = Calibration(
    fixed_s=10.0,
    prompt_encode_s=4.0,
    per_megapixel_frame_s=0.15,
    min_request_s=30,
    per_call_cap_s=300,
    attention_backend="SDPA_FLASH",
    lora_overhead_fraction=0.10,
)

DEFAULT_RESOLUTION = "768p"
