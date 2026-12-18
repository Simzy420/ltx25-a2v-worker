"""Request/result types crossing the ZeroGPU process boundary (picklable, no tensors)."""

from dataclasses import dataclass

from a2v.audio_prep import PreparedAudio
from a2v.lora_selection import LoraChoice


@dataclass(frozen=True)
class GenerationRequest:
    """Everything the GPU function needs; all CPU-side preparation is already done."""

    image_path: str
    audio: PreparedAudio
    prompt: str
    width: int
    height: int
    seed: int
    loras: LoraChoice = ()


@dataclass(frozen=True)
class GenerationResult:
    """Paths of the generated files and the seed that produced them."""

    video_path: str
    last_frame_path: str
    seed: int
