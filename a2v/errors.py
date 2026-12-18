"""User-facing error type and message copy shared by input preparation and the service."""


class InputError(Exception):
    """An input problem the user can fix; ``message`` is safe to show in the UI."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class ErrorMessage:
    """Exact user-facing copy for every error the app reports."""

    AUDIO_TOO_SHORT = "The audio must be at least 1 second long."
    AUDIO_UNREADABLE = (
        "The audio file could not be read. Please upload a common audio format (wav, mp3, m4a, ogg)."
    )
    IMAGE_MISSING = "Please upload an image."
    AUDIO_MISSING = "Please upload an audio file."
    IMAGE_UNREADABLE = "The image file could not be read."
    SEED_INVALID = "Seed must be a whole number from 0 to 2147483647."
    LORA_UNKNOWN = "Unknown LoRA {lora_id!r}. Available LoRAs: {available}."
    LORA_STRENGTH_INVALID = "Strength for LoRA {lora_id!r} must be a number from {min} to {max}."
    LORA_SELECTION_INVALID = (
        'loras must be an object mapping LoRA ids to strengths, for example {"soft-enhance": 1.0}.'
    )
    OVER_GPU_LIMIT = (
        "This combination needs more GPU time than one run allows. "
        "Try a lower resolution or a shorter audio clip."
    )
    QUOTA_EXCEEDED = (
        "You don't have enough GPU quota left for this run. "
        "Try a lower resolution or a shorter audio clip, or come back later."
    )
    OUT_OF_MEMORY = (
        "This combination ran out of GPU memory. Try a lower resolution or a shorter audio clip."
    )
    GPU_ABORTED = (
        "The GPU run was interrupted. Please try again; "
        "if it keeps failing, try a lower resolution or a shorter audio clip."
    )


GENERIC_FAILURE = "Something went wrong while generating the video. Please try again."


def to_user_message(exc: BaseException) -> str:
    """Map an exception to safe, user-facing copy (pure; the caller logs the original).

    Recognises ZeroGPU quota/duration/abort errors and CUDA out-of-memory
    without importing torch. ZeroGPU raises ``gr.Error(message, title=...)``
    with the category only in ``title``, so the title is inspected too.
    Unknown errors yield a generic message.
    """
    if isinstance(exc, InputError):
        return exc.message
    title = getattr(exc, "title", None)
    text = f"{title}: {exc}" if isinstance(title, str) and title else str(exc)
    lowered = text.lower()
    if "quota exceeded" in lowered:
        return ErrorMessage.QUOTA_EXCEEDED
    if "illegal duration" in lowered:
        return ErrorMessage.OVER_GPU_LIMIT
    if type(exc).__name__ == "OutOfMemoryError" or "cuda out of memory" in lowered:
        return ErrorMessage.OUT_OF_MEMORY
    if "gpu task aborted" in lowered:
        return ErrorMessage.GPU_ABORTED
    return GENERIC_FAILURE
