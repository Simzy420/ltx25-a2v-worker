"""Prompt templates offered as one-click chips; they only fill the prompt box."""

from typing import Literal

PromptTemplateId = Literal["Natural motion", "Talking head", "Music video"]

PROMPT_TEMPLATES: dict[PromptTemplateId, str] = {
    "Natural motion": "Natural, subtle motion that follows the audio.",
    "Talking head": (
        "A person speaking directly to the camera. Their lips, mouth and jaw move in "
        "precise sync with every word of the speech, with natural facial expressions, "
        "blinks and subtle head movement."
    ),
    "Music video": (
        "A singer performing the song on stage. Their lips, mouth and jaw move in "
        "precise sync with the sung vocals, with expressive facial emotion, natural "
        "breathing and subtle head and body movement, cinematic concert lighting."
    ),
}

DEFAULT_PROMPT_TEMPLATE: PromptTemplateId = "Natural motion"
DEFAULT_PROMPT = PROMPT_TEMPLATES[DEFAULT_PROMPT_TEMPLATE]
