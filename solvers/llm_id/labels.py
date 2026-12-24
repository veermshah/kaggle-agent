"""The 18 candidate models, in a fixed order that every array in this package uses."""
import numpy as np

PROVIDERS = {
    "openai": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra"],
    "google": ["gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
    "anthropic": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "qwen": ["qwen3.8-max"],
    "zai": ["glm-5.3", "glm-5.3-flash"],
    "moonshot": ["kimi-k3"],
}
LABELS = [m for models in PROVIDERS.values() for m in models]
K = len(LABELS)
INDEX = {m: i for i, m in enumerate(LABELS)}
PROVIDER_NAMES = list(PROVIDERS)
PROVIDER_OF = np.array([p for p, models in enumerate(PROVIDERS.values()) for _ in models])


def encode(models):
    """Model names to class numbers; an unknown name is an error, never a silent -1."""
    return np.array([INDEX[m] for m in models], dtype=int)
