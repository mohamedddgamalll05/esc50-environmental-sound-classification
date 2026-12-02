"""Audio loading and YAMNet embedding extraction.

YAMNet (Apache-2.0, Google) expects mono float32 audio at 16 kHz in [-1, 1].
It returns one 1024-d embedding per 0.96 s window (0.48 s hop). A clip is
summarised by concatenating the mean and the max over its windows (2048-d).
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000
YAMNET_HANDLE = "https://tfhub.dev/google/yamnet/1"


def load_audio(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load an audio file as mono float32 at `sr` Hz."""
    import librosa

    wav, _ = librosa.load(path, sr=sr, mono=True)
    return wav.astype(np.float32)


def pool_embeddings(frames: np.ndarray) -> np.ndarray:
    """Mean+max pool a (n_windows, 1024) array to a single 2048-d vector."""
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 2 or frames.shape[0] == 0:
        raise ValueError(f"expected (n_windows, dim) with n_windows > 0, got {frames.shape}")
    return np.concatenate([frames.mean(axis=0), frames.max(axis=0)])


def load_yamnet():
    """Load YAMNet from TensorFlow Hub (downloaded once, then cached)."""
    import tensorflow_hub as hub

    return hub.load(YAMNET_HANDLE)


def embed(yamnet, wav: np.ndarray) -> np.ndarray:
    """Return the pooled 2048-d embedding for one waveform."""
    _scores, embeddings, _spec = yamnet(wav)
    return pool_embeddings(embeddings.numpy())
