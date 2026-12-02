from pathlib import Path

import numpy as np

from .features import extract_features

AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif"}


def load_dataset(root: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load audio under root/<genre>/<file> into features and labels."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES)
    if not paths:
        raise ValueError(f"No supported audio files found under {root}")

    features, labels = [], []
    for path in paths:
        genre = path.parent.name
        if path.parent == root:
            raise ValueError(f"Audio must be inside a genre subfolder: {path}")
        features.append(extract_features(path))
        labels.append(genre)
    return np.vstack(features), np.asarray(labels)
