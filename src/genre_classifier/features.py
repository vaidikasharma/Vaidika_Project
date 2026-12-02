from pathlib import Path

import librosa
import numpy as np



def _stats(values: np.ndarray) -> list[float]:
    return [float(np.mean(values)), float(np.std(values))]


def extract_features(audio_path: str | Path, duration: float = 30.0) -> np.ndarray:
    """Extract a fixed-length feature vector from an audio clip."""
    y, sr = librosa.load(str(audio_path), sr=22050, mono=True, duration=duration)
    if y.size == 0:
        raise ValueError(f"Audio file is empty or unreadable: {audio_path}")

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y)

    vector = []
    for matrix in (mfcc, chroma):
        for row in matrix:
            vector.extend(_stats(row))
    for feature in (centroid, bandwidth, rolloff, zcr):
        vector.extend(_stats(feature[0]))
    result = np.asarray(vector, dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite audio features produced for: {audio_path}")
    return result

