import numpy as np


def normalize_rms(y: np.ndarray, target_rms_db: float = -20.0) -> np.ndarray:
    """Normalize signal to a target RMS (given in dBFS).

    This is a simple RMS-based scaler and does not perform full loudness (LUFS) matching,
    but is lightweight and good enough for preprocessing before ASR.
    """
    if y is None:
        return y
    # root mean square
    rms = np.sqrt(np.mean(np.square(y)))
    # target in linear scale (assume full scale = 1.0)
    target = 10 ** (target_rms_db / 20.0)
    if rms <= 0:
        return y
    return y * (target / rms)
