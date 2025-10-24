import os
from typing import Optional
import librosa
import noisereduce as nr
import numpy as np
import soundfile as sf
from scipy import signal
from services.filter_service.utils import normalize_rms


def highpass_filter(y: np.ndarray, sr: int, cutoff: float = 80.0) -> np.ndarray:
    """Apply a 2nd-order Butterworth high-pass filter to remove low-frequency rumble."""
    b, a = signal.butter(2, cutoff / (sr / 2), btype="highpass")
    return signal.filtfilt(b, a, y)


def process_audio(
    file_path: str,
    save_dir: str = "./storage/output_audio",
    target_sr: int = 16000,
    target_rms_db: float = -20.0,
    noise_seconds: float = 0.5,
    prop_decrease: float = 0.7,
) -> str:
    """Load WAV, denoise, normalize and save enhanced file."""
    y, sr = librosa.load(file_path, sr=target_sr, mono=True)

    # High-pass filter
    y = highpass_filter(y, sr, cutoff=80.0)

    # Short segment as noise profile
    n_noise_samples = int(min(len(y), int(noise_seconds * sr)))
    noise_clip = y[:n_noise_samples] if n_noise_samples > 0 else np.zeros(min(256, len(y)))

    # Denoise
    reduced = nr.reduce_noise(
        y=y,
        sr=sr,
        stationary=True,
        prop_decrease=prop_decrease,
        use_tqdm=False
    )

    # Normalize loudness
    normalized = normalize_rms(reduced, target_rms_db)

    # Save
    os.makedirs(save_dir, exist_ok=True)
    base = os.path.basename(file_path)
    out_name = base.replace(".wav", "_enhanced.wav")
    out_path = os.path.join(save_dir, out_name)
    sf.write(out_path, normalized, sr, subtype="PCM_16")
    return out_path
