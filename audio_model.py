import base64
import io
import os
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())

import librosa
import librosa.display
import matplotlib
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from model import get_device

SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 128
SPECTROGRAM_FRAMES = 128
DEFAULT_AUDIO_MODEL_PATH = Path(__file__).resolve().parent / "best_audio_deepfake_model.pth"


def load_audio_mono_16k(source: Path | str | bytes, suffix: str = ".wav") -> np.ndarray:
    """Load audio from path or raw bytes and convert to normalized 16 kHz mono float32."""
    y: Optional[np.ndarray] = None
    sr: Optional[int] = None

    if isinstance(source, (bytes, bytearray)):
        raw = bytes(source)
        try:
            y, sr = sf.read(io.BytesIO(raw), dtype="float32")
        except Exception:
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(raw)
                tmp_path = tmp.name
            try:
                y, sr = librosa.load(tmp_path, sr=None, mono=False)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
    else:
        try:
            y, sr = sf.read(str(source), dtype="float32")
        except Exception:
            y, sr = librosa.load(str(source), sr=None, mono=False)

    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        raise ValueError("Audio file contains no samples.")

    # Convert stereo/multi-channel to mono regardless of (samples, ch) or (ch, samples) layout.
    if y.ndim == 2:
        ch_axis = 1 if y.shape[0] >= y.shape[1] else 0
        y = np.mean(y, axis=ch_axis)

    if sr is not None and sr != SAMPLE_RATE:
        y = librosa.resample(y, orig_sr=sr, target_sr=SAMPLE_RATE)

    if np.max(np.abs(y)) > 0:
        y = librosa.util.normalize(y)
    return y.astype(np.float32)


def extract_spectrogram_and_stats(y: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute a fixed (128, 128) normalized Mel spectrogram plus acoustic summary stats."""
    # Trim leading/trailing silence so short speech clips aren't dominated by silence.
    y_trimmed, _ = librosa.effects.trim(y, top_db=30)
    if y_trimmed.size >= SAMPLE_RATE // 4:
        y = y_trimmed

    # Pad or crop waveform to match 128 STFT/Mel frames (~2.05s at 16 kHz, hop=256).
    target_samples = (SPECTROGRAM_FRAMES - 1) * HOP_LENGTH + 1
    y_fixed = librosa.util.fix_length(y, size=target_samples)

    # STFT -> Mel Spectrogram in decibels.
    stft_mag = np.abs(librosa.stft(y_fixed, n_fft=N_FFT, hop_length=HOP_LENGTH))
    mel = librosa.feature.melspectrogram(
        S=stft_mag ** 2,
        sr=SAMPLE_RATE,
        n_mels=N_MELS,
    )
    mel_db = librosa.power_to_db(mel, ref=np.max)
    mel_db = librosa.util.fix_length(mel_db, size=SPECTROGRAM_FRAMES, axis=1)

    # Scale [-80, 0] dB into [0, 1] for CNN input.
    mel_norm = np.clip((mel_db + 80.0) / 80.0, 0.0, 1.0).astype(np.float32)

    rms = librosa.feature.rms(y=y_fixed)[0]
    centroid = librosa.feature.spectral_centroid(y=y_fixed, sr=SAMPLE_RATE)[0]
    bandwidth = librosa.feature.spectral_bandwidth(y=y_fixed, sr=SAMPLE_RATE)[0]
    pause_ratio = float(np.mean(rms < 0.02 * (np.max(rms) + 1e-8)))

    stats = {
        "duration_sec": round(len(y) / SAMPLE_RATE, 2),
        "spectral_centroid_hz": round(float(np.mean(centroid)), 1),
        "spectral_bandwidth_hz": round(float(np.mean(bandwidth)), 1),
        "pause_ratio_pct": round(pause_ratio * 100.0, 1),
    }
    return mel_norm, stats


def render_spectrogram_png_base64(mel_norm: np.ndarray) -> str:
    """Render a Matplotlib spectrogram image and return it as a base64 PNG data URL."""
    mel_db = mel_norm * 80.0 - 80.0
    fig, ax = plt.subplots(figsize=(6.0, 2.6), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    img = librosa.display.specshow(
        mel_db,
        sr=SAMPLE_RATE,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        cmap="magma",
        ax=ax,
    )
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.yaxis.set_tick_params(color="#94a3b8", labelcolor="#94a3b8")
    ax.set_title("STFT Mel-Spectrogram (16 kHz Mono)", color="#f8fafc", fontsize=10, pad=8)
    ax.set_xlabel("Time (s)", color="#94a3b8", fontsize=8)
    ax.set_ylabel("Frequency (Hz)", color="#94a3b8", fontsize=8)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


class AudioDeepfakeCNN(nn.Module):
    """3-block CNN classifying 128x128 audio spectrograms (0=FAKE, 1=REAL/ORIGINAL)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 14 * 14, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def load_audio_model(
    weights_path: Path | str = DEFAULT_AUDIO_MODEL_PATH,
    device: Optional[torch.device] = None,
) -> tuple[AudioDeepfakeCNN, torch.device]:
    """Load trained AudioDeepfakeCNN weights onto the target device."""
    target_device = device or get_device()
    model = AudioDeepfakeCNN().to(target_device)
    state_dict = torch.load(weights_path, map_location=target_device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, target_device


def predict_audio_bytes(
    model: AudioDeepfakeCNN,
    audio_bytes: bytes,
    device: torch.device,
    filename: str = "audio.wav",
    include_spectrogram: bool = True,
) -> Dict[str, object]:
    """Run spectrogram extraction and deepfake classification on raw audio bytes."""
    suffix = Path(filename).suffix or ".wav"
    y = load_audio_mono_16k(audio_bytes, suffix=suffix)
    mel_norm, stats = extract_spectrogram_and_stats(y)

    tensor = torch.from_numpy(mel_norm).unsqueeze(0).unsqueeze(0).to(device)
    with torch.no_grad():
        logit = model(tensor)
        real_prob = torch.sigmoid(logit).item()

    fake_prob = 1.0 - real_prob
    is_real = real_prob >= 0.5
    result: Dict[str, object] = {
        "media_type": "audio",
        "prediction": "ORIGINAL (REAL)" if is_real else "FAKE / AI-GENERATED",
        "is_real": is_real,
        "real_probability": round(real_prob * 100, 2),
        "fake_probability": round(fake_prob * 100, 2),
        "confidence": round((real_prob if is_real else fake_prob) * 100, 2),
        "audio_stats": stats,
    }
    if include_spectrogram:
        result["spectrogram_data_url"] = render_spectrogram_png_base64(mel_norm)
    return result
