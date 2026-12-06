import base64
import os
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

VIDEO_CACHE_DIR = Path(__file__).resolve().parent / "video_cache"
MPL_CACHE_DIR = Path(__file__).resolve().parent / ".mpl_cache"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

from model import get_device

IMAGE_SIZE = 224
NUM_FRAMES = 8
CNN_FEAT_DIM = 1280
SPATIAL_ANALYSIS_DIM = 15
FRAME_FEAT_DIM = CNN_FEAT_DIM + SPATIAL_ANALYSIS_DIM

FACE_LANDMARKER_TASK = VIDEO_CACHE_DIR / "face_landmarker.task"
DEFAULT_VIDEO_MODEL_PATH = Path(__file__).resolve().parent / "best_video_deepfake_model.pth"

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

_cnn_backbone: Optional[nn.Module] = None
_cnn_device: Optional[torch.device] = None
_face_landmarker: Optional[mp_vision.FaceLandmarker] = None


def get_cnn_backbone(device: Optional[torch.device] = None) -> Tuple[nn.Module, torch.device]:
    """Load and cache pretrained EfficientNet-B0 feature extractor."""
    global _cnn_backbone, _cnn_device
    target_device = device or get_device()
    if _cnn_backbone is None or _cnn_device != target_device:
        hub_dir = VIDEO_CACHE_DIR / "torch_hub"
        hub_dir.mkdir(parents=True, exist_ok=True)
        torch.hub.set_dir(str(hub_dir))

        weights = EfficientNet_B0_Weights.DEFAULT
        backbone = efficientnet_b0(weights=weights)
        backbone.classifier = nn.Identity()
        backbone.eval()
        for param in backbone.parameters():
            param.requires_grad = False
        _cnn_backbone = backbone.to(target_device)
        _cnn_device = target_device
    return _cnn_backbone, _cnn_device


def get_face_landmarker() -> Optional[mp_vision.FaceLandmarker]:
    """Load MediaPipe FaceLandmarker once if the task bundle is present."""
    global _face_landmarker
    if _face_landmarker is None and FACE_LANDMARKER_TASK.is_file():
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(FACE_LANDMARKER_TASK)),
            num_faces=1,
            min_face_detection_confidence=0.35,
            min_face_presence_confidence=0.35,
        )
        _face_landmarker = mp_vision.FaceLandmarker.create_from_options(options)
    return _face_landmarker


def crop_face_region(rgb_frame: np.ndarray) -> np.ndarray:
    """Crop tightly around the detected face (with margin) or return full frame if no face."""
    landmarker = get_face_landmarker()
    if landmarker is not None:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_frame))
        res = landmarker.detect(mp_img)
        if res.face_landmarks:
            h, w, _ = rgb_frame.shape
            xs = [lm.x * w for lm in res.face_landmarks[0]]
            ys = [lm.y * h for lm in res.face_landmarks[0]]
            x1, x2 = min(xs), max(xs)
            y1, y2 = min(ys), max(ys)
            bw, bh = x2 - x1, y2 - y1
            pad_x, pad_y = bw * 0.25, bh * 0.25
            cx1 = max(0, int(x1 - pad_x))
            cy1 = max(0, int(y1 - pad_y))
            cx2 = min(w, int(x2 + pad_x))
            cy2 = min(h, int(y2 + pad_y))
            if cx2 - cx1 >= 32 and cy2 - cy1 >= 32:
                return cv2.resize(rgb_frame[cy1:cy2, cx1:cx2], (IMAGE_SIZE, IMAGE_SIZE))
    return cv2.resize(rgb_frame, (IMAGE_SIZE, IMAGE_SIZE))


def extract_video_frames(
    source: Path | str | bytes,
    num_frames: int = NUM_FRAMES,
    suffix: str = ".mp4",
) -> List[np.ndarray]:
    """Read a video file or bytes via OpenCV and sample evenly spaced 224x224 RGB face frames."""
    temp_path: Optional[str] = None
    if isinstance(source, (bytes, bytearray)):
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(bytes(source))
            temp_path = tmp.name
        video_path = temp_path
    else:
        video_path = str(source)

    frames: List[np.ndarray] = []
    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            raise ValueError("Unable to open video stream.")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0:
            indices = np.linspace(0, max(0, total_frames - 1), num_frames, dtype=int)
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, bgr = cap.read()
                if ok and bgr is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    frames.append(crop_face_region(rgb))
        else:
            raw_frames: List[np.ndarray] = []
            while len(raw_frames) < 240:
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                raw_frames.append(rgb)
            if raw_frames:
                indices = np.linspace(0, len(raw_frames) - 1, num_frames, dtype=int)
                frames = [crop_face_region(raw_frames[int(i)]) for i in indices]
    finally:
        cap.release()
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

    if not frames:
        raise ValueError("Video contains no readable frames.")

    while len(frames) < num_frames:
        frames.append(frames[-1])
    return frames[:num_frames]


def analyze_frame_5_params(frame_rgb_uint8: np.ndarray) -> np.ndarray:
    """Compute 15 spatial features across Pixel, MediaPipe Landmarks, Canny Edges, FFT, and HSV."""
    gray_u8 = cv2.cvtColor(frame_rgb_uint8, cv2.COLOR_RGB2GRAY)
    gray = gray_u8.astype(np.float32) / 255.0

    # 1. Pixel-Level Analysis
    pixel_mean = float(np.mean(gray))
    pixel_std = float(np.std(gray))
    lap_std = float(np.std(cv2.Laplacian(gray, cv2.CV_32F)))

    # 2. Facial Landmark Analysis (MediaPipe FaceLandmarker)
    face_detected = 0.0
    symmetry_score = 0.5
    eye_ratio = 0.25
    mouth_ratio = 0.20
    z_spread = 0.05

    landmarker = get_face_landmarker()
    if landmarker is not None:
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame_rgb_uint8))
        res = landmarker.detect(mp_img)
        if res.face_landmarks:
            lms = res.face_landmarks[0]
            face_detected = 1.0
            nose_x = lms[1].x
            left_dx = abs(nose_x - lms[33].x)
            right_dx = abs(lms[263].x - nose_x)
            symmetry_score = float(1.0 - min(1.0, abs(left_dx - right_dx) / (left_dx + right_dx + 1e-6)))

            eye_w = abs(lms[133].x - lms[33].x) + 1e-6
            eye_h = abs(lms[145].y - lms[159].y)
            eye_ratio = float(min(1.5, eye_h / eye_w))

            mouth_w = abs(lms[291].x - lms[61].x) + 1e-6
            mouth_h = abs(lms[14].y - lms[13].y)
            mouth_ratio = float(min(1.5, mouth_h / mouth_w))

            z_spread = float(np.std([lm.z for lm in lms]))

    # 3. Edge & Boundary Analysis (Canny)
    edges = cv2.Canny(gray_u8, 80, 160)
    edge_density = float(np.mean(edges > 0))
    border_mask = np.zeros_like(edges, dtype=bool)
    border_mask[:28, :] = True
    border_mask[-28:, :] = True
    border_mask[:, :28] = True
    border_mask[:, -28:] = True
    border_edges = float(np.mean(edges[border_mask] > 0))
    center_edges = float(np.mean(edges[~border_mask] > 0))
    border_edge_ratio = float(min(3.0, border_edges / (center_edges + 1e-4)))

    # 4. Frequency Analysis (2D FFT)
    centered = gray - pixel_mean
    f_shift = np.fft.fftshift(np.fft.fft2(centered))
    mag = np.log1p(np.abs(f_shift))
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    high_mask = ((yy - cy) ** 2 + (xx - cx) ** 2) > (28 ** 2)
    fft_high_ratio = float(np.sum(mag[high_mask]) / (np.sum(mag) + 1e-6))
    fft_mean_mag = float(np.mean(mag) / 10.0)

    # 5. Color & Lighting Analysis (HSV)
    hsv = cv2.cvtColor(frame_rgb_uint8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hue_mean = float(np.mean(hsv[:, :, 0]) / 180.0)
    sat_mean = float(np.mean(hsv[:, :, 1]) / 255.0)
    val_std = float(np.std(hsv[:, :, 2]) / 255.0)

    return np.array(
        [
            pixel_mean,
            pixel_std,
            lap_std,
            face_detected,
            symmetry_score,
            eye_ratio,
            mouth_ratio,
            z_spread,
            edge_density,
            border_edge_ratio,
            fft_high_ratio,
            fft_mean_mag,
            hue_mean,
            sat_mean,
            val_std,
        ],
        dtype=np.float32,
    )


def extract_video_sequence_features(
    frames_rgb: List[np.ndarray],
    device: Optional[torch.device] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract (T, 1295) per-frame [EfficientNet-B0 + 5 Spatial Analyses] features and summary stats."""
    backbone, target_device = get_cnn_backbone(device)

    # Normalize RGB frames [0, 1] then ImageNet normalization for EfficientNet-B0
    rgb_float = np.stack(frames_rgb, axis=0).astype(np.float32) / 255.0
    tensor = torch.from_numpy(rgb_float).permute(0, 3, 1, 2)
    tensor = (tensor - _IMAGENET_MEAN) / _IMAGENET_STD
    tensor = tensor.to(target_device)

    with torch.no_grad():
        cnn_feats = backbone(tensor).cpu().numpy().astype(np.float32)

    spatial_feats = np.stack([analyze_frame_5_params(f) for f in frames_rgb], axis=0)
    seq_feats = np.concatenate([cnn_feats, spatial_feats], axis=1)

    mean_spatial = np.mean(spatial_feats, axis=0)
    summary = {
        "frames_analyzed": len(frames_rgb),
        "faces_detected_pct": round(float(mean_spatial[3]) * 100.0, 1),
        "face_symmetry_pct": round(float(mean_spatial[4]) * 100.0, 1),
        "pixel_artifact_score": round(float(mean_spatial[2]), 4),
        "canny_edge_density_pct": round(float(mean_spatial[8]) * 100.0, 2),
        "fft_high_freq_pct": round(float(mean_spatial[10]) * 100.0, 2),
        "hsv_lighting_contrast": round(float(mean_spatial[14]), 3),
    }
    return seq_feats, summary


def encode_preview_frame_data_url(frame_rgb_uint8: np.ndarray) -> str:
    """Encode a sampled RGB frame as a base64 JPEG data URL for UI display."""
    bgr = cv2.cvtColor(frame_rgb_uint8, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class VideoDeepfakeClassifier(nn.Module):
    """Temporal GRU + ANN classifier over [frame, frame-delta] EfficientNet-B0 + 5-analysis features."""

    def __init__(self, input_dim: int = FRAME_FEAT_DIM, hidden_dim: int = 48) -> None:
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(1, 1, input_dim * 2))
        self.register_buffer("feat_std", torch.ones(1, 1, input_dim * 2))
        self.proj = nn.Sequential(
            nn.Linear(input_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(hidden_dim, 1),
        )

    def set_norm_stats(self, x_train: np.ndarray) -> None:
        """Compute and store per-feature mean/std from training sequences."""
        deltas = np.zeros_like(x_train)
        deltas[:, 1:, :] = x_train[:, 1:, :] - x_train[:, :-1, :]
        xa = np.concatenate([x_train, deltas], axis=-1)
        mean = xa.mean(axis=(0, 1), keepdims=True).astype(np.float32)
        std = (xa.std(axis=(0, 1), keepdims=True) + 1e-6).astype(np.float32)
        self.feat_mean.copy_(torch.from_numpy(mean))
        self.feat_std.copy_(torch.from_numpy(std))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        deltas = torch.zeros_like(x)
        deltas[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]
        xa = (torch.cat([x, deltas], dim=-1) - self.feat_mean) / self.feat_std
        x_proj = self.proj(xa)
        _, h_n = self.gru(x_proj)
        return self.head(h_n[-1])


def load_video_model(
    weights_path: Path | str = DEFAULT_VIDEO_MODEL_PATH,
    device: Optional[torch.device] = None,
) -> Tuple[VideoDeepfakeClassifier, torch.device]:
    """Load trained VideoDeepfakeClassifier weights onto the target device."""
    target_device = device or get_device()
    model = VideoDeepfakeClassifier().to(target_device)
    state_dict = torch.load(weights_path, map_location=target_device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, target_device


def predict_video_source(
    model: VideoDeepfakeClassifier,
    source: Path | str | bytes,
    device: torch.device,
    filename: str = "video.mp4",
    include_frame_preview: bool = True,
) -> Dict[str, object]:
    """Run frame extraction, 5 spatial analyses, EfficientNet-B0, and GRU classification."""
    suffix = Path(filename).suffix or ".mp4"
    frames = extract_video_frames(source, num_frames=NUM_FRAMES, suffix=suffix)
    seq_feats, stats = extract_video_sequence_features(frames, device=device)

    tensor = torch.from_numpy(seq_feats).unsqueeze(0).to(device)
    with torch.no_grad():
        logit = model(tensor)
        real_prob = torch.sigmoid(logit).item()

    fake_prob = 1.0 - real_prob
    is_real = real_prob >= 0.5
    result: Dict[str, object] = {
        "media_type": "video",
        "prediction": "ORIGINAL (REAL)" if is_real else "FAKE / MANIPULATED",
        "is_real": is_real,
        "real_probability": round(real_prob * 100, 2),
        "fake_probability": round(fake_prob * 100, 2),
        "confidence": round((real_prob if is_real else fake_prob) * 100, 2),
        "video_stats": stats,
    }
    if include_frame_preview:
        mid_frame = frames[len(frames) // 2]
        result["frame_preview_data_url"] = encode_preview_frame_data_url(mid_frame)
    return result
