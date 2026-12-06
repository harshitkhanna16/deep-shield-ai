import io
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from PIL import Image, UnidentifiedImageError

from audio_model import (
    DEFAULT_AUDIO_MODEL_PATH,
    AudioDeepfakeCNN,
    load_audio_model,
    predict_audio_bytes,
)
from model import DEFAULT_MODEL_PATH, DeepfakeCNN, load_model, predict_pil_image
from video_model import (
    DEFAULT_VIDEO_MODEL_PATH,
    VideoDeepfakeClassifier,
    load_video_model,
    predict_video_source,
)

BASE_DIR = Path(__file__).resolve().parent
INDEX_HTML = BASE_DIR / "static" / "index.html"

app = FastAPI(title="DeepShield AI - Multimodal Deepfake Detector")

_image_model: Optional[DeepfakeCNN] = None
_image_device = None
_audio_model: Optional[AudioDeepfakeCNN] = None
_audio_device = None
_video_model: Optional[VideoDeepfakeClassifier] = None
_video_device = None


def get_loaded_image_model():
    """Load the trained image CNN weights once and reuse across requests."""
    global _image_model, _image_device
    if _image_model is None:
        if not DEFAULT_MODEL_PATH.is_file():
            raise HTTPException(
                status_code=503,
                detail="Trained image model (best_deepfake_model.pth) not found. Run train.py first.",
            )
        _image_model, _image_device = load_model(DEFAULT_MODEL_PATH)
    return _image_model, _image_device


def get_loaded_audio_model():
    """Load the trained audio CNN weights once and reuse across requests."""
    global _audio_model, _audio_device
    if _audio_model is None:
        if not DEFAULT_AUDIO_MODEL_PATH.is_file():
            raise HTTPException(
                status_code=503,
                detail="Trained audio model (best_audio_deepfake_model.pth) not found. Run train_audio.py first.",
            )
        _audio_model, _audio_device = load_audio_model(DEFAULT_AUDIO_MODEL_PATH)
    return _audio_model, _audio_device


def get_loaded_video_model():
    """Load the trained video CNN+GRU weights once and reuse across requests."""
    global _video_model, _video_device
    if _video_model is None:
        if not DEFAULT_VIDEO_MODEL_PATH.is_file():
            raise HTTPException(
                status_code=503,
                detail="Trained video model (best_video_deepfake_model.pth) not found. Run train_video.py first.",
            )
        _video_model, _video_device = load_video_model(DEFAULT_VIDEO_MODEL_PATH)
    return _video_model, _video_device


@app.get("/")
def index() -> FileResponse:
    return FileResponse(INDEX_HTML)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "image_model_ready": DEFAULT_MODEL_PATH.is_file(),
        "audio_model_ready": DEFAULT_AUDIO_MODEL_PATH.is_file(),
        "video_model_ready": DEFAULT_VIDEO_MODEL_PATH.is_file(),
    }


@app.post("/predict")
async def predict_image(file: UploadFile = File(...)) -> dict:
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")

    try:
        image = Image.open(io.BytesIO(contents))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="Invalid image file.") from exc

    model, device = get_loaded_image_model()
    result = predict_pil_image(model, image, device)
    result["media_type"] = "image"
    return result


@app.post("/predict/audio")
async def predict_audio(file: UploadFile = File(...)) -> dict:
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty.")

    model, device = get_loaded_audio_model()
    try:
        return predict_audio_bytes(
            model,
            contents,
            device,
            filename=file.filename or "audio.wav",
            include_spectrogram=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode audio file: {exc}") from exc


@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)) -> dict:
    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    model, device = get_loaded_video_model()
    try:
        return predict_video_source(
            model,
            contents,
            device,
            filename=file.filename or "video.mp4",
            include_frame_preview=True,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode video file: {exc}") from exc
