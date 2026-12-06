# DeepShield AI — Multimodal Deepfake Detection System

**DeepShield AI** is a multimodal deepfake detection platform built with **PyTorch**, **FastAPI**, **OpenCV**, **MediaPipe**, and **Librosa**. It detects AI-generated and manipulated media across **Images**, **Audio**, and **Video** through a unified web interface and standalone CLI tools.

---

## Key Features

- **Image Deepfake Detection (`DeepfakeCNN`)**
  - Preprocesses images to `224 × 224 × 3` RGB and normalizes pixel values.
  - 4-block Convolutional Neural Network (`32 → 64 → 128 → 128` filters) with `Flatten` + `Dense(256)` + `Dropout(0.5)` binary classification (`ORIGINAL (REAL)` vs `FAKE / AI-GENERATED`).
- **Audio Deepfake Detection (`AudioDeepfakeCNN`)**
  - Converts `.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`, and `.webm` files to normalized `16,000 Hz` mono waveforms.
  - Extracts STFT Mel-Spectrograms (`128 × 128`, `n_fft=1024`, `hop_length=256`, `n_mels=128`) and renders a Matplotlib spectrogram visualization for the web UI.
  - Classifies spectrograms with a 3-block CNN (`32 → 64 → 128` filters) and reports duration, spectral centroid, spectral bandwidth, and pause ratio.
  - Includes `DFBench/DFBench_Speech25` batch inference and CSV submission export via `predict_audio.py --dfbench`.
- **Video Deepfake Detection (`VideoDeepfakeClassifier`)**
  - Samples 8 evenly spaced frames with OpenCV (`cv2.VideoCapture`) and crops detected faces via MediaPipe `FaceLandmarker` to `224 × 224` RGB.
  - Runs **5 spatial analyses** per frame:
    1. **Pixel-Level Analysis**: Intensity statistics and Laplacian residual noise.
    2. **Facial Landmark Analysis**: MediaPipe 478-point symmetry, eye/mouth ratios, and 3D depth spread.
    3. **Edge & Boundary Analysis**: OpenCV Canny edge density and border-to-center ratio.
    4. **Frequency Analysis (FFT)**: NumPy 2D FFT high-frequency energy ratio and log magnitude.
    5. **Color & Lighting Analysis**: OpenCV HSV color distribution and illumination contrast.
  - Fuses `EfficientNet-B0` (`1280`-dim) embeddings with the 15-dim forensic feature vector, computes frame-to-frame temporal deltas, and classifies temporal inconsistencies using a **GRU** + linear output head.
- **Unified Web App (`app.py` + `static/index.html`)**
  - Minimal, single-page FastAPI UI supporting **Upload Image**, **Upload Audio**, and **Upload Video** (plus drag-and-drop), media previews, confidence bars, audio spectrograms, and video frame diagnostics.

---

## Project Structure

```text
DeepShield-AI/
├── app.py                          # FastAPI backend (/, /health, /predict, /predict/audio, /predict/video)
├── static/
│   └── index.html                  # Multimodal web frontend (Image, Audio, Video upload)
├── model.py                        # Image CNN architecture, preprocessing & inference helpers
├── train.py                        # Image CNN training & evaluation script
├── predict.py                      # Image CLI inference
├── audio_model.py                  # Audio 16kHz preprocessing, STFT spectrogram & AudioDeepfakeCNN
├── train_audio.py                  # Audio CNN training & evaluation script
├── predict_audio.py                # Audio CLI & DFBench_Speech25 inference
├── video_model.py                  # Video frame sampling, 5 spatial analyses, EfficientNet-B0 + GRU
├── train_video.py                  # Video CNN+GRU training & evaluation script
├── predict_video.py                # Video CLI inference
├── best_deepfake_model.pth         # Trained Image CNN weights
├── best_audio_deepfake_model.pth   # Trained Audio CNN weights
├── best_video_deepfake_model.pth   # Trained Video CNN+GRU weights
└── requirements.txt                # Python dependencies
```

---

## Installation

```bash
git clone https://github.com/harshitkhanna16/DeepShield-AI.git
cd DeepShield-AI

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(Optional for MediaPipe face landmarking in video mode: download the official `face_landmarker.task` bundle into `video_cache/face_landmarker.task`.)*

---

## Running the Web App

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser and upload an **Image**, **Audio**, or **Video** file.

### API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the multimodal web UI |
| `GET` | `/health` | Returns server status and loaded model availability |
| `POST` | `/predict` | Image deepfake prediction (`multipart/form-data` `file`) |
| `POST` | `/predict/audio` | Audio deepfake prediction + base64 spectrogram PNG |
| `POST` | `/predict/video` | Video deepfake prediction + sampled frame preview & 5-analysis stats |

---

## CLI Usage

```bash
# Image inference
python predict.py path/to/image.jpg

# Audio inference
python predict_audio.py path/to/audio.wav

# Audio batch inference on DFBench/DFBench_Speech25
python predict_audio.py --dfbench --limit 20 --output-csv dfbench_predictions.csv

# Video inference
python predict_video.py path/to/video.mp4
```

---

## Training & Benchmarks

| Modality | Model | Dataset Used | Evaluation Result |
| :--- | :--- | :--- | :--- |
| **Image** | 4-Block `DeepfakeCNN` | `Dataset/train` & `Dataset/test` (subset: 1,440 train / 160 val / 600 test) | **76.00%** test accuracy (`73.12%` val) |
| **Audio** | 3-Block `AudioDeepfakeCNN` (STFT Mel-Spectrogram) | `garystafford/deepfake-audio-detection` (1,492 train / 187 val / 187 test) | **95.72%** test accuracy (`94.12%` val) |
| **Video** | `EfficientNet-B0` + 5 Spatial Analyses + `GRU` | FaceForensics++ c23 (200 clips, identity-grouped 160 train / 20 val / 20 test) | **65.00%** val / **45.00%** unseen-identity test |

### Retraining

```bash
# Train Image CNN on full Dataset/train and evaluate on Dataset/test
python train.py --epochs 10 --batch-size 64

# Train Audio CNN
python train_audio.py --epochs 15 --batch-size 32

# Train Video CNN+GRU (expects REAL/ and FAKE/ folders in video_cache/ffpp_c23 or --data-dir)
python train_video.py --epochs 15 --batch-size 16
```
