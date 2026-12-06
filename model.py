from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

IMAGE_SIZE = 224
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "best_deepfake_model.pth"


def get_device() -> torch.device:
    """Return the best available PyTorch compute device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_transforms(train: bool = False) -> transforms.Compose:
    """Build preprocessing transforms for 224x224 RGB images."""
    steps = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if train:
        steps.append(transforms.RandomHorizontalFlip())
    steps.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    return transforms.Compose(steps)


class DeepfakeCNN(nn.Module):
    """4-block CNN for binary deepfake image classification (0=FAKE, 1=REAL)."""

    def __init__(self) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(128 * 14 * 14, 256)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(256, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        return self.fc2(x)


def load_model(
    weights_path: Path | str = DEFAULT_MODEL_PATH,
    device: Optional[torch.device] = None,
) -> tuple[DeepfakeCNN, torch.device]:
    """Load trained DeepfakeCNN weights onto the target device."""
    target_device = device or get_device()
    model = DeepfakeCNN().to(target_device)
    state_dict = torch.load(weights_path, map_location=target_device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, target_device


def predict_pil_image(
    model: DeepfakeCNN,
    image: Image.Image,
    device: torch.device,
) -> Dict[str, object]:
    """Run deepfake prediction on an in-memory PIL image."""
    transform = get_transforms(train=False)
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        logit = model(tensor)
        real_prob = torch.sigmoid(logit).item()

    fake_prob = 1.0 - real_prob
    is_real = real_prob >= 0.5
    return {
        "prediction": "ORIGINAL (REAL)" if is_real else "FAKE / AI-GENERATED",
        "is_real": is_real,
        "real_probability": round(real_prob * 100, 2),
        "fake_probability": round(fake_prob * 100, 2),
        "confidence": round((real_prob if is_real else fake_prob) * 100, 2),
    }
