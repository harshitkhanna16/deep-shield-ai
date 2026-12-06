import argparse
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from datasets import Audio, load_dataset
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

from audio_model import (
    DEFAULT_AUDIO_MODEL_PATH,
    AudioDeepfakeCNN,
    extract_spectrogram_and_stats,
    load_audio_mono_16k,
)
from model import get_device

DEFAULT_LABELLED_DATASET = "garystafford/deepfake-audio-detection"
DEFAULT_CACHE_DIR = Path(__file__).resolve().parent / "audio_cache"


def resolve_real_fake_target(row: dict, label_names: Optional[List[str]]) -> float:
    """Map dataset label to Original=1.0, Fake=0.0."""
    raw_label = row.get("label", row.get("key"))
    if raw_label is None:
        raise ValueError(
            "Dataset has no 'label' or 'key' column. "
            "Note: DFBench/DFBench_Speech25 is an unlabelled challenge dataset; "
            f"use a labelled dataset such as '{DEFAULT_LABELLED_DATASET}' for training."
        )

    if isinstance(raw_label, int) and label_names:
        name = label_names[raw_label].strip().lower()
    else:
        name = str(raw_label).strip().lower()

    if name in {"real", "original", "bonafide", "genuine", "1"}:
        return 1.0
    if name in {"fake", "spoof", "ai", "synthetic", "0"}:
        return 0.0
    raise ValueError(f"Unrecognized audio label value: {raw_label!r} ({name!r})")


def load_spectrogram_dataset(
    dataset_name: str,
    cache_dir: Path,
    max_samples: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load audio dataset, convert to 16 kHz mono STFT Mel spectrograms, and return (X, y)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_name = dataset_name.replace("/", "__")
    npz_cache = cache_dir / f"{safe_name}_specs_{max_samples or 'all'}.npz"

    if npz_cache.is_file():
        print(f"Loading cached spectrograms from {npz_cache} ...")
        data = np.load(npz_cache)
        return data["X"], data["y"]

    print(f"Loading dataset '{dataset_name}' ...")
    ds = load_dataset(dataset_name, split="train", cache_dir=str(cache_dir))
    if "label" not in ds.column_names and "key" not in ds.column_names:
        raise ValueError(
            f"Dataset '{dataset_name}' only has columns {ds.column_names} and contains no ground-truth labels. "
            f"Train with '{DEFAULT_LABELLED_DATASET}' instead, and use predict_audio.py --dfbench for DFBench inference."
        )

    ds = ds.cast_column("audio", Audio(decode=False))
    label_feat = ds.features.get("label") or ds.features.get("key")
    label_names = getattr(label_feat, "names", None)

    if max_samples is not None and max_samples < len(ds):
        ds = ds.shuffle(seed=42).select(range(max_samples))

    specs: List[np.ndarray] = []
    labels: List[float] = []
    skipped = 0

    t0 = time.time()
    for idx, row in enumerate(ds):
        try:
            audio_info = row["audio"]
            raw_bytes = audio_info.get("bytes")
            suffix = Path(audio_info.get("path") or "clip.wav").suffix or ".wav"
            if raw_bytes is not None:
                y_wave = load_audio_mono_16k(raw_bytes, suffix=suffix)
            elif audio_info.get("path"):
                y_wave = load_audio_mono_16k(audio_info["path"], suffix=suffix)
            else:
                skipped += 1
                continue

            mel_norm, _ = extract_spectrogram_and_stats(y_wave)
            target = resolve_real_fake_target(row, label_names)
            specs.append(mel_norm)
            labels.append(target)
        except Exception as exc:
            skipped += 1
            if skipped <= 5:
                print(f"Skipping sample {idx}: {exc}")

        if (idx + 1) % 250 == 0 or (idx + 1) == len(ds):
            print(
                f"Processed {idx + 1}/{len(ds)} clips in {time.time() - t0:.1f}s "
                f"(kept={len(specs)}, skipped={skipped})",
                flush=True,
            )

    X = np.array(specs, dtype=np.float32)[:, np.newaxis, :, :]
    y = np.array(labels, dtype=np.float32)

    np.savez_compressed(npz_cache, X=X, y=y)
    print(f"Saved spectrogram cache to {npz_cache} -> shape {X.shape}")
    return X, y


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Evaluate loss, accuracy, true labels, and predicted binary labels."""
    model.eval()
    total_loss = 0.0
    all_targets: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb_col = yb.to(device).unsqueeze(1)
            logits = model(xb)
            loss = criterion(logits, yb_col)
            total_loss += loss.item()

            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).long().cpu().numpy().ravel()
            all_preds.append(preds)
            all_targets.append(yb.long().numpy().ravel())

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    avg_loss = total_loss / max(1, len(loader))
    accuracy = 100.0 * float(np.mean(y_true == y_pred))
    return avg_loss, accuracy, y_true, y_pred


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AudioDeepfakeCNN on labelled speech dataset.")
    parser.add_argument("--dataset", default=DEFAULT_LABELLED_DATASET)
    parser.add_argument("--cache-dir", default=str(DEFAULT_CACHE_DIR))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", default=str(DEFAULT_AUDIO_MODEL_PATH))
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = get_device()
    print(f"Using device: {device}")

    X, y = load_spectrogram_dataset(args.dataset, Path(args.cache_dir), args.max_samples)
    real_count = int(np.sum(y == 1.0))
    fake_count = int(np.sum(y == 0.0))
    print(f"Dataset ready: {len(y)} clips (Original/Real=1: {real_count}, Fake=0: {fake_count})")

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=args.batch_size,
        shuffle=True,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
        batch_size=args.batch_size,
        shuffle=False,
    )
    test_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_test), torch.from_numpy(y_test)),
        batch_size=args.batch_size,
        shuffle=False,
    )

    print(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    model = AudioDeepfakeCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    output_path = Path(args.output)

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb_col = yb.to(device).unsqueeze(1)
            logits = model(xb)
            loss = criterion(logits, yb_col)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += (preds == yb_col).sum().item()
            total += yb_col.size(0)

        train_loss = total_loss / max(1, len(train_loader))
        train_acc = 100.0 * correct / max(1, total)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] ({time.time() - t0:.1f}s) | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%",
            flush=True,
        )

        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_path)
            print(f"  -> Saved best audio model to {output_path} (Val Acc: {val_acc:.2f}%)", flush=True)

    best_state = torch.load(output_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state)
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)

    print(f"\nFINAL AUDIO TEST LOSS: {test_loss:.4f} | FINAL AUDIO TEST ACCURACY: {test_acc:.2f}%")
    print("\nClassification Report (0=FAKE, 1=ORIGINAL):")
    print(classification_report(y_true, y_pred, target_names=["FAKE (0)", "ORIGINAL (1)"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
