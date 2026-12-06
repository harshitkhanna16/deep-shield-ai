import argparse
import os
import re
import time
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from model import get_device
from video_model import (
    DEFAULT_VIDEO_MODEL_PATH,
    NUM_FRAMES,
    VIDEO_CACHE_DIR,
    VideoDeepfakeClassifier,
    extract_video_frames,
    extract_video_sequence_features,
)

DEFAULT_VIDEO_DATA_DIR = VIDEO_CACHE_DIR / "ffpp_c23"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".webm", ".mkv"}


def collect_video_paths(data_dir: Path, max_per_class: Optional[int] = None) -> List[Tuple[Path, float]]:
    """Collect (path, label) pairs from data_dir/REAL (1.0) and data_dir/FAKE (0.0)."""
    real_dir = data_dir / "REAL"
    fake_dir = data_dir / "FAKE"
    if not real_dir.is_dir() or not fake_dir.is_dir():
        raise FileNotFoundError(
            f"Expected REAL and FAKE folders inside {data_dir}. "
            "Run the FaceForensics++ download step or pass --data-dir."
        )

    real_paths = sorted(p for p in real_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    fake_paths = sorted(p for p in fake_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS)
    if max_per_class is not None:
        real_paths = real_paths[:max_per_class]
        fake_paths = fake_paths[:max_per_class]

    samples: List[Tuple[Path, float]] = [(p, 1.0) for p in real_paths] + [(p, 0.0) for p in fake_paths]
    return samples


def extract_source_group(path: Path) -> str:
    """Extract primary source video ID (e.g. '000' from '000.mp4' or 'Deepfakes_000_003.mp4')."""
    match = re.search(r"(\d{3})(?:_\d{3})?\.mp4$", path.name)
    return match.group(1) if match else path.stem


def build_or_load_feature_cache(
    data_dir: Path,
    cache_dir: Path,
    device: torch.device,
    max_per_class: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract per-frame [EfficientNet-B0 + 5-analysis] face sequences and cache to .npz."""
    samples = collect_video_paths(data_dir, max_per_class=max_per_class)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"ffpp_facecrop_features_{len(samples)}.npz"

    if cache_file.is_file():
        print(f"Loading cached video features from {cache_file} ...")
        data = np.load(cache_file)
        return data["X"], data["y"], data["groups"]

    print(f"Extracting {NUM_FRAMES}-frame face-cropped CNN + 5-analysis features for {len(samples)} videos...")
    seqs: List[np.ndarray] = []
    labels: List[float] = []
    groups: List[str] = []
    skipped = 0
    t0 = time.time()

    for idx, (video_path, label) in enumerate(samples):
        try:
            frames = extract_video_frames(video_path, num_frames=NUM_FRAMES)
            seq_feats, _ = extract_video_sequence_features(frames, device=device)
            seqs.append(seq_feats)
            labels.append(label)
            groups.append(extract_source_group(video_path))
        except Exception as exc:
            skipped += 1
            if skipped <= 5:
                print(f"Skipping {video_path.name}: {exc}")

        if (idx + 1) % 25 == 0 or (idx + 1) == len(samples):
            print(
                f"Processed {idx + 1}/{len(samples)} videos in {time.time() - t0:.1f}s "
                f"(kept={len(seqs)}, skipped={skipped})",
                flush=True,
            )

    X = np.stack(seqs, axis=0).astype(np.float32)
    y = np.array(labels, dtype=np.float32)
    groups_arr = np.array(groups)
    np.savez_compressed(cache_file, X=X, y=y, groups=groups_arr)
    print(f"Saved feature cache to {cache_file} -> shape {X.shape}")
    return X, y, groups_arr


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
    parser = argparse.ArgumentParser(description="Train VideoDeepfakeClassifier (EfficientNet-B0 + 5 analyses + GRU).")
    parser.add_argument("--data-dir", default=str(DEFAULT_VIDEO_DATA_DIR))
    parser.add_argument("--cache-dir", default=str(VIDEO_CACHE_DIR))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=0.0005)
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--output", default=str(DEFAULT_VIDEO_MODEL_PATH))
    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)
    device = get_device()
    print(f"Using device: {device}")

    X, y, groups = build_or_load_feature_cache(
        Path(args.data_dir),
        Path(args.cache_dir),
        device=device,
        max_per_class=args.max_per_class,
    )
    print(f"Dataset ready: {len(y)} videos (Original=1: {int(np.sum(y == 1.0))}, Fake=0: {int(np.sum(y == 0.0))})")

    gss_outer = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, temp_idx = next(gss_outer.split(X, y, groups))
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_rel, test_rel = next(gss_inner.split(X[temp_idx], y[temp_idx], groups[temp_idx]))
    val_idx, test_idx = temp_idx[val_rel], temp_idx[test_rel]

    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]
    X_test, y_test = X[test_idx], y[test_idx]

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

    model = VideoDeepfakeClassifier().to(device)
    model.set_norm_stats(X_train)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-2)

    best_val_acc = -1.0
    best_val_loss = float("inf")
    output_path = Path(args.output)

    for epoch in range(args.epochs):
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

        if (epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == args.epochs:
            print(
                f"Epoch [{epoch + 1}/{args.epochs}] | "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%",
                flush=True,
            )

        if val_acc > best_val_acc or (val_acc == best_val_acc and val_loss < best_val_loss):
            best_val_acc = val_acc
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_path)

    best_state = torch.load(output_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state)
    test_loss, test_acc, y_true, y_pred = evaluate(model, test_loader, criterion, device)

    print(f"\nBest Val Acc: {best_val_acc:.2f}% -> Saved to {output_path}")
    print(f"FINAL VIDEO TEST LOSS: {test_loss:.4f} | FINAL VIDEO TEST ACCURACY: {test_acc:.2f}%")
    print("\nClassification Report (0=FAKE, 1=ORIGINAL):")
    print(classification_report(y_true, y_pred, target_names=["FAKE (0)", "ORIGINAL (1)"]))
    print("Confusion Matrix:")
    print(confusion_matrix(y_true, y_pred))


if __name__ == "__main__":
    main()
