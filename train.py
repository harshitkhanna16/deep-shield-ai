import argparse
import random
import time
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets

from model import DEFAULT_MODEL_PATH, DeepfakeCNN, get_device, get_transforms

DEFAULT_TRAIN_DIR = Path(__file__).resolve().parent / "Dataset" / "train"
DEFAULT_TEST_DIR = Path(__file__).resolve().parent / "Dataset" / "test"


def stratified_sample_indices(
    targets: List[int],
    max_samples: Optional[int],
    seed: int = 42,
) -> List[int]:
    """Return all indices or a class-balanced random subset of indices."""
    all_indices = list(range(len(targets)))
    if max_samples is None or max_samples >= len(all_indices):
        return all_indices

    rng = random.Random(seed)
    by_class: dict[int, List[int]] = {}
    for idx, label in enumerate(targets):
        by_class.setdefault(label, []).append(idx)

    per_class = max(1, max_samples // len(by_class))
    sampled: List[int] = []
    for label in sorted(by_class):
        pool = by_class[label]
        k = min(per_class, len(pool))
        sampled.extend(rng.sample(pool, k))
    return sampled


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """Compute average loss and accuracy percentage on a DataLoader."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            labels_f = labels.float().to(device).unsqueeze(1)
            outputs = model(images)
            loss = criterion(outputs, labels_f)
            total_loss += loss.item()

            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5).float()
            correct += (preds == labels_f).sum().item()
            total += labels_f.size(0)

    avg_loss = total_loss / max(1, len(loader))
    accuracy = 100.0 * correct / max(1, total)
    return avg_loss, accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DeepfakeCNN on Dataset/train and Dataset/test.")
    parser.add_argument("--train-dir", default=str(DEFAULT_TRAIN_DIR))
    parser.add_argument("--test-dir", default=str(DEFAULT_TEST_DIR))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--val-split", type=float, default=0.10)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--output", default=str(DEFAULT_MODEL_PATH))
    args = parser.parse_args()

    torch.manual_seed(42)
    device = get_device()
    print(f"Using device: {device}")

    train_full = datasets.ImageFolder(args.train_dir, transform=get_transforms(train=True))
    val_full = datasets.ImageFolder(args.train_dir, transform=get_transforms(train=False))
    test_full = datasets.ImageFolder(args.test_dir, transform=get_transforms(train=False))

    expected_classes = {"FAKE": 0, "REAL": 1}
    assert train_full.class_to_idx == expected_classes, f"Unexpected train classes: {train_full.class_to_idx}"
    assert test_full.class_to_idx == expected_classes, f"Unexpected test classes: {test_full.class_to_idx}"
    print("Classes:", train_full.class_to_idx)

    selected_train_indices = stratified_sample_indices(train_full.targets, args.max_train_samples)
    selected_train_labels = [train_full.targets[i] for i in selected_train_indices]

    train_indices, val_indices = train_test_split(
        selected_train_indices,
        test_size=args.val_split,
        random_state=42,
        stratify=selected_train_labels,
    )
    test_indices = stratified_sample_indices(test_full.targets, args.max_test_samples)

    train_data = Subset(train_full, train_indices)
    val_data = Subset(val_full, val_indices)
    test_data = Subset(test_full, test_indices)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False, num_workers=0)

    print(f"Training images:   {len(train_data)}")
    print(f"Validation images: {len(val_data)}")
    print(f"Testing images:    {len(test_data)}")

    model = DeepfakeCNN().to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val_accuracy = -1.0
    output_path = Path(args.output)

    for epoch in range(args.epochs):
        t0 = time.time()
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels_f = labels.float().to(device).unsqueeze(1)

            outputs = model(images)
            loss = criterion(outputs, labels_f)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            probs = torch.sigmoid(outputs)
            preds = (probs >= 0.5).float()
            correct += (preds == labels_f).sum().item()
            total += labels_f.size(0)

        train_loss = total_loss / max(1, len(train_loader))
        train_acc = 100.0 * correct / max(1, total)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        elapsed = time.time() - t0

        print(
            f"Epoch [{epoch + 1}/{args.epochs}] ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%",
            flush=True,
        )

        if val_acc > best_val_accuracy:
            best_val_accuracy = val_acc
            torch.save(model.state_dict(), output_path)
            print(f"  -> Saved best model to {output_path} (Val Acc: {val_acc:.2f}%)", flush=True)

    best_state = torch.load(output_path, map_location=device, weights_only=True)
    model.load_state_dict(best_state)
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"\nFINAL TEST LOSS: {test_loss:.4f} | FINAL TEST ACCURACY: {test_acc:.2f}%")


if __name__ == "__main__":
    main()
