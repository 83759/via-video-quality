"""Simple CNN baseline for multi-label cervix defect classification."""

import os
from typing import Dict, List, Tuple

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Subset

from data import CervixQualityDataset, TARGET_NAMES


IMAGE_SIZE = (224, 224)
BATCH_SIZE = 64
NUM_EPOCHS = 5
LR = 1e-3


def preprocess(image: Image.Image) -> torch.Tensor:
    """Resize image to standard size and normalize pixels to [0, 1]."""
    image = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    pixels = np.array(image, dtype=np.float32, copy=True) / 255.0
    return torch.from_numpy(pixels).permute(2, 0, 1)


class SimpleCNN(nn.Module):
    """Classic CNN: Conv -> MaxPool -> Flatten -> Linear -> Dropout -> Linear."""

    def __init__(self, num_classes: int = len(TARGET_NAMES)):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


def split_cases(dataset: CervixQualityDataset, train_ratio: float = 0.8, seed: int = 42) -> Tuple[Subset, Subset]:
    """Split dataset by video case_id so frames from the same video stay together."""
    cases = sorted(list({s.case_id for s in dataset.samples}))
    rng = np.random.default_rng(seed)
    rng.shuffle(cases)

    cutoff = int(train_ratio * len(cases))
    train_cases = set(cases[:cutoff])

    train_indices = [i for i, s in enumerate(dataset.samples) if s.case_id in train_cases]
    val_indices = [i for i, s in enumerate(dataset.samples) if s.case_id not in train_cases]

    return Subset(dataset, train_indices), Subset(dataset, val_indices)


def train_epoch(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
) -> float:
    """Run one training epoch and return the average loss."""
    model.train()
    running_loss = 0.0

    for i, batch in enumerate(train_loader):
        images, targets = batch["image"].to(device), batch["target"].to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        if (i + 1) % 50 == 0 or (i + 1) == len(train_loader):
            print(f"  Batch {i + 1:04d}/{len(train_loader):04d} - Loss: {loss.item():.4f}")

    return running_loss / len(train_loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    criterion: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> Tuple[float, float, Dict[str, float]]:
    """Evaluate model on validation set. Returns val_loss, val_acc, per_defect_acc."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    per_defect_correct = np.zeros(len(TARGET_NAMES))
    per_defect_total = 0

    for batch in val_loader:
        images, targets = batch["image"].to(device), batch["target"].to(device)

        logits = model(images)
        loss = criterion(logits, targets)
        running_loss += loss.item() * images.size(0)

        preds = (torch.sigmoid(logits) >= 0.5).float()
        match = (preds == targets).float()

        correct += match.sum().item()
        total += targets.numel()
        per_defect_correct += match.sum(dim=0).cpu().numpy()
        per_defect_total += targets.size(0)

    val_loss = running_loss / len(val_loader.dataset)
    val_acc = correct / max(total, 1)

    per_defect_acc = {}
    for idx, defect in enumerate(TARGET_NAMES):
        per_defect_acc[defect] = per_defect_correct[idx] / max(per_defect_total, 1)

    return val_loss, val_acc, per_defect_acc


def run(dataset_config: dict, num_epochs: int = NUM_EPOCHS, lr: float = LR) -> Tuple[SimpleCNN, dict]:
    """Train the CNN model and return the trained model and training history."""
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    cpus = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 4))
    if device.type == "cuda":
        num_workers = min(cpus, 8)
    else:
        num_workers = min(max(cpus // 2, 2), 36)
        torch.set_num_threads(max(cpus - num_workers, 2))

    print(
        f"CPUs allocated: {cpus} | DataLoader workers: {num_workers} | "
        f"PyTorch threads: {torch.get_num_threads()}"
    )

    ann_file = dataset_config.get("annotations_file", "annotations_frames.csv")
    dataset = CervixQualityDataset(root=dataset_config["root"], annotations_file=ann_file, transform=preprocess)
    train_set, val_set = split_cases(dataset)
    print(f"Dataset loaded: {len(dataset)} frames -> Train: {len(train_set)} frames, Val: {len(val_set)} frames")

    # Compute smoothed pos_weight using square root of class imbalance ratio.
    # This prevents extreme gradient spikes while still boosting recall on rare defects.
    train_targets = dataset.targets[train_set.indices]
    nb_pos = train_targets.sum(dim=0).clamp(min=1)
    nb_neg = (train_targets.shape[0] - train_targets.sum(dim=0)).clamp(min=1)
    pos_weight = torch.sqrt(nb_neg / nb_pos).to(device)
    print("Smoothed class imbalance pos_weight per defect:")
    for name, w in zip(TARGET_NAMES, pos_weight.tolist()):
        print(f"  {name:<14}: {w:.1f}")

    is_cuda = (device.type == "cuda")
    loader_kwargs = {
        "batch_size": BATCH_SIZE,
        "num_workers": num_workers,
        "pin_memory": is_cuda,
        "persistent_workers": (num_workers > 0),
    }
    if num_workers > 0:
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    model = SimpleCNN(num_classes=len(TARGET_NAMES)).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "per_defect_acc": {d: [] for d in TARGET_NAMES},
    }

    best_val_loss = float("inf")

    print(f"\n--- Starting Training ({num_epochs} Epochs on {device}) ---")
    for epoch in range(1, num_epochs + 1):
        train_loss = train_epoch(model, optimizer, criterion, train_loader, device)
        val_loss, val_acc, per_defect = evaluate(model, criterion, val_loader, device)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        for d in TARGET_NAMES:
            history["per_defect_acc"][d].append(per_defect[d])

        print(f"Epoch {epoch:02d}/{num_epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc * 100:.2f}%")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "best_cnn.pt")
            print(f"  --> Saved new best model checkpoint (Val Loss: {best_val_loss:.4f})")

    print("\n--- Final Validation Accuracy per Defect ---")
    for defect, acc in per_defect.items():
        print(f"  {defect:<12}: {acc * 100:.2f}%")

    return model, history
