"""Train a small PyTorch CNN on the prepared Brain tumor train/validation data."""

from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torchvision import datasets, transforms


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = next(
    (parent for parent in SCRIPT_DIR.parents if (parent / "BrainTumor.py").is_file()),
    SCRIPT_DIR.parent.parent,
)
class TrainConfig(TypedDict):
    train_dir: Path
    validation_dir: Path
    output_checkpoint: Path
    classes: tuple[str, ...]
    image_size: int
    batch_size: int
    epochs: int
    learning_rate: float
    weight_decay: float
    early_stopping_patience: int
    scheduler_patience: int
    num_workers: int
    seed: int
    amp: bool


class EpochMetrics(TypedDict):
    loss: float
    accuracy: float
    macro_f1: float
    per_class: dict[str, dict[str, float]]


CONFIG: TrainConfig = {
    "train_dir": PROJECT_DIR / "train",
    "validation_dir": PROJECT_DIR / "validation",
    "output_checkpoint": SCRIPT_DIR / "Models" / "Brain_Tumor_SimpleCNN_custom.pth",
    "classes": ("glioma", "meningioma", "notumor", "pituitary"),
    "image_size": 160,
    "batch_size": 32,
    "epochs": 25,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "early_stopping_patience": 6,
    "scheduler_patience": 2,
    "num_workers": 0,
    "seed": 42,
    "amp": True,
}


class SimpleBrainTumorCNN(nn.Module):
    """Small CNN assembled from standard PyTorch convolution layers."""

    def __init__(self, number_of_classes: int = 4) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 192, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.35),
            nn.Linear(192, number_of_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_loaders(device: torch.device, batch_size: int) -> tuple[DataLoader, DataLoader]:
    missing = [
        str(path)
        for path in (CONFIG["train_dir"], CONFIG["validation_dir"])
        if not path.is_dir()
    ]
    if missing:
        raise FileNotFoundError(
            "Prepared dataset folder(s) not found: " + ", ".join(missing)
            + ". Run data_preparing_bones.py first."
        )

    train_transform = transforms.Compose([
        transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
        transforms.RandomRotation(8),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    validation_transform = transforms.Compose([
        transforms.Resize((CONFIG["image_size"], CONFIG["image_size"])),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    train_data = datasets.ImageFolder(CONFIG["train_dir"], transform=train_transform)
    validation_data = datasets.ImageFolder(CONFIG["validation_dir"], transform=validation_transform)
    expected = {name: index for index, name in enumerate(CONFIG["classes"])}
    if train_data.class_to_idx != expected or validation_data.class_to_idx != expected:
        raise ValueError(
            f"Expected class mapping {expected}; found train={train_data.class_to_idx}, "
            f"validation={validation_data.class_to_idx}"
        )
    if not train_data or not validation_data:
        raise ValueError("Both train and validation must contain at least one image.")

    print(f"class_to_idx: {train_data.class_to_idx}")
    for index, class_name in enumerate(CONFIG["classes"]):
        train_count = train_data.targets.count(index)
        validation_count = validation_data.targets.count(index)
        print(f"{class_name}: train={train_count}, validation={validation_count}")

    options = {
        "batch_size": batch_size,
        "num_workers": CONFIG["num_workers"],
        "pin_memory": device.type == "cuda",
    }
    return (
        DataLoader(train_data, shuffle=True, **options),
        DataLoader(validation_data, shuffle=False, **options),
    )


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
    optimizer: Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
) -> EpochMetrics:
    training = optimizer is not None
    if training and scaler is None:
        raise ValueError("A GradScaler is required while training.")
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total_images = 0
    confusion = np.zeros((len(CONFIG["classes"]), len(CONFIG["classes"])), dtype=np.int64)
    amp_enabled = CONFIG["amp"] and device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
                logits = model(images)
                loss = loss_fn(logits, labels)
            if optimizer is not None:
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        predictions = logits.argmax(dim=1)
        total_loss += loss.item() * labels.size(0)
        total_correct += int((predictions == labels).sum().item())
        total_images += labels.size(0)
        indices = labels * len(CONFIG["classes"]) + predictions
        confusion += torch.bincount(
            indices, minlength=len(CONFIG["classes"]) ** 2
        ).reshape(confusion.shape).cpu().numpy()

    tp = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support != 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) != 0,
    )
    return {
        "loss": total_loss / max(total_images, 1),
        "accuracy": total_correct / max(total_images, 1),
        "macro_f1": float(f1.mean()),
        "per_class": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i])}
            for i, name in enumerate(CONFIG["classes"])
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=CONFIG["batch_size"])
    parser.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("--batch-size and --epochs must be positive")

    set_seed(CONFIG["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}; AMP: {CONFIG['amp'] and device.type == 'cuda'}")
    train_loader, validation_loader = make_loaders(device, args.batch_size)
    model = SimpleBrainTumorCNN(len(CONFIG["classes"])).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
        weight_decay=CONFIG["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=CONFIG["scheduler_patience"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=CONFIG["amp"] and device.type == "cuda")

    best_f1 = -1.0
    best_state = None
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, loss_fn, device, optimizer, scaler)
        validation_metrics = run_epoch(model, validation_loader, loss_fn, device)
        scheduler.step(validation_metrics["macro_f1"])
        print(
            f"\nEpoch {epoch}/{args.epochs} | "
            f"train loss={train_metrics['loss']:.4f}, acc={train_metrics['accuracy']:.4f} | "
            f"validation loss={validation_metrics['loss']:.4f}, "
            f"acc={validation_metrics['accuracy']:.4f}, macro-F1={validation_metrics['macro_f1']:.4f}"
        )
        for class_name, values in validation_metrics["per_class"].items():
            print(
                f"  {class_name}: precision={values['precision']:.4f}, "
                f"recall={values['recall']:.4f}, F1={values['f1']:.4f}"
            )

        if validation_metrics["macro_f1"] > best_f1:
            best_f1 = validation_metrics["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
            output_path = CONFIG["output_checkpoint"]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_state_dict": best_state,
                    "classes": list(CONFIG["classes"]),
                    "class_to_idx": {name: index for index, name in enumerate(CONFIG["classes"])},
                    "best_validation_macro_f1": best_f1,
                    "config": {
                        "image_size": CONFIG["image_size"],
                        "batch_size": args.batch_size,
                        "epochs_limit": args.epochs,
                        "learning_rate": CONFIG["learning_rate"],
                        "seed": CONFIG["seed"],
                    },
                },
                output_path,
            )
            print(f"Saved best checkpoint: {output_path}")
        else:
            stale_epochs += 1
        if stale_epochs >= CONFIG["early_stopping_patience"]:
            print("Early stopping: validation macro-F1 did not improve.")
            break

    if best_state is None:
        raise RuntimeError("Training did not produce a best model checkpoint.")


if __name__ == "__main__":
    main()
