"""Fine-tune a four-class ResNet34 with LoRA adapters on the prepared MRI data.

Run data_preparing_bones.py first so the main Brain tumor folder contains train/ and
validation/ with the four class subfolders. Install torch, torchvision,
Pillow, and scikit-learn before running this script.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import cast

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


CONFIG = {
    "image_size": 224,
    "batch_size": 32,
    "epochs": 30,
    "learning_rate": 1e-3,  # LoRA adapters and new classifier
    "weight_decay": 1e-4,
    "lora_rank": 8,
    "lora_alpha": 8.0,
    "use_imagenet_weights": True,
    "num_workers": 0,  # reliable default on Windows/PyCharm
    "early_stopping_patience": 6,
    "seed": 42,
    "amp": True,
}

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = next(
    (p for p in SCRIPT_DIR.parents if (p / "BrainTumor.py").is_file()),
    SCRIPT_DIR.parent.parent,
)
TRAIN_DIR = PROJECT_DIR / "train"
VAL_DIR = PROJECT_DIR / "validation"
MODEL_DIR = SCRIPT_DIR / "Models"
MODEL_PATH = MODEL_DIR / "Brain_Tumor_ResNet34_LoRA.pth"
EXPECTED_CLASSES = ("glioma", "meningioma", "notumor", "pituitary")


class LoRAConv2d(nn.Module):
    """Frozen convolution plus a trainable low-rank convolutional update."""

    def __init__(self, base: nn.Conv2d, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad = False

        # Keep the original convolution geometry in the down projection. The
        # up projection is 1x1; its zero initialization starts as the base net.
        self.down = nn.Conv2d(
            base.in_channels,
            rank,
            kernel_size=cast(tuple[int, int], base.kernel_size),
            stride=cast(tuple[int, int], base.stride),
            padding=cast(tuple[int, int], base.padding),
            dilation=cast(tuple[int, int], base.dilation),
            groups=1,
            bias=False,
        )
        self.up = nn.Conv2d(rank, base.out_channels, kernel_size=1, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=5**0.5)
        nn.init.zeros_(self.up.weight)
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.up(self.down(x)) * self.scale


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_model(device: torch.device) -> nn.Module:
    if CONFIG["use_imagenet_weights"]:
        weights = models.ResNet34_Weights.DEFAULT
        model = models.resnet34(weights=weights)
    else:
        model = models.resnet34(weights=None)

    # Freeze the pretrained backbone, then place LoRA updates in the final
    # residual stage. Replace the ImageNet 1000-way head with four MRI classes.
    for parameter in model.parameters():
        parameter.requires_grad = False
    rank = int(CONFIG["lora_rank"])
    alpha = float(CONFIG["lora_alpha"])
    for block in model.layer4:
        setattr(block, "conv1", LoRAConv2d(block.conv1, rank, alpha))
        setattr(block, "conv2", LoRAConv2d(block.conv2, rank, alpha))
    model.fc = nn.Linear(model.fc.in_features, len(EXPECTED_CLASSES))
    model.to(device)
    return model


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float, list[int], list[int]]:
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    targets_all: list[int] = []
    predictions_all: list[int] = []
    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            with torch.amp.autocast(
                device_type=device.type, enabled=use_amp and device.type == "cuda"
            ):
                logits = model(images)
                loss = criterion(logits, targets)
            predictions = logits.argmax(dim=1)
            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total += batch_size
            correct += (predictions == targets).sum().item()
            targets_all.extend(targets.cpu().tolist())
            predictions_all.extend(predictions.cpu().tolist())
    return total_loss / max(total, 1), correct / max(total, 1), targets_all, predictions_all


def print_class_metrics(targets: list[int], predictions: list[int], class_names: list[str]) -> None:
    try:
        from sklearn.metrics import precision_recall_fscore_support
    except ImportError:
        print("Per-class metrics unavailable; install scikit-learn to show them.")
        return

    precision, recall, f1, support = precision_recall_fscore_support(
        targets,
        predictions,
        labels=list(range(len(class_names))),
        zero_division=0,
    )
    for i, name in enumerate(class_names):
        print(
            f"  {name:10s} precision={precision[i]:.4f} "
            f"recall={recall[i]:.4f} f1={f1[i]:.4f} support={support[i]}"
        )


def main() -> None:
    set_seed(int(CONFIG["seed"]))
    if not TRAIN_DIR.is_dir() or not VAL_DIR.is_dir():
        raise FileNotFoundError(
            f"Dataset folders are missing. Run data_preparing_bones.py first.\n"
            f"Expected: {TRAIN_DIR} and {VAL_DIR}"
        )

    image_size = int(CONFIG["image_size"])
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(8),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.08, contrast=0.08),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    train_data = datasets.ImageFolder(TRAIN_DIR, transform=train_transform)
    val_data = datasets.ImageFolder(VAL_DIR, transform=val_transform)
    if tuple(train_data.classes) != EXPECTED_CLASSES:
        raise ValueError(
            f"Unexpected train classes {train_data.classes}; expected {list(EXPECTED_CLASSES)}"
        )
    if train_data.class_to_idx != val_data.class_to_idx:
        raise ValueError("Train and validation class_to_idx mappings differ.")
    if not train_data or not val_data:
        raise ValueError("Train and validation folders must both contain images.")

    print(f"Train images: {len(train_data):,}; validation images: {len(val_data):,}")
    print(f"class_to_idx: {train_data.class_to_idx}")
    for split_name, dataset in (("train", train_data), ("validation", val_data)):
        counts = [0] * len(dataset.classes)
        for _, class_index in dataset.samples:
            counts[class_index] += 1
        print(f"{split_name} by class: {dict(zip(dataset.classes, counts))}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(CONFIG["amp"] and device.type == "cuda")
    print(f"Device: {device}; AMP: {use_amp}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    loader_options = {
        "batch_size": int(CONFIG["batch_size"]),
        "num_workers": int(CONFIG["num_workers"]),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_data, shuffle=True, **loader_options)
    val_loader = DataLoader(val_data, shuffle=False, **loader_options)

    model = make_model(device)
    criterion = nn.CrossEntropyLoss()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(CONFIG["learning_rate"]),
        weight_decay=float(CONFIG["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.3, patience=2
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    patience_left = int(CONFIG["early_stopping_patience"])

    for epoch in range(1, int(CONFIG["epochs"]) + 1):
        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        for images, targets in train_loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type, enabled=use_amp
            ):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_size = targets.size(0)
            running_loss += loss.item() * batch_size
            train_correct += (logits.argmax(dim=1) == targets).sum().item()
            train_total += batch_size

        train_loss = running_loss / max(train_total, 1)
        train_accuracy = train_correct / max(train_total, 1)
        val_loss, val_accuracy, val_targets, val_predictions = evaluate(
            model, val_loader, criterion, device, use_amp
        )
        scheduler.step(val_loss)
        print(
            f"Epoch {epoch:02d}/{CONFIG['epochs']} | "
            f"train loss {train_loss:.4f}, acc {train_accuracy:.4f} | "
            f"val loss {val_loss:.4f}, acc {val_accuracy:.4f} | "
            f"lr {optimizer.param_groups[0]['lr']:.2e}"
        )
        print_class_metrics(val_targets, val_predictions, train_data.classes)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            patience_left = int(CONFIG["early_stopping_patience"])
            torch.save(
                {
                    "model_name": "ResNet34-LoRA",
                    "state_dict": best_state,
                    "class_to_idx": train_data.class_to_idx,
                    "image_size": image_size,
                    "config": CONFIG,
                    "best_validation_loss": best_val_loss,
                },
                MODEL_PATH,
            )
            print(f"  Saved best checkpoint: {MODEL_PATH}")
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("Early stopping: validation loss did not improve.")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Training finished. Best validation loss: {best_val_loss:.4f}")
        print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
