"""Train a ResNet34 with its 1000 ImageNet outputs plus two image-domain outputs.

Required prepared folders in the main Brain tumor directory:
    train_imagenet, validation_imagenet
    train_tumor/yes, train_tumor/no, validation_tumor/yes, validation_tumor/no
    train_bones, validation_bones

Tumor yes/no images both map to the added "brain_mri" output. Bone images map
to "bone_xray". ImageNet folder names are the original three-digit class ids.
"""

from __future__ import annotations

import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict, cast

import torch
import PIL.Image
from torch import nn
import torch.nn.functional
from torch.optim import Optimizer
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, models, transforms


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent.parent
MODEL_DIR = SCRIPT_DIR / "Models"
MODEL_PATH = MODEL_DIR / "Your_MRI_Censore_Model.pth"

IMAGENET_CLASS_COUNT = 1000
IMAGE_SIZE = 224
CUSTOM_BRAIN_MRI_INDEX = 1000
CUSTOM_BONE_XRAY_INDEX = 1001
TOTAL_CLASS_COUNT = 1002


class Config(TypedDict):
    batch_size: int
    samples_per_epoch: int
    epochs: int
    learning_rate: float
    weight_decay: float
    early_stopping_patience: int
    scheduler_patience: int
    seed: int
    amp: bool
    num_workers: int
    imagenet_sampling_probability: float
    tumor_sampling_probability: float
    bone_sampling_probability: float
    bone_loss_weight: float


CONFIG: Config = {
    "batch_size": 32,
    "samples_per_epoch": 6000,
    "epochs": 25,
    "learning_rate": 2e-3,
    "weight_decay": 1e-4,
    "early_stopping_patience": 6,
    "scheduler_patience": 2,
    "seed": 42,
    "amp": True,
    "num_workers": 0,
    # Keep ImageNet rehearsal active, limit tumor dominance, and give bone data
    # a larger share of training draws. These probabilities sum to 1.0.
    "imagenet_sampling_probability": 0.40,
    "tumor_sampling_probability": 0.25,
    "bone_sampling_probability": 0.35,
    "bone_loss_weight": 1.5,
}


TRAIN_IMAGENET_DIR = PROJECT_DIR / "train_imagenet"
VAL_IMAGENET_DIR = PROJECT_DIR / "validation_imagenet"
TRAIN_TUMOR_DIR = PROJECT_DIR / "train_tumor"
VAL_TUMOR_DIR = PROJECT_DIR / "validation_tumor"
TRAIN_BONES_DIR = PROJECT_DIR / "train_bones"
VAL_BONES_DIR = PROJECT_DIR / "validation_bones"
IMAGE_EXTENSION_PATTERN = re.compile(
    r"\.(?:jpg|jpeg|png|bmp|webp|tif|tiff)\Z", re.IGNORECASE
)


class ImageNetIndexFolder(datasets.ImageFolder):
    """ImageFolder that returns the original numeric ImageNet class id."""

    def __getitem__(self, index: int):
        sample = super().__getitem__(index)
        image = cast(torch.Tensor, sample[0])
        image_path, _ = self.samples[index]
        folder_name = Path(image_path).parent.name
        if not folder_name.isdigit():
            raise ValueError(
                f"ImageNet class folder must be its three-digit index, got {folder_name!r}"
            )
        class_index = int(folder_name)
        if not 0 <= class_index < IMAGENET_CLASS_COUNT:
            raise ValueError(f"Invalid ImageNet class index: {class_index}")
        return image, class_index


class FlatImageDataset(Dataset):
    """Load images recursively and assign all of them to one domain class."""

    def __init__(self, root: Path, target: int, transform) -> None:
        self.root = root
        self.target = target
        self.transform = transform
        collected_paths = []
        for current_dir, _, filenames in os.walk(str(root)):
            for filename in filenames:
                extension = os.path.splitext(filename)[1]
                if IMAGE_EXTENSION_PATTERN.fullmatch(extension) is not None:
                    collected_paths.append(Path(os.path.join(current_dir, filename)))
        self.image_paths = sorted(collected_paths)
        if not self.image_paths:
            raise ValueError(f"No supported images found under {root}")

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        image_path = self.image_paths[index]
        with PIL.Image.open(image_path) as opened_image:
            image = opened_image.convert("RGB")
        if self.transform is not None:
            image = cast(torch.Tensor, self.transform(image))
        return cast(torch.Tensor, image), self.target


class ExpandedImageNetHead(nn.Module):
    """Keep original ImageNet head weights fixed and learn two new outputs."""

    def __init__(self, original_head: nn.Linear) -> None:
        super().__init__()
        self.register_buffer("imagenet_weight", original_head.weight.detach().clone())
        self.register_buffer("imagenet_bias", original_head.bias.detach().clone())
        feature_count = original_head.in_features
        self.custom_weight = nn.Parameter(torch.empty(2, feature_count))
        self.custom_bias = nn.Parameter(torch.zeros(2))
        nn.init.normal_(self.custom_weight, mean=0.0, std=0.01)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        imagenet_weight = cast(torch.Tensor, self.imagenet_weight)
        imagenet_bias = cast(torch.Tensor, self.imagenet_bias)
        custom_weight = cast(torch.Tensor, self.custom_weight)
        custom_bias = cast(torch.Tensor, self.custom_bias)
        imagenet_logits = torch.nn.functional.linear(features, imagenet_weight, imagenet_bias)
        custom_logits = torch.nn.functional.linear(features, custom_weight, custom_bias)
        return torch.cat((imagenet_logits, custom_logits), dim=1)


@dataclass(frozen=True)
class Loaders:
    train: DataLoader
    val_imagenet: DataLoader
    val_tumor: DataLoader
    val_bones: DataLoader
    train_sizes: tuple[int, int, int]


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_transform(training: bool):
    operations: list[Any] = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
    if training:
        operations.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=7),
            ]
        )
    operations.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )
    return transforms.Compose(cast(Any, operations))


def make_loaders(device: torch.device) -> Loaders:
    required_dirs = (
        TRAIN_IMAGENET_DIR,
        VAL_IMAGENET_DIR,
        TRAIN_TUMOR_DIR,
        VAL_TUMOR_DIR,
        TRAIN_BONES_DIR,
        VAL_BONES_DIR,
    )
    missing = [str(path) for path in required_dirs if not path.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Prepare all three datasets first. Missing folder(s): " + ", ".join(missing)
        )

    train_transform = make_transform(training=True)
    val_transform = make_transform(training=False)
    imagenet_train = ImageNetIndexFolder(TRAIN_IMAGENET_DIR, transform=train_transform)
    imagenet_val = ImageNetIndexFolder(VAL_IMAGENET_DIR, transform=val_transform)
    tumor_train = FlatImageDataset(TRAIN_TUMOR_DIR, CUSTOM_BRAIN_MRI_INDEX, train_transform)
    tumor_val = FlatImageDataset(VAL_TUMOR_DIR, CUSTOM_BRAIN_MRI_INDEX, val_transform)
    bones_train = FlatImageDataset(TRAIN_BONES_DIR, CUSTOM_BONE_XRAY_INDEX, train_transform)
    bones_val = FlatImageDataset(VAL_BONES_DIR, CUSTOM_BONE_XRAY_INDEX, val_transform)

    train_sets = (imagenet_train, tumor_train, bones_train)
    train_sizes = (len(imagenet_train), len(tumor_train), len(bones_train))
    if any(size == 0 for size in train_sizes):
        raise ValueError(f"All three training datasets need images; counts={train_sizes}")

    combined_train = ConcatDataset(train_sets)
    probabilities = (
        float(CONFIG["imagenet_sampling_probability"]),
        float(CONFIG["tumor_sampling_probability"]),
        float(CONFIG["bone_sampling_probability"]),
    )
    if abs(sum(probabilities) - 1.0) > 1e-6:
        raise ValueError(f"Domain sampling probabilities must sum to 1.0, got {probabilities}")

    sample_weights = (
        [probabilities[0] / train_sizes[0]] * train_sizes[0]
        + [probabilities[1] / train_sizes[1]] * train_sizes[1]
        + [probabilities[2] / train_sizes[2]] * train_sizes[2]
    )
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=int(CONFIG["samples_per_epoch"]),
        replacement=True,
    )
    loader_args = {
        "batch_size": int(CONFIG["batch_size"]),
        "num_workers": int(CONFIG["num_workers"]),
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(combined_train, sampler=sampler, **loader_args)
    return Loaders(
        train=train_loader,
        val_imagenet=DataLoader(imagenet_val, shuffle=False, **loader_args),
        val_tumor=DataLoader(tumor_val, shuffle=False, **loader_args),
        val_bones=DataLoader(bones_val, shuffle=False, **loader_args),
        train_sizes=train_sizes,
    )


def make_model(device: torch.device) -> tuple[nn.Module, ExpandedImageNetHead]:
    # DEFAULT loads torchvision's ImageNet-pretrained ResNet34 weights.
    model = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
    original_head = model.fc
    expanded_head = ExpandedImageNetHead(original_head)
    setattr(model, "fc", expanded_head)

    # Freeze the backbone and all 1000 old output rows to prevent forgetting.
    for parameter in model.parameters():
        parameter.requires_grad = False
    expanded_head.custom_weight.requires_grad = True
    expanded_head.custom_bias.requires_grad = True
    model.to(device)
    return model, expanded_head


@torch.inference_mode()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_images = 0
    criterion = nn.CrossEntropyLoss()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)
        batch_size = targets.size(0)
        total_loss += float(loss.item()) * batch_size
        total_correct += int((logits.argmax(dim=1) == targets).sum().item())
        total_images += batch_size
    return total_loss / max(total_images, 1), total_correct / max(total_images, 1)


def main() -> None:
    set_seed(int(CONFIG["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(CONFIG["amp"] and device.type == "cuda")
    print(f"Device: {device}; AMP: {use_amp}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    loaders = make_loaders(device)
    print(
        "Training images available: "
        f"ImageNet={loaders.train_sizes[0]}, tumor={loaders.train_sizes[1]}, "
        f"bone={loaders.train_sizes[2]}"
    )
    print(
        "Per epoch, sampling probabilities: "
        f"ImageNet={CONFIG['imagenet_sampling_probability']:.0%}, "
        f"tumor={CONFIG['tumor_sampling_probability']:.0%}, "
        f"bone={CONFIG['bone_sampling_probability']:.0%}"
    )
    print("Output classes: ImageNet 0-999, brain_mri=1000, bone_xray=1001")

    model, expanded_head = make_model(device)
    loss_weights = torch.ones(TOTAL_CLASS_COUNT, device=device)
    loss_weights[CUSTOM_BONE_XRAY_INDEX] = float(CONFIG["bone_loss_weight"])
    criterion = nn.CrossEntropyLoss(weight=loss_weights)
    optimizer: Optimizer = torch.optim.AdamW(
        (expanded_head.custom_weight, expanded_head.custom_bias),
        lr=float(CONFIG["learning_rate"]),
        weight_decay=float(CONFIG["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=int(CONFIG["scheduler_patience"])
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    best_score = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    stale_epochs = 0
    for epoch in range(1, int(CONFIG["epochs"]) + 1):
        # Keep BatchNorm in eval mode because the pretrained backbone is frozen.
        model.eval()
        total_loss = 0.0
        total_correct = 0
        total_images = 0
        for images, targets in loaders.train:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            batch_size = targets.size(0)
            total_loss += float(loss.item()) * batch_size
            total_correct += int((logits.argmax(dim=1) == targets).sum().item())
            total_images += batch_size

        train_loss = total_loss / max(total_images, 1)
        train_accuracy = total_correct / max(total_images, 1)
        imagenet_loss, imagenet_accuracy = evaluate(model, loaders.val_imagenet, device, use_amp)
        tumor_loss, tumor_accuracy = evaluate(model, loaders.val_tumor, device, use_amp)
        bone_loss, bone_recall = evaluate(model, loaders.val_bones, device, use_amp)
        # Each domain has equal say in model selection regardless of dataset size.
        balanced_validation_score = (imagenet_accuracy + tumor_accuracy + bone_recall) / 3.0
        scheduler.step(balanced_validation_score)

        print(
            f"\nEpoch {epoch}/{CONFIG['epochs']} | "
            f"train loss={train_loss:.4f}, acc={train_accuracy:.4f} | "
            f"val ImageNet acc={imagenet_accuracy:.4f}, loss={imagenet_loss:.4f} | "
            f"val brain MRI acc={tumor_accuracy:.4f}, loss={tumor_loss:.4f} | "
            f"val bone recall={bone_recall:.4f}, loss={bone_loss:.4f} | "
            f"balanced val={balanced_validation_score:.4f}"
        )

        if balanced_validation_score > best_score:
            best_score = balanced_validation_score
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            stale_epochs = 0
            torch.save(
                {
                    "model_name": "Your_MRI_Censore_Model",
                    "state_dict": best_state,
                    "class_count": TOTAL_CLASS_COUNT,
                    "class_names": {
                        "1000": "brain_mri",
                        "1001": "bone_xray",
                    },
                    "image_size": IMAGE_SIZE,
                    "config": dict(CONFIG),
                    "best_balanced_validation_score": best_score,
                },
                MODEL_PATH,
            )
            print(f"Saved best checkpoint: {MODEL_PATH}")
        else:
            stale_epochs += 1
            if stale_epochs >= int(CONFIG["early_stopping_patience"]):
                print("Early stopping: balanced validation score did not improve.")
                break

    if best_state is None:
        raise RuntimeError("Training did not save a model checkpoint.")
    print(f"Training finished; best balanced validation score={best_score:.4f}")
    print(f"Model path: {MODEL_PATH}")


if __name__ == "__main__":
    main()
