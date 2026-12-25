"""Compare the ResNet34 MRI_3 and SimpleCNN models on one labeled Test set."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet34


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = next(
    (parent for parent in SCRIPT_DIR.parents if (parent / "BrainTumor.py").is_file()),
    SCRIPT_DIR.parent.parent,
)
TEST_DIR = SCRIPT_DIR / "Test"
MODEL_PATHS = {
    "Brain_Tumor_MRI_3": PROJECT_DIR / "Models" / "Brain_Tumor_MRI_3.pth",
    "Brain_Tumor_SimpleCNN": PROJECT_DIR / "Models" / "Brain_Tumor_SimpleCNN.pth",
}
MODEL_IMAGE_SIZES = {"Brain_Tumor_MRI_3": 224, "Brain_Tumor_SimpleCNN": 160}
CLASS_NAMES = ("glioma", "meningioma", "notumor", "pituitary")
CLASS_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
FOLDER_CLASS = {
    "glioma": "glioma", "glioma_tumor": "glioma",
    "meningioma": "meningioma", "meningioma_tumor": "meningioma",
    "notumor": "notumor", "no_tumor": "notumor", "no-tumor": "notumor",
    "pituitary": "pituitary", "pituitary_tumor": "pituitary",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
BATCH_SIZE = 32
IMAGE_SIZE = 224

def make_transform(size: int):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])


class LabeledBrainMRI(Dataset):
    def __init__(self, root: Path, image_size: int) -> None:
        self.transform = make_transform(image_size)
        if not root.is_dir():
            raise FileNotFoundError(
                f"Test folder not found: {root}\n"
                "Create Test with one class subfolder for each available class."
            )
        self.samples: list[tuple[Path, int]] = []
        unknown = []
        for folder in sorted(path for path in root.iterdir() if path.is_dir()):
            class_name = FOLDER_CLASS.get(folder.name.casefold())
            if class_name is None:
                unknown.append(folder.name)
                continue
            label = CLASS_INDEX[class_name]
            self.samples.extend(
                (path, label)
                for path in sorted(folder.rglob("*"))
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
        if unknown:
            raise ValueError("Unknown class folder(s): " + ", ".join(unknown))
        if not self.samples:
            raise ValueError(f"No supported image files found in {root}")

        counts = np.bincount([label for _, label in self.samples], minlength=len(CLASS_NAMES))
        print(f"Test images: {len(self.samples)}")
        for name, count in zip(CLASS_NAMES, counts):
            print(f"  {name}: {int(count)}")
        missing = [name for name, count in zip(CLASS_NAMES, counts) if count == 0]
        if missing:
            print("WARNING: no images for " + ", ".join(missing) + "; their recall/F1 will be 0.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                tensor = self.transform(image.convert("RGB"))
        except (OSError, UnidentifiedImageError) as exc:
            raise RuntimeError(f"Could not read image {path}") from exc
        return tensor, label


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, dict):
                checkpoint = candidate
                break
    if not isinstance(checkpoint, dict) or not all(
        isinstance(value, torch.Tensor) for value in checkpoint.values()
    ):
        raise ValueError("Checkpoint does not contain a PyTorch state_dict.")
    return {key.removeprefix("module."): value for key, value in checkpoint.items()}


class SimpleBrainTumorCNN(nn.Module):
    """Architecture used by simple_cnn.py."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1, bias=False), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1, bias=False), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(128, 192, 3, padding=1, bias=False), nn.BatchNorm2d(192),
            nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(p=0.35), nn.Linear(192, 4))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def load_model(name: str, path: Path, device: torch.device) -> nn.Module:
    if not path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {path}")
    if name == "Brain_Tumor_SimpleCNN":
        model = SimpleBrainTumorCNN()
    else:
        model = resnet34(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(extract_state_dict(checkpoint), strict=True)
    return model.to(device).eval()


def metrics_from_confusion(confusion: np.ndarray) -> dict[str, Any]:
    tp = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted != 0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support != 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) != 0,
    )
    total = int(confusion.sum())
    accuracy = float(tp.sum() / total) if total else 0.0
    weights = support / total if total else np.zeros_like(support)
    return {
        "accuracy": accuracy,
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(np.sum(f1 * weights)),
        "per_class": {
            name: {
                "support": int(support[i]),
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
            }
            for i, name in enumerate(CLASS_NAMES)
        },
        "confusion_matrix": confusion.tolist(),
    }


def evaluate_model(name: str, path: Path, loader: DataLoader, device: torch.device) -> dict[str, Any]:
    model = load_model(name, path, device)
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    total_loss = total = 0
    loss_function = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(images)
                loss = loss_function(logits, labels)
            predictions = logits.argmax(dim=1)
            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)
            pair_indices = labels * len(CLASS_NAMES) + predictions
            confusion += torch.bincount(
                pair_indices, minlength=len(CLASS_NAMES) ** 2
            ).reshape(len(CLASS_NAMES), len(CLASS_NAMES)).cpu().numpy()
    result = metrics_from_confusion(confusion)
    result["cross_entropy_loss"] = total_loss / total if total else 0.0
    result["checkpoint"] = str(path)
    print(f"\n{name}: accuracy={result['accuracy']:.4f}, "
          f"macro F1={result['macro_f1']:.4f}, loss={result['cross_entropy_loss']:.4f}")
    for class_name, values in result["per_class"].items():
        print(f"  {class_name}: P={values['precision']:.4f}, "
              f"R={values['recall']:.4f}, F1={values['f1']:.4f}, n={values['support']}")
    print("  confusion matrix (rows=actual, columns=predicted):")
    print(np.asarray(result["confusion_matrix"]))
    return result


def print_comparison(results: dict[str, dict[str, Any]]) -> dict[str, float]:
    older, newer = "Brain_Tumor_MRI_3", "Brain_Tumor_SimpleCNN"
    metrics = ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "cross_entropy_loss")
    print("\nComparison (SimpleCNN minus MRI_3; positive is better except loss):")
    differences = {}
    for metric in metrics:
        delta = results[newer][metric] - results[older][metric]
        differences[metric] = delta
        print(f"  {metric}: {delta:+.4f}")
    print("Per-class F1 comparison (SimpleCNN minus MRI_3):")
    for class_name in CLASS_NAMES:
        delta = results[newer]["per_class"][class_name]["f1"] - results[older]["per_class"][class_name]["f1"]
        print(f"  {class_name}: {delta:+.4f}")

    print("\nMetric winners:")
    for metric in metrics:
        delta = differences[metric]
        if abs(delta) < 1e-12:
            winner, magnitude = "Tie", 0.0
        elif (delta > 0 and metric != "cross_entropy_loss") or (delta < 0 and metric == "cross_entropy_loss"):
            winner, magnitude = newer, abs(delta)
        else:
            winner, magnitude = older, abs(delta)
        print(f"  {metric}: {winner} ({magnitude:.4f} {'lower' if metric == 'cross_entropy_loss' else 'higher'})")
    return differences


def save_confusion_png(results: dict[str, dict[str, Any]], output_path: Path) -> None:
    """Draw both models' confusion matrices side by side without matplotlib."""
    cell = 92
    left_margin, top_margin, panel_gap = 145, 118, 110
    panel_width = left_margin + cell * len(CLASS_NAMES) + 25
    width = panel_width * 2 + panel_gap
    height = top_margin + cell * len(CLASS_NAMES) + 55
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    max_value = max(
        max(max(row) for row in result["confusion_matrix"])
        for result in results.values()
    ) or 1
    for panel_index, (name, result) in enumerate(results.items()):
        x0 = panel_index * (panel_width + panel_gap)
        draw.text((x0 + left_margin, 25), name, fill="black")
        draw.text((x0 + left_margin, 52), "Predicted", fill="black")
        draw.text((x0 + 5, 78), "Actual", fill="black")
        matrix = result["confusion_matrix"]
        for row, actual_name in enumerate(CLASS_NAMES):
            draw.text((x0 + 2, top_margin + row * cell + cell // 2 - 8), actual_name, fill="black")
            for col, predicted_name in enumerate(CLASS_NAMES):
                value = matrix[row][col]
                intensity = int(235 - 180 * value / max_value)
                color = (intensity, min(255, intensity + 15), 255)
                x = x0 + left_margin + col * cell
                y = top_margin + row * cell
                draw.rectangle((x, y, x + cell - 2, y + cell - 2), fill=color, outline=(70, 70, 70))
                # Switch text color by background luminance for strong contrast.
                luminance = 0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]
                text_color = "black" if luminance >= 145 else "white"
                number = str(value)
                bounds = draw.textbbox((0, 0), number)
                text_width = bounds[2] - bounds[0]
                text_height = bounds[3] - bounds[1]
                draw.text(
                    (x + (cell - text_width) / 2, y + (cell - text_height) / 2 - bounds[1]),
                    number,
                    fill=text_color,
                )
                draw.text((x + 4, top_margin - 22), predicted_name, fill="black")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, format="PNG")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    results = {}
    dataset_size = None
    for name, path in MODEL_PATHS.items():
        dataset = LabeledBrainMRI(args.test_dir, MODEL_IMAGE_SIZES[name])
        dataset_size = len(dataset)
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=False, num_workers=0,
            pin_memory=device.type == "cuda",
        )
        results[name] = evaluate_model(name, path, loader, device)
    differences = print_comparison(results)

    report_path = SCRIPT_DIR / "model_comparison_report.json"
    csv_path = SCRIPT_DIR / "model_comparison.csv"
    confusion_png_path = SCRIPT_DIR / "metrics_confusion_matrix.png"
    save_confusion_png(results, confusion_png_path)
    report = {
        "test_directory": str(args.test_dir.resolve()),
        "number_of_images": dataset_size,
        "class_order": list(CLASS_NAMES),
        "models": results,
        "differences_simple_cnn_minus_mri3": differences,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(["metric", "Brain_Tumor_MRI_3", "Brain_Tumor_SimpleCNN", "SimpleCNN_minus_MRI_3"])
        for metric in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "cross_entropy_loss"):
            writer.writerow([metric, results["Brain_Tumor_MRI_3"][metric],
                             results["Brain_Tumor_SimpleCNN"][metric], differences[metric]])
        for class_name in CLASS_NAMES:
            writer.writerow([
                f"{class_name}_f1",
                results["Brain_Tumor_MRI_3"]["per_class"][class_name]["f1"],
                results["Brain_Tumor_SimpleCNN"]["per_class"][class_name]["f1"],
                results["Brain_Tumor_SimpleCNN"]["per_class"][class_name]["f1"]
                - results["Brain_Tumor_MRI_3"]["per_class"][class_name]["f1"],
            ])
    print(f"\nSaved report: {report_path}")
    print(f"Saved comparison CSV: {csv_path}")
    print(f"Saved confusion matrices PNG: {confusion_png_path}")


if __name__ == "__main__":
    main()
