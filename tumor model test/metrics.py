"""Evaluate the four-class brain MRI tumor classifier on a labeled test set.

Run from any directory with:
    python metrics.py

By default, reads ``tumor model test/Test`` and the newly trained checkpoint in
``Models/Brain_Tumor_MRI_2.pth``. Writes a JSON report and confusion-matrix CSV
next to this script. The test folder must contain one subfolder per class.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet34


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
MODEL_PATH = PROJECT_DIR / "Models" / "Brain_Tumor_MRI_2.pth"
TEST_DIR = SCRIPT_DIR / "Test"
OUTPUT_DIR = SCRIPT_DIR

# This order matches ImageFolder and the output neurons of the new ResNet34.
CLASS_NAMES = ("glioma", "meningioma", "notumor", "pituitary")
FOLDER_TO_CLASS = {
    "glioma_tumor": "glioma",
    "meningioma_tumor": "meningioma",
    "no_tumor": "notumor",
    "pituitary_tumor": "pituitary",
}
CLASS_TO_INDEX = {name: index for index, name in enumerate(CLASS_NAMES)}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
        ),
    ]
)


class BrainMRITestSet(Dataset):
    """Load labeled images, mapping dataset folder names to model classes."""

    def __init__(self, root: Path) -> None:
        if not root.is_dir():
            raise FileNotFoundError(f"Test dataset folder was not found: {root}")

        self.samples: list[tuple[Path, int]] = []
        unknown_folders: list[str] = []
        for folder in sorted(path for path in root.iterdir() if path.is_dir()):
            class_name = FOLDER_TO_CLASS.get(folder.name)
            if class_name is None:
                unknown_folders.append(folder.name)
                continue
            class_index = CLASS_TO_INDEX[class_name]
            self.samples.extend(
                (path, class_index)
                for path in sorted(folder.rglob("*"))
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )

        if unknown_folders:
            raise ValueError(
                "Unrecognized class folder(s): " + ", ".join(unknown_folders)
            )
        if not self.samples:
            raise ValueError(f"No supported image files were found under {root}")

        counts = np.bincount(
            [label for _, label in self.samples], minlength=len(CLASS_NAMES)
        )
        missing = [CLASS_NAMES[i] for i, count in enumerate(counts) if count == 0]
        if missing:
            raise ValueError(
                "The test set has no images for: " + ", ".join(missing)
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        try:
            with Image.open(path) as image:
                tensor = IMAGE_TRANSFORM(image.convert("RGB"))
        except (OSError, UnidentifiedImageError) as exc:
            raise RuntimeError(f"Could not read test image: {path}") from exc
        return tensor, label


def extract_state_dict(checkpoint: Any) -> dict[str, torch.Tensor]:
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                return checkpoint[key]
        if checkpoint and all(isinstance(value, torch.Tensor) for value in checkpoint.values()):
            return checkpoint
    raise ValueError("Checkpoint does not contain a valid model state dictionary")


def load_model(checkpoint_path: Path, device: torch.device) -> nn.Module:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Model checkpoint was not found: {checkpoint_path}")
    model = resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(extract_state_dict(checkpoint))
    return model.to(device).eval()


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    return np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator, dtype=np.float64),
        where=denominator != 0,
    )


def display_path(path: Path) -> str:
    """Return a portable path for console output, never a machine-specific one."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_DIR).as_posix()
    except ValueError:
        return path.name


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """ROC AUC from ranks, with tied scores assigned their average rank."""
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    positive_rank_sum = ranks[labels == 1].sum()
    return float(
        (positive_rank_sum - positives * (positives + 1) / 2)
        / (positives * negatives)
    )


def calculate_metrics(
    targets: np.ndarray, probabilities: np.ndarray
) -> tuple[dict[str, Any], np.ndarray]:
    predictions = probabilities.argmax(axis=1)
    class_count = len(CLASS_NAMES)
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    np.add.at(confusion, (targets, predictions), 1)

    true_positive = np.diag(confusion).astype(np.float64)
    support = confusion.sum(axis=1).astype(np.float64)
    predicted_count = confusion.sum(axis=0).astype(np.float64)
    false_negative = support - true_positive
    false_positive = predicted_count - true_positive
    true_negative = len(targets) - true_positive - false_negative - false_positive

    precision = safe_divide(true_positive, predicted_count)
    recall = safe_divide(true_positive, support)
    f1 = safe_divide(2 * precision * recall, precision + recall)
    specificity = safe_divide(true_negative, true_negative + false_positive)
    accuracy = float(true_positive.sum() / len(targets))

    per_class = {
        class_name: {
            "support": int(support[index]),
            "precision": float(precision[index]),
            "recall_sensitivity": float(recall[index]),
            "f1_score": float(f1[index]),
            "specificity": float(specificity[index]),
        }
        for index, class_name in enumerate(CLASS_NAMES)
    }

    one_hot = np.eye(class_count, dtype=np.float64)[targets]
    clipped = np.clip(probabilities, 1e-15, 1.0)
    one_vs_rest_auc = {
        class_name: binary_auc(one_hot[:, index].astype(np.int8), probabilities[:, index])
        for index, class_name in enumerate(CLASS_NAMES)
    }
    defined_auc = [value for value in one_vs_rest_auc.values() if value is not None]

    total = float(len(targets))
    observed_agreement = accuracy
    expected_agreement = float(np.dot(support, predicted_count) / (total * total))
    kappa_denominator = 1.0 - expected_agreement
    top_k = min(2, class_count)
    top_k_predictions = np.argpartition(probabilities, -top_k, axis=1)[:, -top_k:]

    report: dict[str, Any] = {
        "number_of_images": int(len(targets)),
        "class_order": list(CLASS_NAMES),
        "accuracy": accuracy,
        "balanced_accuracy": float(recall.mean()),
        "top_2_accuracy": float(np.any(top_k_predictions == targets[:, None], axis=1).mean()),
        "precision": {
            "macro": float(precision.mean()),
            "weighted": float(np.average(precision, weights=support)),
            "micro": accuracy,
        },
        "recall_sensitivity": {
            "macro": float(recall.mean()),
            "weighted": float(np.average(recall, weights=support)),
            "micro": accuracy,
        },
        "f1_score": {
            "macro": float(f1.mean()),
            "weighted": float(np.average(f1, weights=support)),
            "micro": accuracy,
        },
        "specificity_macro": float(specificity.mean()),
        "roc_auc_ovr": {
            "macro": float(np.mean(defined_auc)) if defined_auc else None,
            "per_class": one_vs_rest_auc,
        },
        "log_loss": float(-np.log(clipped[np.arange(len(targets)), targets]).mean()),
        "multiclass_brier_score": float(np.square(probabilities - one_hot).sum(axis=1).mean()),
        "cohen_kappa": (
            float((observed_agreement - expected_agreement) / kappa_denominator)
            if kappa_denominator
            else None
        ),
        "per_class": per_class,
        "confusion_matrix": {
            "rows_actual_columns_predicted": CLASS_NAMES,
            "values": confusion.tolist(),
        },
    }
    return report, confusion


def evaluate(
    model_path: Path, test_dir: Path, output_dir: Path, batch_size: int
) -> dict[str, Any]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = BrainMRITestSet(test_dir)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = load_model(model_path, device)

    all_targets: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to(device))
            all_probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
            all_targets.append(labels.numpy())

    targets = np.concatenate(all_targets)
    probabilities = np.concatenate(all_probabilities)
    report, confusion = calculate_metrics(targets, probabilities)
    report["model"] = model_path.name
    report["device"] = str(device)
    # Keep generated reports portable and free of machine-specific paths.
    report["test_directory"] = test_dir.resolve().relative_to(PROJECT_DIR).as_posix()
    report["checkpoint_path"] = model_path.resolve().relative_to(PROJECT_DIR).as_posix()

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "evaluation_report.json"
    matrix_path = output_dir / "confusion_matrix.csv"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    with matrix_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["actual \\ predicted", *CLASS_NAMES])
        for class_name, row in zip(CLASS_NAMES, confusion):
            writer.writerow([class_name, *row.tolist()])

    print(f"Evaluated {report['number_of_images']} images on {device}.")
    print(f"Accuracy: {report['accuracy']:.4f}")
    print(f"Balanced accuracy: {report['balanced_accuracy']:.4f}")
    print(f"Macro precision: {report['precision']['macro']:.4f}")
    print(f"Macro recall: {report['recall_sensitivity']['macro']:.4f}")
    print(f"Macro F1: {report['f1_score']['macro']:.4f}")
    print(f"Macro one-vs-rest ROC AUC: {report['roc_auc_ovr']['macro']}")
    print(f"Log loss: {report['log_loss']:.4f}")
    # Show project-relative output paths so console output stays portable.
    print(f"Report: {display_path(report_path)}")
    print(f"Confusion matrix: {display_path(matrix_path)}")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Model checkpoint path")
    parser.add_argument("--test-dir", type=Path, default=TEST_DIR, help="Labeled test folder")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Where to save metrics")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be a positive integer")
    return args


if __name__ == "__main__":
    arguments = parse_args()
    evaluate(arguments.model, arguments.test_dir, arguments.output_dir, arguments.batch_size)
