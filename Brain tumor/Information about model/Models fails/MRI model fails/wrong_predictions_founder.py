"""Find misclassified MRI images using the saved Brain_Tumor_MRI_3 model."""

from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torchvision import transforms
from torchvision.models import resnet34


DATA_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = DATA_DIR / "Prediction fails"
PROJECT_DIR = DATA_DIR.parents[2]
MODEL_PATH = PROJECT_DIR / "Models" / "Brain_Tumor_MRI_3.pth"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ]
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_model() -> nn.Module:
    model = resnet34(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
    if isinstance(checkpoint, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in checkpoint and isinstance(checkpoint[key], dict):
                checkpoint = checkpoint[key]
                break
    model.load_state_dict(checkpoint)
    return model.to(DEVICE).eval()


def find_wrong_predictions() -> int:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = load_model()
    found = 0

    # Continue after earlier results in the output folder, if the script is rerun.
    existing_numbers = []
    for existing_path in OUTPUT_DIR.glob("*_*.jpg"):
        first_part = existing_path.name.split("_", 1)[0]
        if first_part.isdigit():
            existing_numbers.append(int(first_part))
    next_number = max(existing_numbers, default=0) + 1

    with torch.inference_mode():
        for real_class in CLASSES:
            class_dir = DATA_DIR / real_class
            if not class_dir.is_dir():
                print(f"Skipping missing class folder: {class_dir}")
                continue

            image_paths = sorted(
                (path for path in class_dir.iterdir()
                 if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
                key=lambda  path: path.name.lower(),
            )
            print(f"Checking {real_class}: {len(image_paths)} images")

            for image_path in image_paths:
                try:
                    with Image.open(image_path) as image:
                        tensor = IMAGE_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(DEVICE)
                    predicted_class = CLASSES[model(tensor).argmax(dim=1).item()]
                except Exception as error:
                    print(f"Could not process {image_path.name}: {error}")
                    continue

                if predicted_class == real_class:
                    continue

                output_path = OUTPUT_DIR / f"{next_number}_{predicted_class}_{real_class}.jpg"
                with Image.open(image_path) as image:
                    image.convert("RGB").save(output_path, format="JPEG", quality=95)
                print(f"Wrong: {image_path.name} -> {output_path.name}")
                found += 1
                next_number += 1

    print(f"Done. Saved {found} wrong-prediction images in {OUTPUT_DIR}")
    return found


if __name__ == "__main__":
    find_wrong_predictions()
