"""Create Grad-CAM heatmap overlays for the saved wrong predictions."""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet34
from torchvision.models.resnet import ResNet


DATA_DIR = Path(__file__).resolve().parent
INPUT_DIR = DATA_DIR / "Prediction fails"
OUTPUT_DIR = DATA_DIR / "Image heatmaps"
PROJECT_DIR = DATA_DIR.parents[2]
MODEL_PATH = PROJECT_DIR / "Models" / "Brain_Tumor_MRI_3.pth"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMAGE_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ]
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def load_model() -> ResNet:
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


def make_heatmap(model: ResNet, image_path: Path) -> Image.Image:
    with Image.open(image_path) as source:
        original = source.convert("RGB")
    input_tensor = IMAGE_TRANSFORM(original).unsqueeze(0).to(DEVICE)

    activations = []
    gradients = []
    target_layer = model.layer4[-1]
    forward_handle = target_layer.register_forward_hook(
        lambda _module, _inputs, output: activations.append(output)
    )
    backward_handle = target_layer.register_full_backward_hook(
        lambda _module, _grad_input, grad_output: gradients.append(grad_output[0])
    )
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        # The predicted class is the class the model focused on for this image.
        predicted_index = int(logits.argmax(dim=1).item())
        logits[0, predicted_index].backward()
    finally:
        forward_handle.remove()
        backward_handle.remove()

    feature_maps = activations[0].detach()
    gradient_maps = gradients[0].detach()
    weights = gradient_maps.mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * feature_maps).sum(dim=1, keepdim=True))
    cam = torch.nn.functional.interpolate(
        cam, size=original.size[::-1], mode="bilinear", align_corners=False
    )[0, 0]
    cam -= cam.min()
    if cam.max() > 0:
        cam /= cam.max()

    heat = cam.cpu().numpy()
    # A simple blue-to-red color map, blended over the original MRI.
    colored = np.zeros((*heat.shape, 3), dtype=np.uint8)
    colored[..., 0] = np.clip(255 * heat, 0, 255).astype(np.uint8)
    colored[..., 1] = np.clip(255 * (1 - np.abs(2 * heat - 1)), 0, 255).astype(np.uint8)
    colored[..., 2] = np.clip(255 * (1 - heat), 0, 255).astype(np.uint8)
    heat_image = Image.fromarray(colored, mode="RGB")
    return Image.blend(original, heat_image, alpha=0.4)


def create_heatmaps() -> int:
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"Prediction folder not found: {INPUT_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = load_model()
    image_paths = sorted(
        (path for path in INPUT_DIR.iterdir()
         if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
        key=lambda path: path.name.lower(),
    )

    created = 0
    for image_path in image_paths:
        output_path = OUTPUT_DIR / f"{image_path.stem}_heatmap.jpg"
        try:
            result = make_heatmap(model, image_path)
            result.save(output_path, format="JPEG", quality=95)
            print(f"Saved {output_path.name}")
            created += 1
        except Exception as error:
            print(f"Could not process {image_path.name}: {error}")

    print(f"Created {created} heatmaps in {OUTPUT_DIR}")
    return created


if __name__ == "__main__":
    create_heatmaps()
