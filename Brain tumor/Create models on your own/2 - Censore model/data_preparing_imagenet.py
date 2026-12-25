"""Prepare a small, class-disjoint ImageNet train/validation sample from ZIP."""

from __future__ import annotations

import os
import random
import re
import shutil
import tempfile
from collections import defaultdict
from zipfile import ZipFile, ZipInfo


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
ZIP_PATH = os.path.join(PROJECT_DIR, "stable-imagenet1k.zip")
TRAIN_OUTPUT = os.path.join(PROJECT_DIR, "train_imagenet")
VALIDATION_OUTPUT = os.path.join(PROJECT_DIR, "validation_imagenet")

CONFIG = {
    "number_of_classes": 100,
    "images_per_class": 10,
    "validation_classes": 15,
    "seed": 42,
}

IMAGE_EXTENSION_PATTERN = re.compile(
    r"\.(?:jpg|jpeg|png|bmp|webp|tif|tiff)\Z", re.IGNORECASE
)
CLASS_FOLDER_PATTERN = re.compile(r"^(\d{3})_.+")
CHUNK_SIZE = 1024 * 1024


def find_imagenet_class(info: ZipInfo) -> tuple[int, str] | None:
    """Return the numeric class id and folder name from an archive member."""
    if info.is_dir() or IMAGE_EXTENSION_PATTERN.fullmatch(os.path.splitext(info.filename)[1]) is None:
        return None

    parts = info.filename.replace("\\", "/").split("/")
    try:
        root_index = parts.index("imagenet1k")
    except ValueError:
        return None
    if root_index + 2 >= len(parts):
        return None

    class_folder = parts[root_index + 1]
    match = CLASS_FOLDER_PATTERN.match(class_folder)
    if match is None:
        return None
    return int(match.group(1)), class_folder


def copy_zip_member(archive: ZipFile, info: ZipInfo, destination: str) -> None:
    """Copy one selected ZIP member without extracting the whole archive."""
    with archive.open(info) as source, open(destination, "wb") as target:
        while True:
            chunk = source.read(CHUNK_SIZE)
            if not chunk:
                break
            target.write(chunk)


def main() -> None:
    if not os.path.isfile(ZIP_PATH):
        raise FileNotFoundError(f"ImageNet ZIP not found: {ZIP_PATH}")

    existing_outputs = [
        output for output in (TRAIN_OUTPUT, VALIDATION_OUTPUT) if os.path.exists(output)
    ]
    if existing_outputs:
        raise FileExistsError(
            "Output folder(s) already exist; move or rename them before preparing again: "
            + ", ".join(existing_outputs)
        )

    members_by_class: dict[int, list[ZipInfo]] = defaultdict(list)
    folder_names: dict[int, str] = {}
    print(f"Reading ZIP index: {ZIP_PATH}")
    with ZipFile(ZIP_PATH) as archive:
        for info in archive.infolist():
            parsed = find_imagenet_class(info)
            if parsed is None:
                continue
            class_index, folder_name = parsed
            previous_name = folder_names.get(class_index)
            if previous_name is not None and previous_name != folder_name:
                raise ValueError(
                    f"Archive has two folder names for class index {class_index:03d}: "
                    f"{previous_name!r} and {folder_name!r}"
                )
            folder_names[class_index] = folder_name
            members_by_class[class_index].append(info)

        required_classes = int(CONFIG["number_of_classes"])
        required_images = int(CONFIG["images_per_class"])
        available_classes = sorted(members_by_class)
        if len(available_classes) < required_classes:
            raise ValueError(
                f"ZIP contains only {len(available_classes)} recognized class folders; "
                f"{required_classes} are required."
            )

        rng = random.Random(int(CONFIG["seed"]))
        selected_classes = rng.sample(available_classes, required_classes)
        too_small = [
            class_index
            for class_index in selected_classes
            if len(members_by_class[class_index]) < required_images
        ]
        if too_small:
            formatted = ", ".join(f"{index:03d}" for index in too_small)
            raise ValueError(
                f"Selected class folder(s) have fewer than {required_images} images: {formatted}"
            )

        validation_count = int(CONFIG["validation_classes"])
        if not 0 < validation_count < required_classes:
            raise ValueError("validation_classes must be between 1 and number_of_classes - 1.")
        validation_classes = set(rng.sample(selected_classes, validation_count))
        train_classes = set(selected_classes) - validation_classes

        with tempfile.TemporaryDirectory(prefix="imagenet_prepare_", dir=PROJECT_DIR) as temporary:
            staged_train = os.path.join(temporary, "train_imagenet")
            staged_validation = os.path.join(temporary, "validation_imagenet")
            os.makedirs(staged_train)
            os.makedirs(staged_validation)

            for class_index in sorted(selected_classes):
                source_images = members_by_class[class_index]
                chosen_images = rng.sample(source_images, required_images)
                split_root = staged_validation if class_index in validation_classes else staged_train
                output_class = os.path.join(split_root, f"{class_index:03d}")
                os.makedirs(output_class)

                for image_number, info in enumerate(chosen_images, start=1):
                    source_name = info.filename.replace("\\", "/").rsplit("/", 1)[-1]
                    output_name = f"{class_index:03d}_{image_number:02d}_{source_name}"
                    destination = os.path.join(output_class, output_name)
                    copy_zip_member(archive, info, destination)

            # Publish the prepared directories only after every chosen image was copied.
            shutil.move(staged_train, TRAIN_OUTPUT)
            shutil.move(staged_validation, VALIDATION_OUTPUT)

    print("\nFinished preparing the ImageNet sample")
    print(f"Selected class folders: {required_classes}")
    print(f"Images per folder: {required_images}")
    print(f"Total images: {required_classes * required_images}")
    print(
        f"Train: {len(train_classes)} folders, "
        f"{len(train_classes) * required_images} images -> {TRAIN_OUTPUT}"
    )
    print(
        f"Validation: {len(validation_classes)} folders, "
        f"{len(validation_classes) * required_images} images -> {VALIDATION_OUTPUT}"
    )
    print("Selected class folder indices:")
    print("  train: " + ", ".join(f"{index:03d}" for index in sorted(train_classes)))
    print(
        "  validation: "
        + ", ".join(f"{index:03d}" for index in sorted(validation_classes))
    )


if __name__ == "__main__":
    main()
