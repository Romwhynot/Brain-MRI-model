"""Prepare the yes/no tumor dataset from brain-tumor.zip.

Only images from the archive's "2 classes/yes" and "2 classes/no" folders
are used. Exact byte-identical duplicates are removed before a stratified,
random 85/15 train/validation split is created.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import shutil
import tempfile
import uuid
from collections import Counter, defaultdict
from typing import TypedDict
from zipfile import ZipFile, ZipInfo


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
ZIP_PATH = os.path.join(PROJECT_DIR, "brain-tumor.zip")
TRAIN_OUTPUT = os.path.join(PROJECT_DIR, "train_tumor")
VALIDATION_OUTPUT = os.path.join(PROJECT_DIR, "validation_tumor")
CLASS_NAMES = ("yes", "no")
IMAGE_EXTENSION_PATTERN = re.compile(
    r"\.(?:jpg|jpeg|png|bmp|webp|tif|tiff)\Z", re.IGNORECASE
)
CHUNK_SIZE = 1024 * 1024


class TumorConfig(TypedDict):
    validation_fraction: float
    seed: int


CONFIG: TumorConfig = {
    "validation_fraction": 0.15,
    "seed": 42,
}


def get_class_name(info: ZipInfo) -> str | None:
    """Return yes/no only for image files directly inside those class folders."""
    if info.is_dir() or IMAGE_EXTENSION_PATTERN.fullmatch(os.path.splitext(info.filename)[1]) is None:
        return None
    parts = info.filename.replace("\\", "/").split("/")
    if len(parts) < 3 or parts[-2] not in CLASS_NAMES or parts[-3] != "2 classes":
        return None
    return parts[-2]


def hash_member(archive: ZipFile, info: ZipInfo) -> str:
    digest = hashlib.sha256()
    with archive.open(info) as stream:
        while True:
            chunk = stream.read(CHUNK_SIZE)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def copy_member(archive: ZipFile, info: ZipInfo, destination: str) -> None:
    with archive.open(info) as source, open(destination, "wb") as target:
        while True:
            chunk = source.read(CHUNK_SIZE)
            if not chunk:
                break
            target.write(chunk)


def main() -> None:
    if not os.path.isfile(ZIP_PATH):
        raise FileNotFoundError(f"Tumor dataset ZIP not found: {ZIP_PATH}")

    existing_outputs = [
        path for path in (TRAIN_OUTPUT, VALIDATION_OUTPUT) if os.path.exists(path)
    ]
    if existing_outputs:
        raise FileExistsError(
            "Output folder(s) already exist; move or rename them before preparing again: "
            + ", ".join(existing_outputs)
        )

    samples_by_hash: dict[str, list[tuple[str, ZipInfo]]] = defaultdict(list)
    source_counts: Counter = Counter()
    with ZipFile(ZIP_PATH) as archive:
        image_members = []
        for info in archive.infolist():
            class_name = get_class_name(info)
            if class_name is not None:
                image_members.append((class_name, info))
        if not image_members:
            raise ValueError("No images found in the ZIP's 2 classes/yes or 2 classes/no folders.")

        print(f"Scanning {len(image_members)} yes/no images from: {ZIP_PATH}")
        for position, (class_name, info) in enumerate(image_members, start=1):
            digest = hash_member(archive, info)
            samples_by_hash[digest].append((class_name, info))
            source_counts[class_name] += 1
            if position % 500 == 0 or position == len(image_members):
                print(f"  hashed {position}/{len(image_members)} images")

        unique_by_class: dict[str, list[ZipInfo]] = {name: [] for name in CLASS_NAMES}
        duplicate_entries_removed = 0
        conflicting_groups = 0
        conflicting_entries = 0
        for copies in samples_by_hash.values():
            labels = {class_name for class_name, _ in copies}
            if len(labels) > 1:
                # The same bytes have contradictory labels; exclude every copy.
                conflicting_groups += 1
                conflicting_entries += len(copies)
                continue
            class_name = copies[0][0]
            unique_by_class[class_name].append(copies[0][1])
            duplicate_entries_removed += len(copies) - 1

        rng = random.Random(int(CONFIG["seed"]))
        split_members: dict[str, dict[str, list[ZipInfo]]] = {
            "train": {name: [] for name in CLASS_NAMES},
            "validation": {name: [] for name in CLASS_NAMES},
        }
        for class_name in CLASS_NAMES:
            unique_samples = unique_by_class[class_name]
            rng.shuffle(unique_samples)
            validation_count = int(round(len(unique_samples) * float(CONFIG["validation_fraction"])))
            if len(unique_samples) > 1:
                validation_count = min(max(validation_count, 1), len(unique_samples) - 1)
            else:
                validation_count = 0
            split_members["validation"][class_name] = unique_samples[:validation_count]
            split_members["train"][class_name] = unique_samples[validation_count:]

        final_counts: Counter = Counter()
        with tempfile.TemporaryDirectory(prefix="tumor_prepare_", dir=PROJECT_DIR) as temporary:
            staged_train = os.path.join(temporary, "train_tumor")
            staged_validation = os.path.join(temporary, "validation_tumor")
            for split_dir in (staged_train, staged_validation):
                for class_name in CLASS_NAMES:
                    os.makedirs(os.path.join(split_dir, class_name))

            for split_name, staged_root in (
                ("train", staged_train),
                ("validation", staged_validation),
            ):
                for class_name in CLASS_NAMES:
                    output_class = os.path.join(staged_root, class_name)
                    for info in split_members[split_name][class_name]:
                        extension = os.path.splitext(info.filename)[1]
                        output_name = f"{uuid.uuid4().hex}{extension}"
                        copy_member(archive, info, os.path.join(output_class, output_name))
                        final_counts[(split_name, class_name)] += 1

            shutil.move(staged_train, TRAIN_OUTPUT)
            shutil.move(staged_validation, VALIDATION_OUTPUT)

    print("\nTumor dataset preparation complete")
    print(f"Images read: {len(image_members)}")
    print(f"Source yes: {source_counts['yes']}; source no: {source_counts['no']}")
    print(f"Exact duplicate entries removed: {duplicate_entries_removed}")
    print(
        f"Conflicting-label duplicate groups excluded: {conflicting_groups} "
        f"({conflicting_entries} images)"
    )
    for class_name in CLASS_NAMES:
        train_count = final_counts[("train", class_name)]
        validation_count = final_counts[("validation", class_name)]
        print(
            f"{class_name}: total={train_count + validation_count}, "
            f"train={train_count}, validation={validation_count}"
        )
    total_train = sum(final_counts[("train", name)] for name in CLASS_NAMES)
    total_validation = sum(final_counts[("validation", name)] for name in CLASS_NAMES)
    print(f"Total train images: {total_train}")
    print(f"Total validation images: {total_validation}")
    print(f"Output folders: {TRAIN_OUTPUT} and {VALIDATION_OUTPUT}")


if __name__ == "__main__":
    main()
