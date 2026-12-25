"""Deduplicate HBFMID images and make randomized train/validation folders.

Requires Pillow and NumPy. It reads only images under train/images, valid/images,
and test/images from the ZIP; label files are ignored. Images are not extracted
until duplicate filtering and the randomized split have been completed.
"""

from __future__ import annotations

import hashlib
import os
import random
import re
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from math import cos, pi, sqrt
from typing import TypedDict
from zipfile import ZipFile, ZipInfo

try:
    import numpy as np
    from PIL import Image, ImageOps, UnidentifiedImageError
except ImportError as import_error:
    raise SystemExit(
        "This script requires Pillow and NumPy. Install them with: pip install pillow numpy"
    ) from import_error


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(os.path.dirname(SCRIPT_DIR))
ZIP_PATH = os.path.join(PROJECT_DIR, "human-bone-fractures-image-dataset-hbfmid.zip")
TRAIN_OUTPUT = os.path.join(PROJECT_DIR, "train_bones")
VALIDATION_OUTPUT = os.path.join(PROJECT_DIR, "validation_bones")

class BoneConfig(TypedDict):
    validation_fraction: float
    seed: int
    phash_max_distance: int
    crop_scales: tuple[float, ...]


CONFIG: BoneConfig = {
    "validation_fraction": 0.15,
    "seed": 42,
    # Hamming distance on a 63-bit perceptual hash. Lower is stricter.
    "phash_max_distance": 6,
    # Check the full image and center crops to catch resized/zoomed copies.
    "crop_scales": (1.0, 0.9, 0.8, 0.7),
}

IMAGE_EXTENSION_PATTERN = re.compile(
    r"\.(?:jpg|jpeg|png|bmp|webp|tif|tiff)\Z", re.IGNORECASE
)
SPLIT_NAMES = {"train", "valid", "validation", "test"}
IMAGE_FOLDER_NAME = "images"
CHUNK_SIZE = 1024 * 1024


def make_dct_basis(size: int = 32):
    basis = np.zeros((size, size), dtype=np.float32)
    for frequency in range(size):
        scale = sqrt(1.0 / size) if frequency == 0 else sqrt(2.0 / size)
        for position in range(size):
            basis[frequency, position] = scale * cos(
                pi * (2 * position + 1) * frequency / (2 * size)
            )
    return basis


DCT_BASIS = make_dct_basis()


def perceptual_hash(image) -> int:
    """Compute a 63-bit DCT pHash for a PIL image."""
    resized = image.resize((32, 32), Image.Resampling.LANCZOS)
    pixels = np.asarray(resized, dtype=np.float32)
    coefficients = DCT_BASIS @ pixels @ DCT_BASIS.T
    low_frequency = coefficients[:8, :8].reshape(-1)
    median_value = float(np.median(low_frequency[1:]))
    result = 0
    for coefficient in low_frequency[1:]:
        result = (result << 1) | int(float(coefficient) > median_value)
    return result


def image_fingerprints(image) -> tuple[int, ...]:
    """Return orientation-invariant pHashes at several crop scales."""
    grayscale = ImageOps.grayscale(image)
    width, height = grayscale.size
    fingerprints = []
    for scale in CONFIG["crop_scales"]:
        crop_width = max(1, int(width * scale))
        crop_height = max(1, int(height * scale))
        left = (width - crop_width) // 2
        top = (height - crop_height) // 2
        crop = grayscale.crop((left, top, left + crop_width, top + crop_height))
        mirrored = ImageOps.mirror(crop)
        orientations = (
            crop,
            crop.transpose(Image.Transpose.ROTATE_90),
            crop.transpose(Image.Transpose.ROTATE_180),
            crop.transpose(Image.Transpose.ROTATE_270),
            mirrored,
            mirrored.transpose(Image.Transpose.ROTATE_90),
            mirrored.transpose(Image.Transpose.ROTATE_180),
            mirrored.transpose(Image.Transpose.ROTATE_270),
        )
        fingerprints.append(min(perceptual_hash(variant) for variant in orientations))
    return tuple(fingerprints)


def hamming_distance(first: int, second: int) -> int:
    return (first ^ second).bit_count()


class DisjointSet:
    def __init__(self, size: int) -> None:
        self.parents = list(range(size))
        self.ranks = [0] * size

    def find(self, value: int) -> int:
        while self.parents[value] != value:
            self.parents[value] = self.parents[self.parents[value]]
            value = self.parents[value]
        return value

    def union(self, first: int, second: int) -> None:
        first_root = self.find(first)
        second_root = self.find(second)
        if first_root == second_root:
            return
        if self.ranks[first_root] < self.ranks[second_root]:
            first_root, second_root = second_root, first_root
        self.parents[second_root] = first_root
        if self.ranks[first_root] == self.ranks[second_root]:
            self.ranks[first_root] += 1


class BKNode:
    def __init__(self, value: int, image_index: int) -> None:
        self.value = value
        self.image_indices = {image_index}
        self.children: dict[int, BKNode] = {}


class BKTree:
    """BK-tree for finding nearby perceptual hashes efficiently."""

    def __init__(self) -> None:
        self.root: BKNode | None = None

    def add(self, value: int, image_index: int) -> None:
        if self.root is None:
            self.root = BKNode(value, image_index)
            return
        node = self.root
        while True:
            distance = hamming_distance(value, node.value)
            if distance == 0:
                node.image_indices.add(image_index)
                return
            child = node.children.get(distance)
            if child is None:
                node.children[distance] = BKNode(value, image_index)
                return
            node = child

    def find_near(self, value: int, radius: int) -> set[int]:
        found: set[int] = set()
        pending = [self.root] if self.root is not None else []
        while pending:
            node = pending.pop()
            distance = hamming_distance(value, node.value)
            if distance <= radius:
                found.update(node.image_indices)
            lower = distance - radius
            upper = distance + radius
            for edge_distance, child in node.children.items():
                if lower <= edge_distance <= upper:
                    pending.append(child)
        return found


@dataclass(frozen=True)
class ImageEntry:
    info: ZipInfo
    source_split: str
    exact_hash: str
    fingerprints: tuple[int, ...]


def source_split_and_image(info: ZipInfo) -> str | None:
    if info.is_dir() or IMAGE_EXTENSION_PATTERN.fullmatch(os.path.splitext(info.filename)[1]) is None:
        return None
    parts = info.filename.replace("\\", "/").split("/")
    for index, part in enumerate(parts[:-1]):
        if part in SPLIT_NAMES and index + 1 < len(parts) and parts[index + 1] == IMAGE_FOLDER_NAME:
            return "validation" if part in {"valid", "validation"} else part
    return None


def read_image_entry(archive: ZipFile, info: ZipInfo, source_split: str) -> ImageEntry:
    data = archive.read(info)
    exact_hash = hashlib.sha256(data).hexdigest()
    with Image.open(BytesIO(data)) as opened_image:
        image = opened_image.convert("L")
        fingerprints = image_fingerprints(image)
    return ImageEntry(info, source_split, exact_hash, fingerprints)


def copy_member(archive: ZipFile, info: ZipInfo, destination: str) -> None:
    with archive.open(info) as source, open(destination, "wb") as target:
        while True:
            chunk = source.read(CHUNK_SIZE)
            if not chunk:
                break
            target.write(chunk)


def main() -> None:
    if not os.path.isfile(ZIP_PATH):
        raise FileNotFoundError(f"Bone dataset ZIP not found: {ZIP_PATH}")

    existing = [path for path in (TRAIN_OUTPUT, VALIDATION_OUTPUT) if os.path.exists(path)]
    if existing:
        raise FileExistsError(
            "Output folder(s) already exist; move or rename them before preparing again: "
            + ", ".join(existing)
        )

    entries: list[ImageEntry] = []
    source_counts: Counter = Counter()
    unreadable = 0
    print(f"Scanning bone image ZIP: {ZIP_PATH}")
    with ZipFile(ZIP_PATH) as archive:
        image_members = []
        for info in archive.infolist():
            source_split = source_split_and_image(info)
            if source_split is not None:
                image_members.append((info, source_split))

        if not image_members:
            raise ValueError("No images found under train/images, valid/images, or test/images.")
        print(f"Found {len(image_members)} image entries. Calculating exact and perceptual hashes...")

        for position, (info, source_split) in enumerate(image_members, start=1):
            try:
                entries.append(read_image_entry(archive, info, source_split))
                source_counts[source_split] += 1
            except (OSError, UnidentifiedImageError, ValueError) as image_error:
                unreadable += 1
                print(f"Skipping unreadable image {info.filename}: {image_error}")
            if position % 200 == 0 or position == len(image_members):
                print(f"  inspected {position}/{len(image_members)}")

        if not entries:
            raise ValueError("No readable image files were found in the ZIP.")

        disjoint = DisjointSet(len(entries))
        exact_first_seen: dict[str, int] = {}
        for image_index, entry in enumerate(entries):
            previous = exact_first_seen.get(entry.exact_hash)
            if previous is None:
                exact_first_seen[entry.exact_hash] = image_index
            else:
                disjoint.union(previous, image_index)

        tree = BKTree()
        threshold = int(CONFIG["phash_max_distance"])
        print("Checking transformed near-duplicates...")
        for image_index, entry in enumerate(entries):
            matching_images: set[int] = set()
            for fingerprint in entry.fingerprints:
                matching_images.update(tree.find_near(fingerprint, threshold))
            for previous_index in matching_images:
                disjoint.union(image_index, previous_index)
            for fingerprint in entry.fingerprints:
                tree.add(fingerprint, image_index)
            if (image_index + 1) % 200 == 0 or image_index + 1 == len(entries):
                print(f"  compared {image_index + 1}/{len(entries)}")

        groups: dict[int, list[int]] = defaultdict(list)
        for image_index in range(len(entries)):
            groups[disjoint.find(image_index)].append(image_index)

        rng = random.Random(int(CONFIG["seed"]))
        representatives = [rng.choice(group) for group in groups.values()]
        rng.shuffle(representatives)
        validation_count = int(round(len(representatives) * float(CONFIG["validation_fraction"])))
        validation_count = min(max(validation_count, 1), max(len(representatives) - 1, 1))
        validation_indices = set(representatives[:validation_count])
        train_indices = representatives[validation_count:]

        with tempfile.TemporaryDirectory(prefix="bones_prepare_", dir=PROJECT_DIR) as temporary:
            staged_train = os.path.join(temporary, "train_bones")
            staged_validation = os.path.join(temporary, "validation_bones")
            os.makedirs(staged_train)
            os.makedirs(staged_validation)
            final_counts = Counter()

            for split_name, selected_indices, output_dir in (
                ("train", train_indices, staged_train),
                ("validation", list(validation_indices), staged_validation),
            ):
                for sequence, image_index in enumerate(selected_indices, start=1):
                    entry = entries[image_index]
                    extension = os.path.splitext(entry.info.filename)[1]
                    output_name = f"bone_{sequence:05d}{extension}"
                    copy_member(archive, entry.info, os.path.join(output_dir, output_name))
                    final_counts[split_name] += 1

            shutil.move(staged_train, TRAIN_OUTPUT)
            shutil.move(staged_validation, VALIDATION_OUTPUT)

    total_images = len(entries)
    unique_images = len(groups)
    removed_images = total_images - unique_images
    exact_unique_count = len(exact_first_seen)
    exact_duplicates_removed = total_images - exact_unique_count
    transformed_duplicates_removed = exact_unique_count - unique_images
    print("\nBone dataset preparation complete")
    print(f"Images read: {total_images}")
    print(
        "Source images by split: "
        + ", ".join(f"{name}={source_counts[name]}" for name in ("train", "validation", "test"))
    )
    print(f"Unreadable images skipped: {unreadable}")
    print(f"Exact duplicate images removed: {exact_duplicates_removed}")
    print(f"Near-duplicate images removed by perceptual hash: {transformed_duplicates_removed}")
    print(f"Unique images remaining: {unique_images}")
    print(f"Total duplicates removed: {removed_images}")
    print(
        f"Train: {final_counts['train']} images "
        f"({final_counts['train'] / unique_images:.1%}) -> {TRAIN_OUTPUT}"
    )
    print(
        f"Validation: {final_counts['validation']} images "
        f"({final_counts['validation'] / unique_images:.1%}) -> {VALIDATION_OUTPUT}"
    )
    print(
        "Near-duplicate filtering is perceptual, so inspect borderline matches if a strict "
        "zero-leakage split is required."
    )


if __name__ == "__main__":
    main()
