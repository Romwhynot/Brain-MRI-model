"""Add non-duplicate MRI images from a ZIP archive to the Test dataset.

Example (ZIP paths relative to the main Brain tumor folder):
    python test_preparing.py "YOUR_DATASET_ZIP_NAME.zip"

The ZIP is read directly without unpacking it in full. Exact SHA-256 matches
against train/, validation/, the existing Test/, and other ZIP entries are
excluded. Accepted images are added under the canonical four class folders.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import tempfile
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = next(
    (parent for parent in SCRIPT_DIR.parents if (parent / "BrainTumor.py").is_file()),
    SCRIPT_DIR.parent.parent,
)
TRAIN_DIR = PROJECT_DIR / "train"
VALIDATION_DIR = PROJECT_DIR / "validation"
TEST_DIR = SCRIPT_DIR / "Test"
CLASS_NAMES = ("glioma", "meningioma", "notumor", "pituitary")
CLASS_ALIASES = {
    "glioma": "glioma",
    "glioma_tumor": "glioma",
    "meningioma": "meningioma",
    "meningioma_tumor": "meningioma",
    "notumor": "notumor",
    "no_tumor": "notumor",
    "no-tumor": "notumor",
    "healthy": "notumor",
    "pituitary": "pituitary",
    "pituitary_tumor": "pituitary",
}
IMAGE_EXTENSION_PATTERN = re.compile(r"\.(?:jpg|jpeg|png|bmp|webp|tif|tiff)\Z", re.IGNORECASE)
CHUNK_SIZE = 1024 * 1024


@dataclass(frozen=True)
class ArchiveImage:
    info: ZipInfo
    class_name: str


def resolve_archive(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def hash_stream(stream) -> str:
    digest = sha256()
    while chunk := stream.read(CHUNK_SIZE):
        digest.update(chunk)
    return digest.hexdigest()


def class_from_member(info: ZipInfo) -> str | None:
    """Find a recognized class directory anywhere in an archive member path."""
    parts = PurePosixPath(info.filename.replace("\\", "/")).parts
    matches = [CLASS_ALIASES[part.casefold()] for part in parts if part.casefold() in CLASS_ALIASES]
    if not matches:
        return None
    if len(set(matches)) > 1:
        raise ValueError(f"More than one class folder in ZIP path: {info.filename}")
    return matches[0]


def add_directory_hashes(
    root: Path,
    known_hashes: dict[str, str | None],
    counts: Counter,
) -> set[str]:
    """Add image hashes from a split or existing Test folder."""
    found_hashes: set[str] = set()
    for class_dir in root.iterdir():
        if not os.path.isdir(str(class_dir)):
            continue
        class_name = CLASS_ALIASES.get(class_dir.name.lower())
        if class_name is None:
            continue
        for image_path in class_dir.rglob("*"):
            if not image_path.is_file() or IMAGE_EXTENSION_PATTERN.fullmatch(image_path.suffix) is None:
                continue
            try:
                with open(image_path, "rb") as stream:
                    digest = hash_stream(stream)
            except OSError as error:
                print(f"Warning: could not read {image_path}: {error}")
                continue
            found_hashes.add(digest)
            previous = known_hashes.get(digest)
            if digest in known_hashes and previous != class_name:
                known_hashes[digest] = None
            else:
                known_hashes[digest] = class_name
            counts[class_name] += 1
    return found_hashes


def scan_archive(archive_path: Path) -> tuple[dict[str, list[ArchiveImage]], int, int]:
    """Group archive images by SHA-256 and report unreadable/unrecognized items."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"ZIP file not found: {archive_path}")

    grouped: dict[str, list[ArchiveImage]] = defaultdict(list)
    image_entries = 0
    ignored_entries = 0
    with ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if info.is_dir() or IMAGE_EXTENSION_PATTERN.fullmatch(Path(info.filename).suffix) is None:
                continue
            class_name = class_from_member(info)
            if class_name is None:
                ignored_entries += 1
                continue
            image_entries += 1
            with archive.open(info) as stream:
                digest = hash_stream(stream)
            grouped[digest].append(ArchiveImage(info, class_name))
    if image_entries == 0:
        raise ValueError(f"No labeled images with the expected four classes found in {archive_path.name}")
    return grouped, image_entries, ignored_entries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive",
        help="ZIP path; relative paths are resolved from the main Brain tumor folder",
    )
    args = parser.parse_args()
    archive_path = resolve_archive(args.archive)

    missing_splits = [path for path in (TRAIN_DIR, VALIDATION_DIR) if not path.is_dir()]
    if missing_splits:
        raise FileNotFoundError(
            "Cannot filter the Test images because these prepared split folders are missing: "
            + ", ".join(str(path) for path in missing_splits)
            + ". Prepare or restore train/ and validation/ first."
        )
    if not TEST_DIR.is_dir():
        raise FileNotFoundError(f"Existing Test folder not found: {TEST_DIR}")

    known_hashes: dict[str, str | None] = {}
    split_counts: Counter = Counter()
    split_hashes: set[str] = set()
    for split_dir in (TRAIN_DIR, VALIDATION_DIR):
        split_hashes.update(add_directory_hashes(split_dir, known_hashes, split_counts))

    test_counts_before: Counter = Counter()
    add_directory_hashes(TEST_DIR, known_hashes, test_counts_before)

    print(f"Scanning ZIP: {archive_path}")
    grouped, source_images, ignored_entries = scan_archive(archive_path)

    accepted: list[ArchiveImage] = []
    duplicate_train_validation = 0
    duplicate_existing_test = 0
    duplicate_inside_zip = 0
    conflicting_groups = 0
    for digest, copies in grouped.items():
        if len({item.class_name for item in copies}) > 1:
            conflicting_groups += 1
            continue
        if digest in known_hashes:
            matching_class = known_hashes[digest]
            if matching_class is not None and matching_class != copies[0].class_name:
                conflicting_groups += 1
            elif digest in split_hashes:
                duplicate_train_validation += 1
            else:
                duplicate_existing_test += 1
            continue
        # Identical copies within this ZIP are represented by one grouped row.
        duplicate_inside_zip += max(0, len(copies) - 1)
        accepted.append(copies[0])

    added_counts: Counter = Counter()
    with tempfile.TemporaryDirectory(prefix="test_prepare_", dir=SCRIPT_DIR) as temporary:
        stage = Path(temporary)
        with ZipFile(archive_path) as archive:
            for item in accepted:
                output_dir = Path(os.path.join(str(stage), item.class_name))
                output_dir.mkdir(parents=True, exist_ok=True)
                suffix = Path(item.info.filename).suffix
                output_path = Path(
                    os.path.join(str(output_dir), f"{uuid.uuid4().hex}{suffix}")
                )
                with archive.open(item.info) as source, output_path.open("wb") as target:
                    while chunk := source.read(CHUNK_SIZE):
                        target.write(chunk)
                added_counts[item.class_name] += 1

        # The staged files are complete before any are added to the existing Test set.
        for class_name in CLASS_NAMES:
            staged_class = stage / class_name
            if not staged_class.exists():
                continue
            destination = TEST_DIR / class_name
            destination.mkdir(parents=True, exist_ok=True)
            for staged_file in staged_class.iterdir():
                shutil.move(str(staged_file), str(destination / staged_file.name))

    print("\nFiltering summary")
    print(f"Labeled image entries in ZIP: {source_images}")
    print(f"Ignored supported images without a recognized class folder: {ignored_entries}")
    print(f"Exact duplicates found in train/validation: {duplicate_train_validation}")
    print(f"Exact duplicates already in Test: {duplicate_existing_test}")
    print(f"Repeated image entries inside ZIP (one copy kept at most): {duplicate_inside_zip}")
    print(f"Conflicting-label duplicate groups skipped: {conflicting_groups}")
    print(f"New images added to Test: {sum(added_counts.values())}")
    print("\nTest class counts after adding:")
    for class_name in CLASS_NAMES:
        print(
            f"  {class_name}: {test_counts_before[class_name]} + "
            f"{added_counts[class_name]} = {test_counts_before[class_name] + added_counts[class_name]}"
        )
    print(f"Test folder: {TEST_DIR}")


if __name__ == "__main__":
    main()
