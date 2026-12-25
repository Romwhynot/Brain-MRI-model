"""Prepare train/validation from two ZIPs without hardcoding their filenames.

Usage from this folder:
    python data_preparing_bones.py "PATH_TO_ZIP_1" "PATH_TO_ZIP_2"

Relative ZIP paths are resolved from the main Brain tumor project folder.
The ZIPs are read in place; they are not fully extracted first.
"""

from __future__ import annotations

import argparse
import random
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
OUTPUT_DIRS = {
    "train": PROJECT_DIR / "train",
    "validation": PROJECT_DIR / "validation",
}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
CHUNK_SIZE = 1024 * 1024
SEED = 42
SPLIT_ALIASES = {
    "train": {"train", "training"},
    "validation": {"test", "testing", "validation", "valid", "val"},
}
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
CLASS_NAMES = ("glioma", "meningioma", "notumor", "pituitary")


@dataclass(frozen=True)
class Sample:
    archive_path: Path
    info: ZipInfo
    split: str
    class_name: str


def hash_stream(stream) -> str:
    digest = sha256()
    while chunk := stream.read(CHUNK_SIZE):
        digest.update(chunk)
    return digest.hexdigest()


def resolve_archive(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_DIR / path).resolve()


def parse_member(info: ZipInfo) -> tuple[str, str] | None:
    """Read a recognized split and class, ignoring archive wrapper folders."""
    parts = PurePosixPath(info.filename.replace("\\", "/")).parts
    split_index = next(
        (
            index for index, part in enumerate(parts)
            if any(part.casefold() in aliases for aliases in SPLIT_ALIASES.values())
        ),
        None,
    )
    if split_index is None or split_index + 2 >= len(parts):
        return None

    split_component = parts[split_index].casefold()
    split = next(name for name, aliases in SPLIT_ALIASES.items() if split_component in aliases)
    class_name = CLASS_ALIASES.get(parts[split_index + 1].casefold())
    if class_name is None:
        raise ValueError(f"Unrecognized class folder in ZIP path: {info.filename}")
    return split, class_name


def inspect_archive(archive_path: Path) -> tuple[list[tuple[str, str, str, ZipInfo]], Counter]:
    """Return (hash, split, class, member) rows and image counts per split/class."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"ZIP file not found: {archive_path}")
    rows = []
    counts = Counter()
    with ZipFile(archive_path) as archive:
        for info in archive.infolist():
            if info.is_dir() or Path(info.filename).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            parsed = parse_member(info)
            if parsed is None:
                continue
            split, class_name = parsed
            with archive.open(info) as stream:
                digest = hash_stream(stream)
            rows.append((digest, split, class_name, info))
            counts[(split, class_name)] += 1
    if not rows:
        raise ValueError(f"No supported Training/Testing images found in {archive_path.name}")
    return rows, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archives",
        nargs=2,
        metavar=("OLD_ZIP", "NEW_ZIP"),
        help="paths to the two source ZIP files; filenames are not fixed in this script",
    )
    args = parser.parse_args()
    archive_paths = [resolve_archive(value) for value in args.archives]
    if archive_paths[0] == archive_paths[1]:
        raise ValueError("Pass two different ZIP files.")
    existing = [path for path in OUTPUT_DIRS.values() if path.exists()]
    if existing:
        raise FileExistsError(
            "Output train/validation folder(s) already exist. Move or rename them before rebuilding: "
            + ", ".join(str(path) for path in existing)
        )

    groups: dict[str, list[Sample]] = defaultdict(list)
    total_entries = 0
    for archive_path in archive_paths:
        print(f"Scanning {archive_path.name}...")
        rows, counts = inspect_archive(archive_path)
        total_entries += len(rows)
        source_train_count = sum(counts[("train", name)] for name in CLASS_NAMES)
        source_validation_count = sum(counts[("validation", name)] for name in CLASS_NAMES)
        print(
            f"  source split counts: train={source_train_count}, "
            f"test/validation={source_validation_count}"
        )
        for digest, split, class_name, info in rows:
            groups[digest].append(Sample(archive_path, info, split, class_name))

    selected: dict[str, list[Sample]] = {"train": [], "validation": []}
    duplicate_entries = total_entries - len(groups)
    conflicting_label_groups = 0
    for copies in groups.values():
        labels = {sample.class_name for sample in copies}
        if len(labels) > 1:
            # Identical image bytes with different labels are ambiguous; exclude them all.
            conflicting_label_groups += 1
            continue
        # If an exact duplicate spans train and test, keep only its validation copy.
        split = "validation" if any(sample.split == "validation" for sample in copies) else "train"
        split_copies = [sample for sample in copies if sample.split == split]
        split_copies.sort(key=lambda sample: (sample.archive_path.name.casefold(), sample.info.filename.casefold()))
        selected[split].append(split_copies[0])

    rng = random.Random(SEED)
    counts = Counter()
    with tempfile.TemporaryDirectory(prefix="dataset_prepare_", dir=SCRIPT_DIR) as temporary:
        stage = Path(temporary)
        for split in ("train", "validation"):
            by_class: dict[str, list[Sample]] = defaultdict(list)
            for sample in selected[split]:
                by_class[sample.class_name].append(sample)
            for class_name in CLASS_NAMES:
                samples = by_class[class_name]
                rng.shuffle(samples)
                class_dir = stage / split / class_name
                class_dir.mkdir(parents=True, exist_ok=True)
                for sample in samples:
                    filename = f"{uuid.uuid4().hex}{Path(sample.info.filename).suffix.lower()}"
                    with ZipFile(sample.archive_path) as archive:
                        with archive.open(sample.info) as source, (class_dir / filename).open("wb") as target:
                            shutil.copyfileobj(source, target, length=CHUNK_SIZE)
                    counts[(split, class_name)] += 1

        # Publish completed folders only after both splits were prepared successfully.
        for split, destination in OUTPUT_DIRS.items():
            shutil.move(str(stage / split), str(destination))

    print(f"\nImage entries read from both ZIPs: {total_entries}")
    print(f"Exact duplicate entries removed: {duplicate_entries}")
    print(f"Conflicting-label duplicate groups excluded: {conflicting_label_groups}")
    print("\nFinal images by split and class:")
    for split in ("train", "validation"):
        total = sum(counts[(split, class_name)] for class_name in CLASS_NAMES)
        print(f"{split}: {total}")
        for class_name in CLASS_NAMES:
            print(f"  {class_name}: {counts[(split, class_name)]}")
    print(f"Output: {OUTPUT_DIRS['train']} and {OUTPUT_DIRS['validation']}")
    print(f"Shuffle seed: {SEED}")


if __name__ == "__main__":
    main()
