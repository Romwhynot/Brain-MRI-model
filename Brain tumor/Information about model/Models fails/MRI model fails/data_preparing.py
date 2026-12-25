"""Extract the training images from the brain MRI dataset archive."""

from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile


PROJECT_DIR = Path(__file__).resolve().parent
ARCHIVE_PATH = PROJECT_DIR / "brain-tumor-mri-dataset.zip"
OUTPUT_DIR = (
    PROJECT_DIR
    / "Information about model"
    / "Models fails"
    / "MRI model fails"
)


def extract_training_data() -> int:
    """Copy files under the archive's Training folder into OUTPUT_DIR."""
    if not ARCHIVE_PATH.is_file():
        raise FileNotFoundError(f"Dataset archive not found: {ARCHIVE_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    copied = 0
    seen_hashes = set()

    with ZipFile(ARCHIVE_PATH) as archive:
        for member in archive.infolist():
            # Find the Training directory wherever it sits inside the ZIP.
            parts = member.filename.replace("\\", "/").strip("/").split("/")
            training_index = -1
            for index, part in enumerate(parts):
                if part == "Training":
                    training_index = index
                    break
            if training_index == -1:
                continue

            relative_path = Path(*parts[training_index + 1 :])
            if not relative_path.parts or member.filename.endswith(("/", "\\")):
                continue

            image_bytes = archive.read(member)
            image_hash = sha256(image_bytes).hexdigest()
            if image_hash in seen_hashes:
                continue
            seen_hashes.add(image_hash)

            destination = OUTPUT_DIR / relative_path
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("wb") as target:
                target.write(image_bytes)
            copied += 1

    if copied == 0:
        raise ValueError("No files were found under a Training folder in the ZIP.")

    return copied


if __name__ == "__main__":
    count = extract_training_data()
    print(f"Extracted {count} training files to: {OUTPUT_DIR}")
