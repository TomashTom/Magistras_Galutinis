import re
import hashlib
import zipfile
from pathlib import Path
from collections import Counter

import pandas as pd

EXP = Path(__file__).resolve().parent

DATA = EXP / "data/anatomy_segmentation_test_v1"

ZIP = Path.home() / "Downloads/v5_test.v1i.yolov8.zip"

MANIFEST = (
    EXP / "results/anatomy_test50_roboflow_import_v1"
    / "test50_import_manifest.csv"
)

manifest = pd.read_csv(MANIFEST)

expected = set(manifest.sha256.astype(str))

assert len(expected) == 50

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

print("=" * 75)
print("TEST50 - EXISTING ANNOTATION VERIFICATION")
print("=" * 75)

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def extract_id(filename):
    match = re.search(
        r"[a-fA-F0-9]{64}",
        Path(filename).name
    )
    return match.group(0).lower() if match else None

def check_labels(text):
    classes = Counter()
    issues = []

    for line in text.splitlines():

        if not line.strip():
            continue

        try:
            values = list(map(float, line.split()))
        except ValueError:
            issues.append("NON_NUMERIC_VALUES")
            continue

        if len(values) < 7 or (len(values)-1) % 2:
            issues.append("INVALID_POLYGON")
            continue

        cls = int(values[0])

        if values[0] != cls or cls not in [0, 1, 2]:
            issues.append("INVALID_CLASS")
            continue

        if any(not 0 <= x <= 1 for x in values[1:]):
            issues.append("COORDINATES_OUT_OF_RANGE")
            continue

        classes[cls] += 1

    return classes, issues

print("\nEXPECTED TEST50:", len(expected))

# ==================================================
# 1. Existing project dataset.
# ==================================================

print("\nPROJECT DATASET")
print("Path:", DATA)
print("Exists:", DATA.exists())

if DATA.exists():

    images = [
        p for p in (DATA / "images").rglob("*")
        if p.is_file()
        and p.suffix.lower() in IMAGE_EXTENSIONS
    ]

    labels = [
        p for p in (DATA / "labels").rglob("*.txt")
        if p.is_file()
    ]

    exact_matches = set()
    name_matches = set()
    paired = 0
    nonempty = 0

    classes = Counter()
    invalid = []
    missing = []

    label_lookup = {}

    for path in labels:
        label_lookup.setdefault(path.stem, []).append(path)

    for image in images:

        digest = sha256_file(image)

        if digest in expected:
            exact_matches.add(digest)

        identity = extract_id(image.name)

        if identity in expected:
            name_matches.add(identity)

        candidates = label_lookup.get(image.stem, [])

        if len(candidates) != 1:
            missing.append(image.name)
            continue

        paired += 1

        text = candidates[0].read_text(
            encoding="utf-8-sig"
        )

        if text.strip():
            nonempty += 1

        counts, issues = check_labels(text)

        classes.update(counts)

        if issues:
            invalid.append({
                "file": candidates[0].name,
                "issues": issues
            })

    print("Images:", len(images))
    print("Label files:", len(labels))
    print("Paired images and labels:", paired)
    print("Nonempty annotations:", nonempty)
    print("Exact SHA256 matches:", len(exact_matches))
    print("Filename identity matches:", len(name_matches))
    print("Combined identity matches:",
          len(exact_matches | name_matches))
    print("Missing or ambiguous labels:", len(missing))
    print("Invalid annotations:", len(invalid))
    print("Polygon counts:", dict(classes))

    print("\nFIRST 3 IMAGE NAMES")

    for path in images[:3]:
        print(path.name)

    if invalid:
        print("First invalid:", invalid[:3])

    if missing:
        print("First missing:", missing[:3])

# ==================================================
# 2. Roboflow export ZIP.
# ==================================================

print("\nROBOFLOW EXPORT")
print("Path:", ZIP)
print("Exists:", ZIP.exists())

if ZIP.exists():

    with zipfile.ZipFile(ZIP) as archive:

        names = archive.namelist()

        images = [
            name for name in names
            if Path(name).suffix.lower()
            in IMAGE_EXTENSIONS
        ]

        labels = [
            name for name in names
            if Path(name).suffix.lower() == ".txt"
            and "/labels/" in "/" + name
        ]

        image_ids = {
            extract_id(name)
            for name in images
        } & expected

        label_ids = {
            extract_id(name)
            for name in labels
        } & expected

        classes = Counter()
        invalid = []
        nonempty = 0

        for name in labels:

            text = archive.read(name).decode(
                "utf-8-sig"
            )

            if text.strip():
                nonempty += 1

            counts, issues = check_labels(text)

            classes.update(counts)

            if issues:
                invalid.append({
                    "file": name,
                    "issues": issues
                })

        print("ZIP images:", len(images))
        print("ZIP labels:", len(labels))
        print("Nonempty annotations:", nonempty)
        print("Expected image IDs matched:", len(image_ids))
        print("Expected label IDs matched:", len(label_ids))
        print("Invalid annotations:", len(invalid))
        print("Polygon counts:", dict(classes))

        for name in names:

            if Path(name).name == "data.yaml":

                print("\nZIP DATA.YAML")
                print(
                    archive.read(name)
                    .decode("utf-8-sig")
                )

        print("\nFIRST 3 ZIP IMAGE NAMES")

        for name in images[:3]:
            print(name)

        if invalid:
            print("First invalid:", invalid[:3])

print("\nVERIFICATION COMPLETE")
print("No files modified.")
print("No model inference performed.")
print("Frozen configuration unchanged.")

