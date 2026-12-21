import json
from pathlib import Path

import pandas as pd

EXP = Path(__file__).resolve().parent

DET = EXP / "results/detector_mix_v1"
ANA = EXP / "results/anatomy_mix_v1"

OUT = DET / "anatomy_integration"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("DETECTOR + ANATOMY MIX - TARGETED DATA INVENTORY")
print("=" * 90)

datasets = {
    "A5_V5_ORIGINAL":
        EXP / "data/anatomy_segmentation_v5_final",

    "A6_V5_REFINED":
        EXP / "data/anatomy_segmentation_v5_refined",

    "A7_V5_REFINED_V2":
        EXP / "data/anatomy_segmentation_v5_refined_v2"
}

image_extensions = {
    ".jpg", ".jpeg", ".png",
    ".bmp", ".tif", ".tiff", ".webp"
}

records = []

print("\nANATOMY MIX E DATASETS")

for name, path in datasets.items():

    assert path.is_dir(), path

    print("\n" + name)

    print("Path:", path)

    for split in ["train", "val", "valid"]:

        image_dir = path / "images" / split

        if not image_dir.exists():
            continue

        images = [
            p for p in image_dir.rglob("*")
            if p.is_file()
            and p.suffix.lower() in image_extensions
        ]

        print(f"  {split.upper()}: {len(images)} images")

        records.append({
            "dataset": name,
            "split": split.upper(),
            "image_directory": str(image_dir),
            "images": len(images)
        })

    metadata = [
        p for p in path.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {
            ".csv", ".json", ".yaml", ".yml"
        }
    ]

    print("  Metadata files:")

    for p in sorted(metadata):

        print("   ", p.relative_to(path))

        if p.suffix.lower() == ".csv":

            df = pd.read_csv(p, nrows=2)

            print("      Columns:", ", ".join(df.columns))


print("\n" + "=" * 90)
print("ANATOMY FROZEN VALIDATION")
print("=" * 90)

anatomy_validation = ANA / "validation_final"

assert anatomy_validation.exists()

for path in sorted(
    anatomy_validation.glob("*.csv")
):

    df = pd.read_csv(path)

    print(
        f"{path.name}: {len(df)} rows"
    )

    print("  Columns:", ", ".join(df.columns))

lock_path = anatomy_validation / "_FROZEN.json"

assert lock_path.is_file()

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)

print("\nAnatomy validation lock keys:")

print(list(lock.keys()))


print("\n" + "=" * 90)
print("ANATOMY MIX E FINAL CONFIGURATION")
print("=" * 90)

component_path = (
    ANA / "final_component/anatomy_mix_config.json"
)

assert component_path.is_file()

component = json.loads(
    component_path.read_text(encoding="utf-8-sig")
)

print("Config keys:", list(component.keys()))

print("\nFinal component files:")

for path in sorted(
    (ANA / "final_component").iterdir()
):

    print(path.name)


print("\n" + "=" * 90)
print("DETECTOR VALIDATION GROUPS")
print("=" * 90)

groups = [
    "MODERN_24",
    "V4_12",
    "V5_12"
]

detector_records = []

for group in groups:

    path = (
        DET / "validation_final"
        / f"{group}_validation.csv"
    )

    frame = pd.read_csv(
        path, dtype=str
    ).fillna("")

    detector_records.append({
        "group": group,
        "images": len(frame),
        "positive": int(
            frame.class_id.astype(int).eq(1).sum()
        ),
        "negative": int(
            frame.class_id.astype(int).eq(0).sum()
        )
    })

print(
    pd.DataFrame(detector_records)
    .to_string(index=False)
)

print("\n" + "=" * 90)
print("ANATOMY PROVENANCE FILES")
print("=" * 90)

# Existing metadata only.
# No image inference and no TEST access.

keywords = [
    "membership",
    "identity",
    "manifest",
    "provenance",
    "fingerprint",
    "duplicate",
    "patient"
]

provenance_files = []

for path in sorted(ANA.rglob("*.csv")):

    relative = str(
        path.relative_to(ANA)
    )

    if any(
        k in relative.lower()
        for k in keywords
    ):

        provenance_files.append(relative)

        print(relative)

pd.DataFrame(records).to_csv(
    OUT / "anatomy_dataset_inventory.csv",
    index=False,
    encoding="utf-8-sig"
)

report = {
    "status": "TARGETED_ANATOMY_INVENTORY_COMPLETE",
    "anatomy_models": 3,
    "dataset_split_records": len(records),
    "detector_groups": detector_records,
    "anatomy_provenance_files": provenance_files,
    "overlap_audit_completed": False,
    "new_gpu_inference": False,
    "new_training": False,
    "test_images_used": False
}

(OUT / "anatomy_inventory_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

