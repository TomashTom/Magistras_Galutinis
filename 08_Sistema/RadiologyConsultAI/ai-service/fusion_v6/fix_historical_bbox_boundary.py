import json
import hashlib
import shutil
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

OUT = EXP / "results/detector_mix_v1/bbox_boundary_correction"
BACKUP = OUT / "original_annotations"

OUT.mkdir(parents=True, exist_ok=True)
BACKUP.mkdir(parents=True, exist_ok=True)

DIGEST = "9f2116244e9aea90e7e04faffb57c69fedc6bdb4b451a86547164e0eddd9ae74"

DATASETS = [
    "fracture_yolo_v1",
    "fracture_yolo_v2_no_implant",
    "fracture_yolo_v3"
]

def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

records = []
planned = []

print("=" * 80)
print("HISTORICAL BBOX BOUNDARY CORRECTION")
print("=" * 80)

assert not (OUT / "correction_report.json").exists(), (
    "Correction already performed."
)

# Validate all annotations before changing anything.

for dataset in DATASETS:

    path = (
        MAIN / "data/derived" / dataset
        / "labels/train" / f"{DIGEST}.txt"
    )

    assert path.is_file(), path

    original = path.read_text(
        encoding="utf-8-sig"
    ).strip()

    lines = original.splitlines()

    assert len(lines) == 1

    cls, x, y, w, h = map(
        float, lines[0].split()
    )

    assert cls == 0

    before = np.array([
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2
    ])

    assert before[0] < 0
    assert before[0] > -0.01
    assert np.all(before[1:] >= 0)
    assert np.all(before[1:] <= 1)

    after = before.copy()

    # Correct only the invalid left boundary.
    after[0] = 0.0

    x1, y1, x2, y2 = after

    new_x = (x1 + x2) / 2
    new_y = (y1 + y2) / 2
    new_w = x2 - x1
    new_h = y2 - y1

    corrected = (
        f"0 {new_x:.10f} {new_y:.10f} "
        f"{new_w:.10f} {new_h:.10f}\n"
    )

    backup = BACKUP / dataset / path.name

    assert not backup.exists()

    planned.append({
        "dataset": dataset,
        "path": path,
        "backup": backup,
        "original": original,
        "corrected": corrected,
        "before": before.tolist(),
        "after": after.tolist(),
        "original_sha256": sha256_file(path)
    })

# Save backups before changing source annotations.

for item in planned:

    item["backup"].parent.mkdir(
        parents=True, exist_ok=True
    )

    shutil.copy2(
        item["path"], item["backup"]
    )

    assert sha256_file(item["backup"]) == (
        item["original_sha256"]
    )

# Apply corrections.

for item in planned:

    path = item["path"]

    path.write_text(
        item["corrected"],
        encoding="utf-8"
    )

    cls, x, y, w, h = map(
        float,
        path.read_text().split()
    )

    verified = np.array([
        x - w / 2,
        y - h / 2,
        x + w / 2,
        y + h / 2
    ])

    assert verified.min() >= -1e-9
    assert verified.max() <= 1 + 1e-9
    assert w > 0 and h > 0

    records.append({
        "dataset": item["dataset"],
        "image_sha256": DIGEST,
        "annotation_path": str(path),
        "backup_path": str(item["backup"]),
        "original_annotation": item["original"],
        "corrected_annotation": item["corrected"].strip(),
        "original_sha256": item["original_sha256"],
        "corrected_sha256": sha256_file(path),
        "original_xyxy": json.dumps(item["before"]),
        "corrected_xyxy": json.dumps(verified.tolist()),
        "status": "CORRECTED_AND_VERIFIED"
    })

    print(f"\n{item['dataset']}")
    print("BEFORE:", item["original"])
    print("AFTER: ", item["corrected"].strip())
    print("XYXY BEFORE:", item["before"])
    print("XYXY AFTER: ", verified.tolist())
    print("BACKUP: PASS")
    print("BOUNDARY CHECK: PASS")

pd.DataFrame(records).to_csv(
    OUT / "bbox_corrections.csv",
    index=False,
    encoding="utf-8-sig"
)

report = {
    "status": "PASS",
    "timestamp": datetime.now().isoformat(),
    "unique_images_corrected": 1,
    "annotation_files_corrected": len(records),
    "original_annotations_backed_up": True,
    "correction": "LEFT_BOUNDARY_CLIPPING",
    "all_corrected_boxes_inside_image": True,
    "image_files_modified": False,
    "model_weights_modified": False,
    "model_retraining_performed": False,
    "historical_training_annotations_changed": True,
    "test_datasets_modified": False
}

(OUT / "correction_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

