import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt

from PIL import Image, ImageOps


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(
    r"C:\Users\smols\Documents\Magistras_v2"
    r"\Magistras_Naujas_Nepriklausomas_Tyrimas"
)

TEST = (
    ROOT / "results" / "fusion_v6"
    / "final_test_evaluation" / "TEST212"
)

OUTPUT = Path(__file__).resolve().parent / "integration_test_212"

OUTPUT.mkdir(parents=True, exist_ok=True)

API = "http://127.0.0.1:8000"

SEED = 42

PROBABILITY_TOLERANCE = 0.001
BBOX_TOLERANCE = 0.001
ZONE_SCORE_TOLERANCE = 0.001


# ============================================================
# LOAD REFERENCE DATA
# ============================================================

manifest = pd.read_csv(
    TEST / "preparation"
    / "test212_evaluation_manifest.csv"
)

reference = pd.read_csv(
    TEST / "paired_comparison"
    / "fusion_v2_v6_all_paired_predictions.csv"
)

assert len(manifest) == 212
assert len(reference) == 212

assert manifest["sha256"].is_unique
assert reference["sha256"].is_unique

assert set(manifest["sha256"]) == set(reference["sha256"])

reference = reference.set_index("sha256")

zones = manifest["gt_zone"].astype(str).str.strip().str.lower()

positive = (
    manifest["gt_fracture"]
    .astype(str).str.strip().str.lower()
    .isin(["1", "1.0", "true"])
)

negative = (
    manifest["gt_fracture"]
    .astype(str).str.strip().str.lower()
    .isin(["0", "0.0", "false"])
)

assert positive.sum() == 106
assert negative.sum() == 106


# ============================================================
# SELECT FIVE IMAGES
# ============================================================

selected = []

for zone in ["proximal", "shaft", "distal"]:

    candidates = manifest[positive & (zones == zone)]

    selected.append(
        candidates.sample(
            n=1,
            random_state=SEED
        )
    )

selected.append(
    manifest[negative].sample(
        n=2,
        random_state=SEED
    )
)

selected = pd.concat(selected, ignore_index=True)

selected.to_csv(
    OUTPUT / "selected_images.csv",
    index=False
)

print("Selected images:", len(selected))


# ============================================================
# HELPERS
# ============================================================

def sha256(path):

    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def normalize_zone(value):

    if value is None or pd.isna(value):
        return None

    value = str(value).strip().lower()

    if value in ["none", "nan", "", "no fracture", "no_fracture"]:
        return None

    return value


def to_bool(value):

    return str(value).strip().lower() in [
        "true", "1", "1.0"
    ]


def download_image(url, target):

    if not url:
        return None

    urllib.request.urlretrieve(url, target)

    return target


# ============================================================
# RUN API REGRESSION TEST
# ============================================================

health = requests.get(
    API + "/health",
    timeout=30
).json()

assert health["version"] == "6.0"
assert health["integrityVerification"] is True

rows = []

figure, axes = plt.subplots(
    5, 5,
    figsize=(15, 20)
)

titles = [
    "Original",
    "Grad-CAM",
    "Detection",
    "Anatomy",
    "Full Fusion V6"
]

for index, case in selected.iterrows():

    image = Path(case["resolved_image_path"])

    if not image.is_absolute():
        image = ROOT / image

    assert image.is_file(), str(image)
    assert sha256(image) == case["sha256"]

    test_id = str(case["test_id"])

    old = reference.loc[case["sha256"]]

    case_dir = OUTPUT / f"case_{index + 1}"

    case_dir.mkdir(exist_ok=True)

    print(
        f"\n[{index + 1}/5] {test_id}"
        f" | GT: {case['gt_zone']}"
    )

    with image.open("rb") as f:

        response = requests.post(
            API + "/api/analyze",
            files={"file": (image.name, f)},
            timeout=300
        )

    response.raise_for_status()

    new = response.json()

    (case_dir / "api_response.json").write_text(
        json.dumps(new, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    old_probability = float(old["fracture_probability"])
    new_probability = float(new["fractureProbability"])

    probability_diff = abs(
        old_probability - new_probability
    )

    classification_match = (
        to_bool(old["pred_fracture"])
        == new["fractureDetected"]
    )

    zone_match = (
        normalize_zone(old["pred_zone"])
        == normalize_zone(new["detectedZone"])
    )

    evidence_match = (
        normalize_zone(old["zone_evidence"])
        == normalize_zone(new["zoneEvidence"])
    )

    old_bbox = old[
        ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
    ].to_numpy(dtype=float)

    new_bbox = new["boundingBox"]

    if np.isfinite(old_bbox).all() and new_bbox is not None:

        bbox_diff = float(
            np.max(
                np.abs(
                    old_bbox - np.asarray(new_bbox)
                )
            )
        )

        bbox_match = bbox_diff <= BBOX_TOLERANCE

    else:

        bbox_diff = None

        bbox_match = (
            np.isnan(old_bbox).all()
            and new_bbox is None
        )

    zone_score_diff = max(
        abs(
            float(old[f"zone_{zone.lower()}_score"])
            - float(new["zoneScores"][zone])
        )
        for zone in ["Distal", "Proximal", "Shaft"]
    )

    disagreement_diff = abs(
        float(old["model_disagreement"])
        - float(new["modelDisagreementScore"])
    )

    passed = all([
        classification_match,
        zone_match,
        evidence_match,
        bbox_match,
        probability_diff <= PROBABILITY_TOLERANCE,
        zone_score_diff <= ZONE_SCORE_TOLERANCE,
        disagreement_diff <= PROBABILITY_TOLERANCE
    ])

    rows.append({
        "test_id": test_id,
        "gt_zone": case["gt_zone"],
        "reference_fracture": to_bool(old["pred_fracture"]),
        "api_fracture": new["fractureDetected"],
        "reference_probability": old_probability,
        "api_probability": new_probability,
        "probability_difference": probability_diff,
        "reference_zone": old["pred_zone"],
        "api_zone": new["detectedZone"],
        "classification_match": classification_match,
        "zone_match": zone_match,
        "zone_evidence_match": evidence_match,
        "bbox_max_difference": bbox_diff,
        "bbox_match": bbox_match,
        "zone_score_max_difference": zone_score_diff,
        "disagreement_difference": disagreement_diff,
        "regression_pass": passed
    })

    print(
        f"Probability: {old_probability:.6f}"
        f" -> {new_probability:.6f}"
    )

    print(
        f"Classification match: {classification_match}"
        f" | Zone match: {zone_match}"
    )

    print(
        f"BBox difference: {bbox_diff}"
        f" | Zone score diff: {zone_score_diff:.6f}"
    )

    print("REGRESSION:", "PASS" if passed else "FAIL")

    paths = [
        image,
        download_image(
            new["gradCamPath"],
            case_dir / "gradcam.png"
        ),
        download_image(
            new["boundingBoxPath"],
            case_dir / "bbox.png"
        ),
        download_image(
            new["anatomyMaskPath"],
            case_dir / "anatomy.png"
        ),
        download_image(
            new["combinedResultPath"],
            case_dir / "combined.png"
        )
    ]

    for column, path in enumerate(paths):

        ax = axes[index, column]

        if path is not None:

            with Image.open(path) as im:

                ax.imshow(
                    ImageOps.exif_transpose(im).convert("RGB")
                )

        else:

            ax.text(
                0.5, 0.5,
                "Not available",
                ha="center",
                va="center"
            )

        ax.axis("off")

        if index == 0:
            ax.set_title(titles[column], fontsize=13)

    axes[index, 0].set_title(
        f"{test_id}\nGT: {case['gt_zone']}",
        fontsize=10
    )

    axes[index, 4].set_title(
        f"Fracture: {new['fractureDetected']}\n"
        f"P: {new_probability:.3f} | "
        f"Zone: {new['detectedZone']}",
        fontsize=10
    )


# ============================================================
# SAVE RESULTS
# ============================================================

report = pd.DataFrame(rows)

report.to_csv(
    OUTPUT / "regression_results.csv",
    index=False
)

figure.suptitle(
    "Full Fusion V6 - TEST212 Integration Verification",
    fontsize=18
)

figure.tight_layout(rect=[0, 0, 1, 0.97])

figure.savefig(
    OUTPUT / "integration_comparison.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close(figure)

print("\n" + "=" * 55)
print("INTEGRATION TEST SUMMARY")
print("=" * 55)

print("Images:", len(report))
print("Regression PASS:", int(report["regression_pass"].sum()))
print("Regression FAIL:", int((~report["regression_pass"]).sum()))

print(
    "Max probability difference:",
    report["probability_difference"].max()
)

print(
    "Max BBox difference:",
    report["bbox_max_difference"].max()
)

print(
    "Max zone score difference:",
    report["zone_score_max_difference"].max()
)

print("Original research files modified: NO")
print("Model parameters modified: NO")
print("Output:", OUTPUT)

