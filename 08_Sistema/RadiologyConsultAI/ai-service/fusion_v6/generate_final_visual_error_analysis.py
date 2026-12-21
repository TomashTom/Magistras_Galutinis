from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd

from PIL import Image, ImageOps

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

START = time.perf_counter()

P = Path("Magistras_Naujas_Nepriklausomas_Tyrimas")
R = P / "results/fusion_v6/final_test_evaluation"
C = R / "TEST1016/component_analysis"
E = C / "comprehensive_error_analysis"

OUT = C / "visual_error_analysis"

OUT.mkdir(parents=True, exist_ok=True)

ZONES = ["Distal", "Proximal", "Shaft"]

ZONE_COLORS = {
    "Distal": "#C084FC",
    "Proximal": "#22D3EE",
    "Shaft": "#FACC15"
}

THRESHOLD = 0.56

print("=" * 70)
print("FUSION V6 - FINAL VISUAL ERROR ANALYSIS")
print("=" * 70)


# ============================================================
# 1. INPUTS AND INTEGRITY
# ============================================================

paths = {
    "cases":
        E / "all_1016_integrated_cases.csv",

    "test515":
        R / "TEST515/end_to_end_preparation/"
        "test515_end_to_end_manifest.csv",

    "test289":
        R / "TEST_EXTENSION/"
        "TEST_EXTENSION289_preparation/"
        "TEST_EXTENSION289_preliminary_manifest.csv",

    "exif":
        R / "TEST_EXTENSION/TEST_EXTENSION289/"
        "exif_orientation_amendment.json",

    "lock":
        P / "results/fusion_v6/final_component/"
        "fusion_v6_FROZEN.json"
}


def sha(path):

    h = hashlib.sha256()

    with path.open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def resolve(value):

    path = Path(str(value))

    if path.is_file():
        return path

    path = P / path

    if path.is_file():
        return path

    raise FileNotFoundError(value)


def boolean(value):

    return str(value).strip().lower() in [
        "true", "1", "1.0"
    ]


def fmt(value, digits=3):

    if pd.isna(value):
        return "N/A"

    return f"{float(value):.{digits}f}"


before = {
    key: sha(path)
    for key, path in paths.items()
}

assert before["lock"] == (
    "8f3071e3c20c5986842101ad81cd50c7d3102152d73abb6ad9c2adc6422937d1"
)

df = pd.read_csv(
    paths["cases"],
    low_memory=False
)

assert len(df) == 1016
assert df["sha256"].is_unique

print("[1/8] Frozen configuration and case registry: PASS")


# ============================================================
# 2. REFERENCE BBOX REGISTRY
# ============================================================

reference_boxes = {}

for key in ["test515", "test289"]:

    manifest = pd.read_csv(paths[key])

    for _, row in manifest.iterrows():

        raw = row["boxes_json"]

        boxes = []

        if pd.notna(raw) and str(raw).strip():

            records = json.loads(raw)

            for item in records:

                box = np.asarray(
                    item["xyxy"],
                    dtype=float
                )

                assert box.shape == (4,)
                assert np.isfinite(box).all()
                assert box.min() >= -1e-6
                assert box.max() <= 1 + 1e-6
                assert box[2] > box[0]
                assert box[3] > box[1]

                boxes.append(
                    np.clip(box, 0, 1).tolist()
                )

        assert row["sha256"] not in reference_boxes

        reference_boxes[row["sha256"]] = boxes

assert len(reference_boxes) == 804

assert sum(
    bool(boxes)
    for boxes in reference_boxes.values()
) == 318

print("[2/8] Reference BBox registry: PASS")


# ============================================================
# 3. EXIF ORIENTATION AMENDMENT
# ============================================================

amendment = json.loads(
    paths["exif"].read_text(
        encoding="utf-8-sig"
    )
)

affected_sha = (
    "e984ccbb10a411496d0f55de9c20aacbf4d256b17bfc2b8f63b56dbf5aa2dccf"
)

canonical = resolve(
    amendment["canonical_image"]["path"]
)

assert sha(canonical) == (
    amendment["canonical_image"]["sha256"]
)

print("[3/8] Canonical EXIF image verified")


# ============================================================
# 4. CASE SELECTION
# ============================================================

errors = df[
    df["pipeline_observed_failure"].isin([
        "DIAGNOSTIC_FALSE_NEGATIVE",
        "DIAGNOSTIC_FALSE_POSITIVE",
        "TP_WITH_ZONE_ERROR"
    ])
].copy()

assert len(errors) == 204

controls = []

# Select reproducible central-score examples rather
# than only the highest-confidence predictions.

def select_central(part, n):

    part = part.copy()

    median = part["fracture_probability"].median()

    part["selection_distance"] = (
        part["fracture_probability"] - median
    ).abs()

    return part.sort_values([
        "selection_distance", "sha256"
    ]).head(n)


for zone in ZONES:

    part = df[
        (df["pipeline_observed_failure"]
         == "TP_WITH_CORRECT_ZONE")
        & (df["gt_zone"] == zone)
    ]

    chosen = select_central(part, 2)

    assert len(chosen) == 2

    controls.append(chosen)


tn = df[df["outcome"] == "TN"]

for dataset in ["TEST212", "TEST289", "TEST515"]:

    chosen = select_central(
        tn[tn["evaluation_subset"] == dataset],
        2
    )

    assert len(chosen) == 2

    controls.append(chosen)

controls = pd.concat(
    controls,
    ignore_index=True
)

selected = pd.concat(
    [errors, controls],
    ignore_index=True
)

assert len(selected) == 216
assert selected["sha256"].is_unique

category_map = {
    "DIAGNOSTIC_FALSE_NEGATIVE": "01_FN",
    "DIAGNOSTIC_FALSE_POSITIVE": "02_FP",
    "TP_WITH_ZONE_ERROR": "03_ZONE_ERROR",
    "TP_WITH_CORRECT_ZONE": "04_CORRECT_FRACTURE_ZONE",
    "TRUE_NEGATIVE": "05_CORRECT_NEGATIVE"
}

selected["visual_category"] = (
    selected["pipeline_observed_failure"]
    .map(category_map)
)

selected = selected.sort_values([
    "visual_category",
    "source",
    "sha256"
]).reset_index(drop=True)

print("[4/8] Selected cases: 216")

print(
    selected["visual_category"]
    .value_counts().to_string()
)


# ============================================================
# 5. VISUALIZATION HELPERS
# ============================================================

plt.rcParams.update({
    "font.size": 10,
    "font.family": "DejaVu Sans"
})


def show_image(ax, image, title):

    ax.imshow(
        image,
        cmap="gray",
        extent=(0, 1, 1, 0)
    )

    ax.set_title(
        title,
        fontsize=11,
        fontweight="bold"
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)

    ax.set_aspect(
        image.shape[0] / image.shape[1]
    )

    ax.axis("off")


def draw_box(ax, box, color, linestyle="-"):

    if box is None:
        return

    x1, y1, x2, y2 = box

    ax.add_patch(
        Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            fill=False,
            edgecolor=color,
            linewidth=1.8,
            linestyle=linestyle
        )
    )


def draw_anatomy(ax, masks):

    for i, zone in enumerate(ZONES):

        if not masks[i].any():
            continue

        color = matplotlib.colors.to_rgb(
            ZONE_COLORS[zone]
        )

        overlay = np.zeros(
            (*masks[i].shape, 4),
            dtype=np.float32
        )

        overlay[..., :3] = color
        overlay[..., 3] = masks[i] * 0.30

        ax.imshow(
            overlay,
            extent=(0, 1, 1, 0),
            interpolation="nearest"
        )


def draw_cam(ax, heatmap):

    if heatmap is None:
        return

    heatmap = np.asarray(
        heatmap,
        dtype=np.float32
    )

    assert np.isfinite(heatmap).all()

    lo = float(heatmap.min())
    hi = float(heatmap.max())

    if hi <= lo:
        return

    normalized = (
        (heatmap - lo) / (hi - lo)
    )

    ax.imshow(
        normalized,
        cmap="turbo",
        alpha=normalized * 0.55,
        extent=(0, 1, 1, 0),
        interpolation="bilinear",
        vmin=0,
        vmax=1
    )


def draw_point(ax, points):

    if not points:
        return

    point = points[0]

    ax.scatter(
        point["x"],
        point["y"],
        marker="+",
        s=100,
        color="white",
        linewidths=2
    )


def panel_note(ax, text):

    ax.text(
        0.02,
        0.98,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        color="white",
        bbox={
            "facecolor": "black",
            "alpha": 0.75,
            "edgecolor": "none",
            "pad": 3
        }
    )


prob_cols = sorted([
    c for c in df.columns
    if c.startswith("prob_V4_")
    or c.startswith("prob_V5_")
])

assert len(prob_cols) == 8

print("[5/8] Visualization helpers prepared")


# ============================================================
# 6. GENERATE CASE FIGURES
# ============================================================

records = []

for i, row in selected.iterrows():

    case_sha = row["sha256"]

    image_path = resolve(row["image_path"])

    if case_sha == affected_sha:
        image_path = canonical

    arrays_path = resolve(row["arrays_path"])
    json_path = resolve(row["json_path"])

    payload = json.loads(
        json_path.read_text(
            encoding="utf-8-sig"
        )
    )

    assert payload["sha256"] == case_sha

    assert sha(arrays_path) == (
        payload["arrays_sha256"]
    )

    pred = payload["prediction"]

    assert boolean(pred["fractureDetected"]) == (
        boolean(row["pred_fracture"])
    )

    with Image.open(image_path) as im:

        im = ImageOps.exif_transpose(im)

        image = np.asarray(
            im.convert("L")
        )

    with np.load(
        arrays_path,
        allow_pickle=False
    ) as arrays:

        masks = arrays["anatomy_masks"].astype(bool)

        heatmap = arrays["gradcam_heatmap"]

    assert masks.shape == (
        3, *image.shape
    ), (
        f"Image/mask alignment failed: {case_sha}"
    )

    if not pred.get("gradcam_available", True):
        heatmap = None

    box = pred.get("bbox")
    points = pred.get("gradcam_points") or []

    gt_boxes = reference_boxes.get(
        case_sha, []
    )

    gt_positive = boolean(row["gt_fracture"])

    reference_available = boolean(
        row["bbox_reference_available"]
    )

    assert bool(gt_boxes) == reference_available

    category = row["visual_category"]

    folder = OUT / category

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    case_id = (
        f"{i+1:03d}_"
        f"{row['source']}_"
        f"{case_sha[:12]}"
    )

    fig, axes = plt.subplots(
        2, 3,
        figsize=(13, 10)
    )

    ax = axes.ravel()

    titles = [
        "A. Original radiograph",
        "B. Reference annotation",
        "C. Detector MIX",
        "D. Grad-CAM",
        "E. Anatomy MIX",
        "F. Integrated model evidence"
    ]

    for a, title in zip(ax, titles):

        show_image(
            a, image, title
        )

    # B: Ground truth.

    for gt_box in gt_boxes:

        draw_box(
            ax[1], gt_box, "#22C55E"
        )

    if gt_boxes:

        panel_note(
            ax[1],
            f"Reference boxes: {len(gt_boxes)}"
        )

    elif gt_positive:

        panel_note(
            ax[1],
            "Reference BBox unavailable"
        )

    else:

        panel_note(
            ax[1],
            "Reference: no fracture"
        )

    # C: Detector output.

    draw_box(
        ax[2], box, "#EF4444"
    )

    panel_note(
        ax[2],
        "Detector confidence: "
        + fmt(row["detection_confidence"])
    )

    # D: Grad-CAM output.

    draw_cam(ax[3], heatmap)
    draw_point(ax[3], points)

    # E: Anatomy masks.

    draw_anatomy(ax[4], masks)

    # F: Integrated internal evidence.

    draw_anatomy(ax[5], masks)
    draw_cam(ax[5], heatmap)
    draw_box(ax[5], box, "#EF4444")
    draw_point(ax[5], points)

    for gt_box in gt_boxes:

        draw_box(
            ax[5],
            gt_box,
            "#22C55E",
            linestyle="--"
        )

    panel_note(
        ax[5],
        "Internal zone: "
        + str(pred["zone_evidence"])
    )

    # Case metadata.

    gt_zone = (
        str(row["gt_zone"])
        if pd.notna(row["gt_zone"])
        else "Not annotated"
    )

    final_zone = pred.get("detected_zone")

    if final_zone is None:
        final_zone = "Not returned"

    fig.suptitle(
        f"Fusion V6 | {row['outcome']} | "
        f"{row['source']} | "
        f"{row['evaluation_subset']}\n"
        f"Reference zone: {gt_zone} | "
        f"Final prediction: {row['pred_final_class']}",
        fontsize=14,
        fontweight="bold",
        y=0.98
    )

    line1 = (
        f"MIX_B: {fmt(row['fracture_probability'])}"
        f" | Threshold: {THRESHOLD:.2f}"
        f" | Disagreement: {fmt(row['model_disagreement'])}"
        f" | Live BBox IoU: {fmt(row['top1_iou']) if reference_available else 'N/A'}"
    )

    line2 = (
        f"Internal zone: {pred['zone_evidence']}"
        f" | Returned zone: {final_zone}"
        f" | Zone score: {fmt(row['zone_confidence'])}"
        f" | Zone margin: {fmt(row['zone_margin'])}"
    )

    model_lines = []

    for version in ["V4", "V5"]:

        values = []

        for col in prob_cols:

            if col.startswith("prob_" + version):

                name = col.replace(
                    "prob_" + version + "_",
                    ""
                )

                values.append(
                    f"{name}: {row[col]:.3f}"
                )

        model_lines.append(
            version + " | " + " | ".join(values)
        )

    fig.text(
        0.5, 0.105, line1,
        ha="center",
        fontsize=9
    )

    fig.text(
        0.5, 0.083, line2,
        ha="center",
        fontsize=9
    )

    fig.text(
        0.5, 0.059, model_lines[0],
        ha="center",
        fontsize=8
    )

    fig.text(
        0.5, 0.040, model_lines[1],
        ha="center",
        fontsize=8
    )

    handles = [
        Patch(
            facecolor=ZONE_COLORS[z],
            label=z
        )
        for z in ZONES
    ]

    handles.extend([
        Patch(
            facecolor="none",
            edgecolor="#22C55E",
            label="Reference BBox"
        ),
        Patch(
            facecolor="none",
            edgecolor="#EF4444",
            label="Predicted BBox"
        )
    ])

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=8
    )

    fig.subplots_adjust(
        left=0.025,
        right=0.975,
        top=0.90,
        bottom=0.14,
        hspace=0.15,
        wspace=0.10
    )

    png_path = folder / (case_id + ".png")
    pdf_path = folder / (case_id + ".pdf")

    fig.savefig(
        png_path,
        dpi=300,
        facecolor="white"
    )

    fig.savefig(
        pdf_path,
        facecolor="white"
    )

    plt.close(fig)

    records.append({
        "visual_id": case_id,
        "sha256": case_sha,
        "category": category,
        "source": row["source"],
        "dataset": row["evaluation_subset"],
        "outcome": row["outcome"],
        "gt_zone": gt_zone,
        "pred_final_class": row["pred_final_class"],
        "internal_zone": pred["zone_evidence"],
        "fracture_probability":
            row["fracture_probability"],
        "model_disagreement":
            row["model_disagreement"],
        "bbox_reference_available":
            reference_available,
        "live_bbox_iou":
            row["top1_iou"] if reference_available else np.nan,
        "png_path": str(png_path),
        "pdf_path": str(pdf_path),
        "image_path": str(image_path),
        "json_path": str(json_path),
        "arrays_path": str(arrays_path),
        "exif_amendment_applied":
            case_sha == affected_sha,
        "visual_review_status": "PENDING"
    })

    if (i + 1) % 25 == 0:

        print(
            f"  Generated {i+1}/216 cases"
        )

print("[6/8] All case figures generated")


# ============================================================
# 7. VISUAL REVIEW REGISTRY
# ============================================================

registry = pd.DataFrame(records)

assert len(registry) == 216
assert registry["sha256"].is_unique

registry.to_csv(
    OUT / "visual_case_registry.csv",
    index=False
)

review = registry.copy()

for col in [
    "image_quality_observation",
    "anatomical_view_observation",
    "fracture_visibility_observation",
    "detector_observation",
    "gradcam_observation",
    "anatomy_mask_observation",
    "possible_error_explanation",
    "reviewer",
    "review_date",
    "selected_for_thesis"
]:

    review[col] = ""

review.to_csv(
    OUT / "visual_review_template.csv",
    index=False,
    encoding="utf-8-sig"
)

print("[7/8] Visual review registries saved")


# ============================================================
# 8. FINAL INTEGRITY
# ============================================================

after = {
    key: sha(path)
    for key, path in paths.items()
}

assert before == after

assert all(
    Path(p).is_file()
    for p in registry["png_path"]
)

assert all(
    Path(p).is_file()
    for p in registry["pdf_path"]
)

report = {
    "status": "VISUAL_FIGURE_GENERATION_COMPLETE",
    "cases": len(registry),
    "diagnostic_false_negatives": 66,
    "diagnostic_false_positives": 117,
    "true_positive_zone_errors": 21,
    "correct_control_cases": 12,
    "png_figures": len(registry),
    "pdf_figures": len(registry),
    "png_dpi": 300,
    "reference_bbox_invented": False,
    "visual_review_completed": False,
    "clinical_error_causes_verified": False,
    "new_inference": False,
    "new_training": False,
    "model_selection_changed": False,
    "original_inputs_unchanged": True,
    "runtime_seconds": round(
        time.perf_counter() - START, 3
    )
}

(OUT / "visual_analysis_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("[8/8] Input integrity and outputs: PASS")

print("\n[FINAL REPORT]")

for key, value in report.items():
    print(f"{key}: {value}")

print("\nOutput:", OUT)

