from pathlib import Path
from collections import defaultdict
import json

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

DATA = ROOT / "data/anatomy_segmentation_v4_expanded"
WEIGHTS = (
    ROOT / "models/anatomy_yolo"
    / "anatomy_yolov8s_seg_v4_expanded"
    / "weights/best.pt"
)

OUT = (
    ROOT / "results/anatomy_segmentation"
    / "v4_error_analysis"
)

IMAGES = DATA / "images/val"
LABELS = DATA / "labels/val"

CLASSES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft",
}

COLORS = {
    0: (0, 215, 255),
    1: (255, 170, 0),
    2: (210, 0, 210),
}

CONF = 0.25
MATCH_IOU = 0.10
TOP_N = 12

def polygons_to_mask(polygons, width, height):
    mask = np.zeros((height, width), dtype=np.uint8)

    for points in polygons:
        if len(points) < 3:
            continue

        pts = np.asarray(points, dtype=np.float64)
        pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)

        cv2.fillPoly(
            mask,
            [np.rint(pts).astype(np.int32)],
            1
        )

    return mask

def load_ground_truth(label_path, width, height):
    objects = []

    for line in label_path.read_text(
        encoding="utf-8-sig"
    ).splitlines():

        parts = line.strip().split()

        if not parts:
            continue

        cls = int(parts[0])
        coords = np.array(
            list(map(float, parts[1:])),
            dtype=np.float64
        ).reshape(-1, 2)

        coords[:, 0] *= width
        coords[:, 1] *= height

        mask = polygons_to_mask(
            [coords], width, height
        )

        objects.append({
            "class_id": cls,
            "mask": mask,
            "confidence": 1.0,
        })

    return objects

def load_predictions(result, width, height):
    objects = []

    if result.masks is None or result.boxes is None:
        return objects

    polygons = result.masks.xy
    classes = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()

    if len(polygons) != len(classes):
        raise RuntimeError(
            "Nesutampa prognoziu kaukiu ir klasiu kiekis."
        )

    for cls, conf, points in zip(
        classes, confidences, polygons
    ):
        mask = polygons_to_mask(
            [points], width, height
        )

        objects.append({
            "class_id": int(cls),
            "mask": mask,
            "confidence": float(conf),
        })

    return objects

def overlap_metrics(mask_a, mask_b):
    a = mask_a.astype(bool)
    b = mask_b.astype(bool)

    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()

    total = a.sum() + b.sum()

    iou = intersection / union if union else 1.0
    dice = 2 * intersection / total if total else 1.0

    return float(iou), float(dice)

def match_objects(gt, predictions):
    """
    Vienos klases objektus poruojame pagal IoU.

    MATCH_IOU = 0.10 naudojamas tik diagnostiniam
    objektu susiejimui, ne mAP apskaiciavimui.
    """
    pairs = []

    for cls in CLASSES:
        gt_idx = [
            i for i, x in enumerate(gt)
            if x["class_id"] == cls
        ]

        pred_idx = [
            i for i, x in enumerate(predictions)
            if x["class_id"] == cls
        ]

        candidates = []

        for i in gt_idx:
            for j in pred_idx:
                iou, dice = overlap_metrics(
                    gt[i]["mask"],
                    predictions[j]["mask"]
                )

                if iou >= MATCH_IOU:
                    candidates.append(
                        (iou, dice, i, j)
                    )

        candidates.sort(reverse=True)

        matched_gt = set()
        matched_pred = set()

        for iou, dice, i, j in candidates:
            if i in matched_gt or j in matched_pred:
                continue

            matched_gt.add(i)
            matched_pred.add(j)

            pairs.append({
                "class_id": cls,
                "iou": iou,
                "dice": dice,
                "gt_index": i,
                "pred_index": j,
                "status": "MATCHED",
            })

        for i in gt_idx:
            if i not in matched_gt:
                pairs.append({
                    "class_id": cls,
                    "iou": 0.0,
                    "dice": 0.0,
                    "gt_index": i,
                    "pred_index": None,
                    "status": "MISSED_GT",
                })

        for j in pred_idx:
            if j not in matched_pred:
                pairs.append({
                    "class_id": cls,
                    "iou": 0.0,
                    "dice": 0.0,
                    "gt_index": None,
                    "pred_index": j,
                    "status": "EXTRA_PRED",
                })

    return pairs

def render_overlay(image, objects):
    output = image.copy()

    for obj in objects:
        cls = obj["class_id"]
        mask = obj["mask"].astype(bool)

        if not mask.any():
            continue

        color = np.array(
            COLORS[cls], dtype=np.float32
        )

        output[mask] = (
            output[mask].astype(np.float32) * 0.65
            + color * 0.35
        ).astype(np.uint8)

        contours, _ = cv2.findContours(
            obj["mask"],
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            output, contours, -1,
            COLORS[cls], 2
        )

        ys, xs = np.where(mask)

        if len(xs):
            x = int(xs.min())
            y = int(ys.min())

            label = CLASSES[cls]

            if obj["confidence"] != 1.0:
                label += f" {obj['confidence']:.2f}"

            cv2.putText(
                output,
                label,
                (x, max(15, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                COLORS[cls],
                1,
                cv2.LINE_AA
            )

    return output

def fit_panel(image, target_width=600, target_height=650):
    h, w = image.shape[:2]

    scale = min(
        target_width / w,
        target_height / h
    )

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        image, (new_w, new_h)
    )

    panel = np.full(
        (target_height, target_width, 3),
        245,
        dtype=np.uint8
    )

    x = (target_width - new_w) // 2
    y = (target_height - new_h) // 2

    panel[y:y+new_h, x:x+new_w] = resized

    return panel

if not WEIGHTS.is_file():
    raise FileNotFoundError(WEIGHTS)

if OUT.exists():
    raise RuntimeError(
        f"Analizes katalogas jau egzistuoja: {OUT}\n"
        "Automatinis perrasymas draudziamas."
    )

OUT.mkdir(parents=True, exist_ok=False)

VISUALS = OUT / "worst_cases"
VISUALS.mkdir()

model = YOLO(str(WEIGHTS))

image_paths = sorted(
    p for p in IMAGES.iterdir()
    if p.suffix.lower() in (
        ".png", ".jpg", ".jpeg"
    )
)

if len(image_paths) != 57:
    raise RuntimeError(
        f"Tiketasi 57 VALID vaizdu, rasta {len(image_paths)}"
    )

rows = []
case_rows = []

print("=" * 90)
print("YOLOV8S-SEG V4 - SEGMENTAVIMO KLAIDU ANALIZE")
print("=" * 90)

print("Modelis:", WEIGHTS)
print("VALID vaizdu:", len(image_paths))
print("Confidence:", CONF)
print("Diagnostinis matching IoU:", MATCH_IOU)

for index, image_path in enumerate(image_paths, 1):

    with Image.open(image_path) as im:
        original_rgb = np.asarray(
            im.convert("RGB")
        )

    height, width = original_rgb.shape[:2]

    original = cv2.cvtColor(
        original_rgb,
        cv2.COLOR_RGB2BGR
    )

    label_path = LABELS / f"{image_path.stem}.txt"

    if not label_path.is_file():
        raise FileNotFoundError(label_path)

    gt = load_ground_truth(
        label_path, width, height
    )

    result = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=CONF,
        device=0,
        verbose=False
    )[0]

    pred = load_predictions(
        result, width, height
    )

    matched = match_objects(gt, pred)

    gt_matches = [
        item for item in matched
        if item["status"] != "EXTRA_PRED"
    ]

    mean_iou = (
        float(np.mean([x["iou"] for x in gt_matches]))
        if gt_matches else 0.0
    )

    mean_dice = (
        float(np.mean([x["dice"] for x in gt_matches]))
        if gt_matches else 0.0
    )

    missed = sum(
        x["status"] == "MISSED_GT"
        for x in matched
    )

    extra = sum(
        x["status"] == "EXTRA_PRED"
        for x in matched
    )

    case_rows.append({
        "image": image_path.name,
        "gt_objects": len(gt),
        "pred_objects": len(pred),
        "mean_gt_iou": mean_iou,
        "mean_gt_dice": mean_dice,
        "missed_gt": missed,
        "extra_predictions": extra,
    })

    for item in matched:
        cls = item["class_id"]

        rows.append({
            "image": image_path.name,
            "class_id": cls,
            "class_name": CLASSES[cls],
            "status": item["status"],
            "iou": item["iou"],
            "dice": item["dice"],
        })

    print(
        f"[{index:02d}/57] "
        f"{image_path.stem[:14]} | "
        f"IoU={mean_iou:.3f} | "
        f"Dice={mean_dice:.3f} | "
        f"Missed={missed} | Extra={extra}"
    )

    # Laikinai issaugome tik kiekvieno vaizdo
    # prognoziu ir GT duomenis reikalingus vizualizacijai.
    # Galutiniams 12 atveju prognozes atkursime veliau.

objects_df = pd.DataFrame(rows)
cases_df = pd.DataFrame(case_rows)

objects_df.to_csv(
    OUT / "per_object_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

cases_df.to_csv(
    OUT / "per_image_metrics.csv",
    index=False,
    encoding="utf-8-sig"
)

class_summary = []

for cls_id, cls_name in CLASSES.items():
    subset = objects_df[
        objects_df["class_id"] == cls_id
    ]

    gt_subset = subset[
        subset["status"] != "EXTRA_PRED"
    ]

    class_summary.append({
        "class": cls_name,
        "gt_objects": len(gt_subset),
        "mean_iou": float(gt_subset["iou"].mean()),
        "median_iou": float(gt_subset["iou"].median()),
        "mean_dice": float(gt_subset["dice"].mean()),
        "missed_gt": int(
            (subset["status"] == "MISSED_GT").sum()
        ),
        "extra_predictions": int(
            (subset["status"] == "EXTRA_PRED").sum()
        ),
    })

summary_df = pd.DataFrame(class_summary)

summary_df.to_csv(
    OUT / "per_class_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

worst = cases_df.sort_values(
    ["mean_gt_iou", "missed_gt"],
    ascending=[True, False]
).head(TOP_N)

worst.to_csv(
    OUT / "worst_12_cases.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nGeneruojami 12 blogiausiu atveju paveikslai...")

for rank, (_, row) in enumerate(
    worst.iterrows(), 1
):
    image_path = IMAGES / row["image"]

    with Image.open(image_path) as im:
        rgb = np.asarray(im.convert("RGB"))

    height, width = rgb.shape[:2]

    image = cv2.cvtColor(
        rgb, cv2.COLOR_RGB2BGR
    )

    gt = load_ground_truth(
        LABELS / f"{image_path.stem}.txt",
        width,
        height
    )

    result = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=CONF,
        device=0,
        verbose=False
    )[0]

    pred = load_predictions(
        result, width, height
    )

    original_panel = fit_panel(image)
    gt_panel = fit_panel(
        render_overlay(image, gt)
    )
    pred_panel = fit_panel(
        render_overlay(image, pred)
    )

    combined = np.hstack([
        original_panel,
        gt_panel,
        pred_panel
    ])

    header = np.full(
        (85, combined.shape[1], 3),
        255,
        dtype=np.uint8
    )

    titles = [
        "ORIGINAL",
        "GROUND TRUTH",
        "YOLOV8S-SEG V4"
    ]

    for i, title in enumerate(titles):
        cv2.putText(
            header,
            title,
            (i * 600 + 25, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 0),
            2,
            cv2.LINE_AA
        )

    cv2.putText(
        header,
        f"Rank {rank} | IoU={row['mean_gt_iou']:.3f} "
        f"| Dice={row['mean_gt_dice']:.3f}",
        (25, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        1,
        cv2.LINE_AA
    )

    combined = np.vstack([
        header,
        combined
    ])

    output = (
        VISUALS
        / f"worst_{rank:02d}_{image_path.stem[:16]}.png"
    )

    cv2.imwrite(
        str(output),
        combined
    )

print("\n" + "=" * 90)
print("ANATOMINIU KLASIU KOKYBES REZULTATAI")
print("=" * 90)

print(
    summary_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nBENDRI REZULTATAI")
print("-" * 90)

print("VALID vaizdai:", len(cases_df))
print(
    "Vidutinis IoU:",
    round(cases_df["mean_gt_iou"].mean(), 4)
)
print(
    "Vidutinis Dice:",
    round(cases_df["mean_gt_dice"].mean(), 4)
)
print(
    "Praleisti GT segmentai:",
    int(cases_df["missed_gt"].sum())
)
print(
    "Papildomos prognozes:",
    int(cases_df["extra_predictions"].sum())
)

print("\n12 BLOGIAUSIU ATVEJU:")

print(
    worst[
        [
            "image",
            "mean_gt_iou",
            "mean_gt_dice",
            "missed_gt",
            "extra_predictions"
        ]
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nREZULTATU KATALOGAS:")
print(OUT)

print("\nVIZUALIZACIJOS:")
print(VISUALS)

print("\nSVARBU:")
print("Tai diagnostinis vertinimas, o ne oficialus mAP.")
print("VALID naudotas klaidu analizei.")
print("TEST-212 nepanaudotas.")
print("Modelio svoriai ir duomenys nepakeisti.")
print("=" * 90)
