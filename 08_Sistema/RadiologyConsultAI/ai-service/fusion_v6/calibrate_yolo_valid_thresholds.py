from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
import torch

from ultralytics import YOLO
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
)

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

DATA = EXP / "data/detection_dataset_v1"
VAL_IMAGES = DATA / "images/val"
VAL_LABELS = DATA / "labels/val"

MANIFEST = DATA / "split_manifest.csv"

OUT = EXP / "results/yolo_independent_valid_calibration_v1"

MODELS = {
    "YOLOv8s": (
        EXP / "results/model_training/"
        "yolov8s_v3_640_independent/weights/best.pt"
    ),
    "YOLO11s": (
        EXP / "results/model_training/"
        "yolo11s_v3_640_independent/weights/best.pt"
    ),
    "YOLO26s": (
        EXP / "results/model_training/"
        "yolo26s_v3_640_independent/weights/best.pt"
    ),
}

IMGSZ = 640
INFERENCE_CONF = 0.001
IOU = 0.70
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)

EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

print("=" * 90)
print("YOLOv8s / YOLO11s / YOLO26s")
print("VALID CONFIDENCE THRESHOLD KALIBRAVIMAS")
print("=" * 90)

# --------------------------------------------------
# 1. PRADINES PATIKROS
# --------------------------------------------------

if OUT.exists():
    raise RuntimeError(
        f"Rezultatu katalogas jau egzistuoja: {OUT}"
    )

for p in (VAL_IMAGES, VAL_LABELS, MANIFEST):
    if not p.exists():
        raise FileNotFoundError(p)

for name, path in MODELS.items():
    if not path.is_file():
        raise FileNotFoundError(
            f"{name}: {path}"
        )

manifest = pd.read_csv(
    MANIFEST,
    dtype=str
).fillna("")

if len(manifest) != 4666:
    raise RuntimeError(
        f"Netiketas manifesto dydis: {len(manifest)}"
    )

val_manifest = manifest[
    manifest["split"].str.lower().eq("val")
]

if len(val_manifest) != 700:
    raise RuntimeError(
        f"Netiketas VALID dydis: {len(val_manifest)}"
    )

images = sorted(
    p for p in VAL_IMAGES.iterdir()
    if p.is_file() and p.suffix.lower() in EXTENSIONS
)

if len(images) != 700:
    raise RuntimeError(
        f"Tiketasi 700 VALID vaizdu, rasta {len(images)}"
    )

if len({p.stem for p in images}) != len(images):
    raise RuntimeError(
        "Pasikartojantys VALID vaizdu pavadinimai."
    )

# Patikriname, ar visi vaizdai priklauso VALID manifestui.
if "dataset_image" not in val_manifest.columns:
    raise RuntimeError(
        "Manifestas neturi dataset_image stulpelio."
    )

manifest_names = {
    Path(str(p).replace("\\", "/")).name
    for p in val_manifest["dataset_image"]
}

actual_names = {p.name for p in images}

if manifest_names != actual_names:
    raise RuntimeError(
        "VALID vaizdu sarasas neatitinka manifesto!\n"
        f"Truksta: {len(manifest_names - actual_names)}; "
        f"Papildomi: {len(actual_names - manifest_names)}"
    )

# --------------------------------------------------
# 2. VALID GT IS YOLO ANOTACIJU
# --------------------------------------------------

records = []

for image_path in images:

    label_path = VAL_LABELS / f"{image_path.stem}.txt"

    if not label_path.is_file():
        raise FileNotFoundError(
            f"Truksta VALID anotacijos: {label_path}"
        )

    lines = [
        line.strip()
        for line in label_path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]

    for line in lines:
        parts = line.split()

        if len(parts) != 5:
            raise RuntimeError(
                f"Netaisyklinga BBox anotacija: {label_path}"
            )

        if parts[0] != "0":
            raise RuntimeError(
                f"Netiketa detekcijos klase: {label_path}"
            )

        coords = np.array(
            [float(x) for x in parts[1:]],
            dtype=float
        )

        if (
            not np.isfinite(coords).all()
            or np.any(coords < 0)
            or np.any(coords > 1)
            or coords[2] <= 0
            or coords[3] <= 0
        ):
            raise RuntimeError(
                f"Netaisyklingos BBox koordinates: {label_path}"
            )

    records.append({
        "image": image_path.name,
        "image_path": str(image_path),
        "gt_fracture": int(len(lines) > 0),
        "gt_bbox_count": len(lines),
    })

base = pd.DataFrame(records)

print("\n[1] VALID DUOMENYS")
print("Vaizdu:", len(base))
print(
    "Su luziu:",
    int(base["gt_fracture"].sum())
)
print(
    "Be luzio:",
    int((base["gt_fracture"] == 0).sum())
)

if base["gt_fracture"].nunique() != 2:
    raise RuntimeError(
        "VALID rinkinyje truksta vienos klases."
    )

# --------------------------------------------------
# 3. KIEKVIENO MODELIO PROGNOZES
# --------------------------------------------------

all_metrics = {}
prediction_tables = {}
threshold_tables = {}

device = 0 if torch.cuda.is_available() else "cpu"

print("\nDevice:", device)

for model_name, model_path in MODELS.items():

    print("\n" + "=" * 90)
    print("MODELIS:", model_name)
    print("=" * 90)

    model = YOLO(str(model_path))

    if model.task != "detect":
        raise RuntimeError(
            f"{model_name}: netiketas modelio tipas {model.task}"
        )

    scores = []

    for i, image_path in enumerate(images, 1):

        prediction = model.predict(
            source=str(image_path),
            imgsz=IMGSZ,
            conf=INFERENCE_CONF,
            iou=IOU,
            max_det=300,
            device=device,
            verbose=False,
        )[0]

        if prediction.boxes is None or len(prediction.boxes) == 0:
            max_conf = 0.0
        else:
            conf = prediction.boxes.conf.cpu().numpy()
            max_conf = float(np.max(conf))

        scores.append(max_conf)

        if i % 100 == 0 or i == len(images):
            print(f"Apdorota: {i}/{len(images)}")

    scores = np.asarray(scores, dtype=float)
    y = base["gt_fracture"].to_numpy(dtype=int)

    curve = []

    for threshold in THRESHOLDS:

        pred = (scores >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y,
            pred,
            labels=[0, 1]
        ).ravel()

        curve.append({
            "threshold": float(threshold),
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(
                balanced_accuracy_score(y, pred)
            ),
            "precision": float(
                precision_score(y, pred, zero_division=0)
            ),
            "recall": float(
                recall_score(y, pred, zero_division=0)
            ),
            "f1": float(
                f1_score(y, pred, zero_division=0)
            ),
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
        })

    curve_df = pd.DataFrame(curve)

    # Vienoda parinkimo taisykle visiems trims modeliams.
    # Prioritetas:
    # 1. F1
    # 2. Balanced accuracy
    # 3. Recall
    # 4. Mazesnis slenkstis
    selected = curve_df.sort_values(
        by=[
            "f1",
            "balanced_accuracy",
            "recall",
            "threshold",
        ],
        ascending=[
            False,
            False,
            False,
            True,
        ],
        kind="mergesort"
    ).iloc[0]

    threshold = float(selected["threshold"])

    prediction_df = base.copy()
    prediction_df["max_confidence"] = scores
    prediction_df["pred_fracture"] = (
        scores >= threshold
    ).astype(int)

    prediction_tables[model_name] = prediction_df
    threshold_tables[model_name] = curve_df

    metrics = {
        "model": model_name,
        "weights": str(model_path),
        "threshold": threshold,
        "validation_images": int(len(base)),
        "selection_metric": "VALID image-level F1",
        "tie_break": (
            "balanced_accuracy, recall, "
            "lower_threshold"
        ),
        "inference_conf": INFERENCE_CONF,
        "imgsz": IMGSZ,
        "iou": IOU,
        "metrics": {
            key: (
                int(selected[key])
                if key in {"tp", "tn", "fp", "fn"}
                else float(selected[key])
            )
            for key in (
                "accuracy",
                "balanced_accuracy",
                "precision",
                "recall",
                "f1",
                "tp",
                "tn",
                "fp",
                "fn",
            )
        },
    }

    all_metrics[model_name] = metrics

    print("\nPASIRINKTAS THRESHOLD:", threshold)
    print("VALID F1:", round(float(selected["f1"]), 4))
    print(
        "VALID Sensitivity:",
        round(float(selected["recall"]), 4)
    )
    print(
        "VALID Specificity:",
        round(
            float(
                selected["tn"] /
                (selected["tn"] + selected["fp"])
            ),
            4
        )
    )

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# --------------------------------------------------
# 4. REZULTATU ISSAUGOJIMAS
# --------------------------------------------------

OUT.mkdir(parents=True, exist_ok=False)

for name in MODELS:

    folder = OUT / name
    folder.mkdir()

    prediction_tables[name].to_csv(
        folder / "valid_predictions.csv",
        index=False,
        encoding="utf-8-sig"
    )

    threshold_tables[name].to_csv(
        folder / "threshold_curve.csv",
        index=False,
        encoding="utf-8-sig"
    )

    with (folder / "frozen_before_test.json").open(
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            all_metrics[name],
            f,
            indent=2,
            ensure_ascii=False
        )

with (OUT / "all_yolo_frozen_thresholds.json").open(
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        all_metrics,
        f,
        indent=2,
        ensure_ascii=False
    )

print("\n" + "=" * 90)
print("GALUTINIAI YOLO VALID SLENKSCIAI")
print("=" * 90)

for name, data in all_metrics.items():
    print(
        f"{name:10}: threshold={data['threshold']:.2f}"
        f" | F1={data['metrics']['f1']:.4f}"
        f" | Recall={data['metrics']['recall']:.4f}"
    )

print("\nRezultatai:", OUT)
print("TEST-212 nepanaudotas.")
print("Modeliu svoriai nepakeisti.")
print("=" * 90)
