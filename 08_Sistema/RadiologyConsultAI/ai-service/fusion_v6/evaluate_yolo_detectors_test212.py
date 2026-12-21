from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
import torch

from ultralytics import YOLO
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

TEST = EXP / "data/splits/locked_test_212/locked_test_212.csv"

CALIBRATION = (
    EXP / "results/yolo_independent_valid_calibration_v1"
    / "all_yolo_frozen_thresholds.json"
)

FASTER_RESULTS = (
    EXP / "results/end_to_end_test212_v1"
    / "faster_fusion_v4/per_image_predictions.csv"
)

OUT = (
    EXP / "results/end_to_end_test212_v1"
    / "yolo_detector_comparison"
)

MODEL_PATHS = {
    "YOLOv8s": (
        EXP / "results/model_training"
        / "yolov8s_v3_640_independent/weights/best.pt"
    ),
    "YOLO11s": (
        EXP / "results/model_training"
        / "yolo11s_v3_640_independent/weights/best.pt"
    ),
    "YOLO26s": (
        EXP / "results/model_training"
        / "yolo26s_v3_640_independent/weights/best.pt"
    ),
}

IMGSZ = 640
INFERENCE_CONF = 0.001
IOU = 0.70

print("=" * 90)
print("YOLOv8s / YOLO11s / YOLO26s / FASTER R-CNN")
print("GALUTINIS TEST-212 DETEKCIJOS MODELIU PALYGINIMAS")
print("=" * 90)


def sha256_file(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(chunk)

    return h.hexdigest()


def resolve_path(value):
    p = Path(str(value))

    if p.is_absolute() and p.is_file():
        return p

    for base in (EXP, ROOT):
        candidate = base / p

        if candidate.is_file():
            return candidate

    raise FileNotFoundError(value)


def calculate_metrics(y, pred, scores=None):
    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    metrics = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, pred)
        ),
        "sensitivity": float(
            recall_score(y, pred, zero_division=0)
        ),
        "specificity": float(tn / (tn + fp)),
        "precision": float(
            precision_score(y, pred, zero_division=0)
        ),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }

    if scores is not None:
        metrics["roc_auc"] = float(
            roc_auc_score(y, scores)
        )

        metrics["pr_auc"] = float(
            average_precision_score(y, scores)
        )

    return metrics


# --------------------------------------------------
# 1. PATIKROS
# --------------------------------------------------

if OUT.exists():
    raise RuntimeError(
        f"Rezultatu katalogas jau egzistuoja: {OUT}"
    )

for p in (TEST, CALIBRATION, FASTER_RESULTS):
    if not p.is_file():
        raise FileNotFoundError(p)

for name, path in MODEL_PATHS.items():
    if not path.is_file():
        raise FileNotFoundError(f"{name}: {path}")

with CALIBRATION.open(encoding="utf-8-sig") as f:
    calibration = json.load(f)

expected_thresholds = {
    "YOLOv8s": 0.08,
    "YOLO11s": 0.05,
    "YOLO26s": 0.09,
}

for name, expected in expected_thresholds.items():
    item = calibration[name]

    actual = float(item["threshold"])

    if not np.isclose(actual, expected):
        raise RuntimeError(
            f"{name}: netiketas threshold {actual}"
        )

    if Path(item["weights"]).resolve() != MODEL_PATHS[name].resolve():
        raise RuntimeError(
            f"{name}: kalibravimo svoriai neatitinka"
        )

    if int(item["imgsz"]) != IMGSZ:
        raise RuntimeError(
            f"{name}: kalibravimo imgsz neatitinka"
        )

    if not np.isclose(
        float(item["inference_conf"]), INFERENCE_CONF
    ):
        raise RuntimeError(
            f"{name}: inference_conf neatitinka"
        )

    if not np.isclose(float(item["iou"]), IOU):
        raise RuntimeError(
            f"{name}: IoU neatitinka"
        )

print("\n[1] TEST-212 PATIKRA")

df = pd.read_csv(TEST, dtype=str).fillna("")

if len(df) != 212:
    raise RuntimeError("TEST-212 dydis neatitinka")

if df["test_id"].duplicated().any():
    raise RuntimeError("Pasikartojantys TEST ID")

if df["sha256"].str.lower().duplicated().any():
    raise RuntimeError("Pasikartojantys SHA256")

df["gt"] = pd.to_numeric(
    df["gt_fracture"],
    errors="raise"
).astype(int)

if (
    int((df["gt"] == 1).sum()) != 106
    or int((df["gt"] == 0).sum()) != 106
):
    raise RuntimeError("TEST-212 klasiu kiekiai neatitinka")

paths = []

for _, row in df.iterrows():
    path = resolve_path(row["image_path"])

    actual = sha256_file(path)
    expected = row["sha256"].strip().lower()

    if actual != expected:
        raise RuntimeError(
            f"SHA256 neatitikimas: {row['test_id']}"
        )

    paths.append(path)

print("Vaizdai: 212")
print("Fracture: 106")
print("No fracture: 106")
print("SHA256: 212/212 ATITINKA")


# --------------------------------------------------
# 2. YOLO PROGNOZES
# --------------------------------------------------

device = 0 if torch.cuda.is_available() else "cpu"

all_predictions = []
all_metrics = {}

y = df["gt"].to_numpy(dtype=int)

print("\n[2] YOLO PROGNOZES")
print("Device:", device)

for model_name, model_path in MODEL_PATHS.items():

    print("\n" + "=" * 90)
    print("MODELIS:", model_name)
    print("=" * 90)

    threshold = float(
        calibration[model_name]["threshold"]
    )

    model = YOLO(str(model_path))

    if model.task != "detect":
        raise RuntimeError(
            f"Netiketas modelio tipas: {model.task}"
        )

    scores = []

    for i, image_path in enumerate(paths, 1):

        result = model.predict(
            source=str(image_path),
            imgsz=IMGSZ,
            conf=INFERENCE_CONF,
            iou=IOU,
            max_det=300,
            device=device,
            verbose=False,
        )[0]

        if result.boxes is None or len(result.boxes) == 0:
            max_conf = 0.0
        else:
            conf = result.boxes.conf.cpu().numpy()
            max_conf = float(np.max(conf))

        scores.append(max_conf)

        if i % 20 == 0 or i == len(paths):
            print(f"Apdorota: {i}/212")

    scores = np.asarray(scores, dtype=float)

    pred = (scores >= threshold).astype(int)

    metrics = calculate_metrics(y, pred, scores)
    metrics["threshold"] = threshold
    metrics["n"] = 212

    all_metrics[model_name] = metrics

    for i, row in df.iterrows():
        all_predictions.append({
            "model": model_name,
            "test_id": row["test_id"],
            "sha256": row["sha256"],
            "gt_fracture": int(row["gt"]),
            "max_confidence": float(scores[i]),
            "pred_fracture": int(pred[i]),
            "correct": int(pred[i] == y[i]),
        })

    print("\nTEST-212 REZULTATAI")

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key:22}: {value:.4f}")
        else:
            print(f"{key:22}: {value}")

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------
# 3. FASTER R-CNN REZULTATU PRIDEJIMAS
# --------------------------------------------------

print("\n[3] FASTER R-CNN REZULTATAI")

faster = pd.read_csv(
    FASTER_RESULTS,
    dtype={"test_id": str, "sha256": str}
)

if len(faster) != 212:
    raise RuntimeError("Faster R-CNN rezultatu kiekis neatitinka")

if (
    faster["test_id"].duplicated().any()
    or faster["sha256"].duplicated().any()
):
    raise RuntimeError("Faster R-CNN turi dublikatu")

reference = df[
    ["test_id", "sha256", "gt"]
].copy()

joined = reference.merge(
    faster,
    on=["test_id", "sha256"],
    how="inner",
    validate="one_to_one"
)

if len(joined) != 212:
    raise RuntimeError(
        "Faster R-CNN vaizdai nesutampa su TEST-212"
    )

if not np.array_equal(
    joined["gt"].to_numpy(dtype=int),
    joined["gt_fracture"].to_numpy(dtype=int),
):
    raise RuntimeError(
        "Faster R-CNN GT nesutampa su TEST-212"
    )

faster_y = joined["gt"].to_numpy(dtype=int)

faster_pred = joined[
    "fracture_detected"
].to_numpy(dtype=int)

faster_metrics = calculate_metrics(
    faster_y,
    faster_pred
)

faster_metrics["threshold"] = 0.66
faster_metrics["n"] = 212

all_metrics["Faster R-CNN"] = faster_metrics

for _, row in joined.iterrows():
    all_predictions.append({
        "model": "Faster R-CNN",
        "test_id": row["test_id"],
        "sha256": row["sha256"],
        "gt_fracture": int(row["gt"]),
        "max_confidence": (
            float(row["max_fracture_confidence"])
            if pd.notna(row["max_fracture_confidence"])
            else None
        ),
        "pred_fracture": int(row["fracture_detected"]),
        "correct": int(
            row["fracture_detected"] == row["gt"]
        ),
    })


# --------------------------------------------------
# 4. SUVESTINE
# --------------------------------------------------

print("\n" + "=" * 90)
print("GALUTINIS DETEKCIJOS MODELIU PALYGINIMAS")
print("=" * 90)

summary_rows = []

for name, metrics in all_metrics.items():
    summary_rows.append({
        "model": name,
        "threshold": metrics["threshold"],
        "accuracy": metrics["accuracy"],
        "sensitivity": metrics["sensitivity"],
        "specificity": metrics["specificity"],
        "precision": metrics["precision"],
        "f1": metrics["f1"],
        "roc_auc": metrics.get("roc_auc"),
        "pr_auc": metrics.get("pr_auc"),
        "tp": metrics["tp"],
        "tn": metrics["tn"],
        "fp": metrics["fp"],
        "fn": metrics["fn"],
    })

summary = pd.DataFrame(summary_rows)

print(
    summary[
        [
            "model",
            "accuracy",
            "sensitivity",
            "specificity",
            "precision",
            "f1",
            "tp",
            "tn",
            "fp",
            "fn",
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# 5. REZULTATU ISSAUGOJIMAS
# --------------------------------------------------

OUT.mkdir(parents=True, exist_ok=False)

pd.DataFrame(all_predictions).to_csv(
    OUT / "per_image_predictions.csv",
    index=False,
    encoding="utf-8-sig",
)

summary.to_csv(
    OUT / "detector_comparison.csv",
    index=False,
    encoding="utf-8-sig",
)

with (OUT / "detector_comparison.json").open(
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        all_metrics,
        f,
        indent=2,
        ensure_ascii=False,
    )

# --------------------------------------------------
# 6. MAGISTRINIO DARBO GRAFIKAI
# --------------------------------------------------

plot_metrics = [
    ("accuracy", "Accuracy"),
    ("sensitivity", "Sensitivity"),
    ("specificity", "Specificity"),
    ("precision", "Precision"),
    ("f1", "F1-score"),
]

x = np.arange(len(summary))
width = 0.15

fig, ax = plt.subplots(figsize=(12, 6))

for j, (column, label) in enumerate(plot_metrics):
    positions = x + (j - 2) * width

    ax.bar(
        positions,
        summary[column].to_numpy() * 100,
        width=width,
        label=label,
    )

ax.set_xticks(x)
ax.set_xticklabels(summary["model"])

ax.set_ylabel("Performance (%)")
ax.set_ylim(0, 110)

ax.set_title(
    "Fracture detection models - TEST-212"
)

ax.legend(
    ncol=3,
    loc="upper center",
)

ax.grid(
    axis="y",
    alpha=0.25,
)

fig.tight_layout()

fig.savefig(
    OUT / "detector_comparison.png",
    dpi=300,
)

plt.close(fig)

print("\n" + "=" * 90)
print("VERTINIMAS BAIGTAS")
print("=" * 90)

print("Rezultatai:", OUT)
print("TEST-212 nepakeistas.")
print("Modeliu svoriai nepakeisti.")
print("Slenksciai nekeisti.")
print("=" * 90)
