from pathlib import Path
import sys
import json
import hashlib
import importlib.util

import numpy as np
import pandas as pd
import torch

from PIL import Image, ImageOps

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(EXP))

TEST_CSV = (
    EXP / "data/splits/locked_test_212/locked_test_212.csv"
)

FUSION_SCRIPT = (
    ROOT / "scripts/08_run_fusion_dev_v1.py"
)

FUSION_V2_SCRIPT = (
    ROOT / "scripts/09_calibrate_fusion_rule_v2.py"
)

FASTER_SCRIPT = (
    EXP / "train_faster_rcnn_independent.py"
)

FASTER_WEIGHTS = (
    EXP / "models/faster_rcnn/"
    "faster_rcnn_independent_v1/best.pt"
)

ANATOMY_WEIGHTS = (
    EXP / "models/anatomy_yolo/"
    "anatomy_yolov8s_seg_v4_expanded/weights/best.pt"
)

FROZEN_JSON = (
    ROOT / "results/fusion/"
    "fusion_rule_v2_calibration/"
    "fusion_rule_v2_frozen.json"
)

OUT = (
    EXP / "results/end_to_end_test212_v1/"
    "faster_fusion_v4"
)

FASTER_THRESHOLD = 0.66
ANATOMY_CONF = 0.25
ANATOMY_IMGSZ = 640

ZONES = ["Proximal", "Shaft", "Distal"]
ZONE_COLUMNS = ZONES + ["Undetermined"]


def import_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Nepavyko importuoti: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

    return module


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


def zone_metrics(df, column):
    positive = df[df["gt_fracture"] == 1].copy()

    correct = (
        positive[column].astype(str)
        == positive["gt_zone"].astype(str)
    )

    determined = positive[column].isin(ZONES)

    n = len(positive)
    n_determined = int(determined.sum())
    n_correct = int(correct.sum())

    recalls = {}

    for zone in ZONES:
        subset = positive[positive["gt_zone"] == zone]

        recalls[zone] = (
            float((subset[column] == zone).mean())
            if len(subset)
            else None
        )

    valid_recalls = [
        v for v in recalls.values()
        if v is not None
    ]

    return {
        "positive_images": n,
        "determined": n_determined,
        "undetermined": n - n_determined,
        "correct": n_correct,
        "accuracy_all_positive": (
            n_correct / n if n else None
        ),
        "coverage": (
            n_determined / n if n else None
        ),
        "accuracy_determined": (
            n_correct / n_determined
            if n_determined else None
        ),
        "balanced_accuracy_all_positive": (
            float(np.mean(valid_recalls))
            if valid_recalls else None
        ),
        "recall_by_zone": recalls,
    }


def save_confusion(df, column, filename, title):
    positive = df[df["gt_fracture"] == 1]

    cm = pd.crosstab(
        positive["gt_zone"],
        positive[column],
        dropna=False,
    ).reindex(
        index=ZONES,
        columns=ZONE_COLUMNS,
        fill_value=0,
    )

    cm.to_csv(
        OUT / f"{filename}.csv",
        encoding="utf-8-sig",
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.imshow(cm.values, cmap="Blues")

    ax.set_xticks(range(len(ZONE_COLUMNS)))
    ax.set_xticklabels(ZONE_COLUMNS, rotation=25)

    ax.set_yticks(range(len(ZONES)))
    ax.set_yticklabels(ZONES)

    ax.set_xlabel("Predicted zone")
    ax.set_ylabel("Ground truth")
    ax.set_title(title)

    for i in range(len(ZONES)):
        for j in range(len(ZONE_COLUMNS)):
            ax.text(
                j, i, str(cm.values[i, j]),
                ha="center",
                va="center",
                fontsize=12,
            )

    fig.tight_layout()

    fig.savefig(
        OUT / f"{filename}.png",
        dpi=300,
    )

    plt.close(fig)


print("=" * 90)
print("FASTER R-CNN + ANATOMY V4 + FUSION V1/V2")
print("GALUTINIS TEST-212 VERTINIMAS")
print("=" * 90)

# --------------------------------------------------
# 1. SAUGUMO PATIKROS
# --------------------------------------------------

if OUT.exists():
    raise RuntimeError(
        f"Rezultatu katalogas jau egzistuoja: {OUT}\n"
        "Kad neperrasytume rezultatu, vykdymas stabdomas."
    )

required_files = [
    TEST_CSV,
    FUSION_SCRIPT,
    FUSION_V2_SCRIPT,
    FASTER_SCRIPT,
    FASTER_WEIGHTS,
    ANATOMY_WEIGHTS,
    FROZEN_JSON,
]

for path in required_files:
    if not path.is_file():
        raise FileNotFoundError(path)

with FROZEN_JSON.open(encoding="utf-8") as f:
    frozen = json.load(f)

SHAFT_MARGIN = float(frozen["shaft_margin"])

if not np.isclose(SHAFT_MARGIN, 0.27):
    raise RuntimeError(
        f"Netiketas Fusion V2 margin: {SHAFT_MARGIN}"
    )

df = pd.read_csv(
    TEST_CSV,
    dtype=str,
).fillna("")

required_columns = {
    "test_id",
    "sha256",
    "gt_fracture",
    "gt_zone",
    "image_path",
}

missing = required_columns - set(df.columns)

if missing:
    raise RuntimeError(
        f"TEST manifeste truksta: {missing}"
    )

if len(df) != 212:
    raise RuntimeError("TEST-212 dydis neatitinka")

if df["test_id"].duplicated().any():
    raise RuntimeError("Pasikartojantys TEST ID")

if df["sha256"].str.lower().duplicated().any():
    raise RuntimeError("Pasikartojantys SHA256")

df["gt_fracture"] = pd.to_numeric(
    df["gt_fracture"],
    errors="raise",
).astype(int)

if (
    int((df["gt_fracture"] == 1).sum()) != 106
    or int((df["gt_fracture"] == 0).sum()) != 106
):
    raise RuntimeError("TEST-212 klasiu sudetis pasikeite")

positive_zones = set(
    df.loc[
        df["gt_fracture"] == 1,
        "gt_zone"
    ].str.strip()
)

if not positive_zones.issubset(set(ZONES)):
    raise RuntimeError(
        f"Netiketos anatomines zonos: {positive_zones}"
    )

print("\n[1] TEST-212 SHA256 PATIKRA")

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
print("SHA256: 212/212 ATITINKA")
print("TEST-212 nekeiciamas")

# --------------------------------------------------
# 2. ORIGINALIOS FUSION FUNKCIJOS
# --------------------------------------------------

print("\n[2] IKELIAMOS FUSION FUNKCIJOS")

fusion = import_module(
    "original_fusion_v1_test212",
    FUSION_SCRIPT,
)

fusion_v2 = import_module(
    "original_fusion_v2_test212",
    FUSION_V2_SCRIPT,
)

# Tik importuoto modulio kintamieji atmintyje.
# Originaliu Python failu nekeiciame.

fusion.FASTER_SCRIPT = FASTER_SCRIPT
fusion.ANATOMY_MODEL_PATH = ANATOMY_WEIGHTS

fusion.FASTER_THRESHOLD = FASTER_THRESHOLD
fusion.ANATOMY_CONF = ANATOMY_CONF
fusion.ANATOMY_IMGSZ = ANATOMY_IMGSZ

print("Faster threshold:", FASTER_THRESHOLD)
print("Anatomy confidence:", ANATOMY_CONF)
print("Anatomy imgsz:", ANATOMY_IMGSZ)
print("Fusion V2 margin:", SHAFT_MARGIN)

# --------------------------------------------------
# 3. MODELIU IKELIMAS
# --------------------------------------------------

print("\n[3] IKELIAMI MODELIAI")

faster_model, device = fusion.load_faster()
anatomy_model = fusion.load_anatomy()

print("Faster:", FASTER_WEIGHTS)
print("Anatomy:", ANATOMY_WEIGHTS)
print("Device:", device)

# --------------------------------------------------
# 4. TEST-212 PROGNOZES
# --------------------------------------------------

print("\n[4] VYKDOMOS PROGNOZES")

records = []

for i, (_, row) in enumerate(df.iterrows(), 1):

    image_path = paths[i - 1]

    with Image.open(image_path) as original:
        image = ImageOps.exif_transpose(
            original
        ).convert("RGB")

    width, height = image.size

    with torch.inference_mode():
        boxes, scores = fusion.predict_fracture_boxes(
            faster_model,
            device,
            image,
        )

    zone_masks, anatomy_instances = (
        fusion.predict_anatomy_masks(
            anatomy_model,
            image_path,
            width,
            height,
        )
    )

    result_v1 = fusion.fuse(
        boxes,
        zone_masks,
        width,
        height,
    )

    rule_input = pd.DataFrame([{
        "determined": result_v1["determined"],
        "proximal_overlap": result_v1["proximal_overlap"],
        "shaft_overlap": result_v1["shaft_overlap"],
        "distal_overlap": result_v1["distal_overlap"],
    }])

    predicted_v2 = str(
        fusion_v2.apply_rule(
            rule_input,
            SHAFT_MARGIN,
        ).iloc[0]
    )

    detected = int(len(boxes) > 0)

    records.append({
        "test_id": row["test_id"],
        "sha256": row["sha256"],
        "image_path": str(image_path),
        "gt_fracture": int(row["gt_fracture"]),
        "gt_zone": row["gt_zone"],
        "fracture_detected": detected,
        "fracture_box_count": int(len(boxes)),
        "max_fracture_confidence": (
            float(np.max(scores))
            if len(scores) else np.nan
        ),
        "anatomy_instances": int(anatomy_instances),
        "proximal_overlap": float(
            result_v1["proximal_overlap"]
        ),
        "shaft_overlap": float(
            result_v1["shaft_overlap"]
        ),
        "distal_overlap": float(
            result_v1["distal_overlap"]
        ),
        "fusion_v1_zone": str(
            result_v1["predicted_zone"]
        ),
        "fusion_v2_zone": predicted_v2,
        "fusion_reason": str(
            result_v1["reason"]
        ),
    })

    if i % 20 == 0 or i == len(df):
        print(f"Apdorota: {i}/212")

result = pd.DataFrame(records)

# --------------------------------------------------
# 5. FASTER R-CNN KLASIFIKAVIMO RODIKLIAI
# --------------------------------------------------

print("\n[5] FASTER R-CNN RODIKLIAI")

y = result["gt_fracture"].to_numpy()
pred = result["fracture_detected"].to_numpy()

tn, fp, fn, tp = confusion_matrix(
    y,
    pred,
    labels=[0, 1],
).ravel()

detection_metrics = {
    "n": 212,
    "threshold": FASTER_THRESHOLD,
    "tp": int(tp),
    "tn": int(tn),
    "fp": int(fp),
    "fn": int(fn),
    "accuracy": float(
        accuracy_score(y, pred)
    ),
    "balanced_accuracy": float(
        balanced_accuracy_score(y, pred)
    ),
    "sensitivity": float(
        recall_score(y, pred, zero_division=0)
    ),
    "specificity": float(
        tn / (tn + fp)
    ),
    "precision": float(
        precision_score(y, pred, zero_division=0)
    ),
    "f1": float(
        f1_score(y, pred, zero_division=0)
    ),
}

for key, value in detection_metrics.items():
    if isinstance(value, float):
        print(f"{key:25}: {value:.4f}")
    else:
        print(f"{key:25}: {value}")

# --------------------------------------------------
# 6. ANATOMINIU ZONU RODIKLIAI
# --------------------------------------------------

print("\n[6] FUSION V1/V2 RODIKLIAI")

metrics_v1 = zone_metrics(
    result,
    "fusion_v1_zone",
)

metrics_v2 = zone_metrics(
    result,
    "fusion_v2_zone",
)

for name, metrics in (
    ("Fusion V1", metrics_v1),
    ("Fusion V2", metrics_v2),
):
    print("\n", name)

    for key in (
        "positive_images",
        "determined",
        "undetermined",
        "correct",
        "accuracy_all_positive",
        "accuracy_determined",
        "coverage",
        "balanced_accuracy_all_positive",
    ):
        value = metrics[key]

        if isinstance(value, float):
            print(f"{key:32}: {value:.4f}")
        else:
            print(f"{key:32}: {value}")

print("\n[7] FUSION V1 IR V2 SKIRTUMAI")

changed = result[
    result["fusion_v1_zone"]
    != result["fusion_v2_zone"]
]

print("Skirtingi sprendimai:", len(changed))

print(
    "Skirtingi sprendimai tarp tikru luzimu:",
    int((changed["gt_fracture"] == 1).sum())
)

# --------------------------------------------------
# 7. REZULTATU ISSAUGOJIMAS
# --------------------------------------------------

OUT.mkdir(parents=True, exist_ok=False)

result.to_csv(
    OUT / "per_image_predictions.csv",
    index=False,
    encoding="utf-8-sig",
)

changed.to_csv(
    OUT / "fusion_v1_v2_differences.csv",
    index=False,
    encoding="utf-8-sig",
)

summary = {
    "test_name": "LOCKED_TEST_212",
    "test_size": 212,
    "faster_threshold": FASTER_THRESHOLD,
    "anatomy_conf": ANATOMY_CONF,
    "anatomy_imgsz": ANATOMY_IMGSZ,
    "shaft_margin": SHAFT_MARGIN,
    "faster_rcnn": detection_metrics,
    "fusion_v1": metrics_v1,
    "fusion_v2": metrics_v2,
    "fusion_changed_predictions": int(len(changed)),
    "independence_limitations": [
        "106 positive images were evaluated in an earlier experiment",
        "one known patient overlap with previous Fusion calibration",
        "some source patient identifiers remain unknown",
    ],
}

with (OUT / "metrics.json").open(
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False,
    )

save_confusion(
    result,
    "fusion_v1_zone",
    "fusion_v1_confusion_matrix",
    "Fusion V1 - TEST-212 fracture zones",
)

save_confusion(
    result,
    "fusion_v2_zone",
    "fusion_v2_confusion_matrix",
    "Fusion V2 - TEST-212 fracture zones",
)

cm = confusion_matrix(
    y,
    pred,
    labels=[0, 1],
)

fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm, cmap="Blues")

ax.set_xticks([0, 1])
ax.set_yticks([0, 1])

ax.set_xticklabels(
    ["No fracture", "Fracture"]
)
ax.set_yticklabels(
    ["No fracture", "Fracture"]
)

ax.set_xlabel("Predicted")
ax.set_ylabel("Ground truth")
ax.set_title("Faster R-CNN - TEST-212")

for row_idx in range(2):
    for col_idx in range(2):
        ax.text(
            col_idx,
            row_idx,
            str(cm[row_idx, col_idx]),
            ha="center",
            va="center",
            fontsize=14,
        )

fig.tight_layout()

fig.savefig(
    OUT / "faster_confusion_matrix.png",
    dpi=300,
)

plt.close(fig)

print("\n" + "=" * 90)
print("FUSION V1/V2 TEST-212 VERTINIMAS BAIGTAS")
print("=" * 90)

print("Rezultatai:", OUT)
print("TEST-212 nepakeistas.")
print("Modeliu svoriai nepakeisti.")
print("Slenksciai nekeisti.")
print("=" * 90)
