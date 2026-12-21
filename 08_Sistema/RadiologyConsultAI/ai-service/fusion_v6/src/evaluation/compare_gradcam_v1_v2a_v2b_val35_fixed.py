from pathlib import Path
import re
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image, ImageDraw
from torch import nn
from torchvision import models, transforms

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================
# 1. KATALOGAI IR SAUGUMAS
# ==========================================

ROOT = Path.cwd().resolve()
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

if ROOT.name != "Magistras_v2":
    raise RuntimeError("Neteisingas projekto katalogas.")

if not EXP.is_dir():
    raise FileNotFoundError(EXP)

VAL = EXP / (
    "data/splits/"
    "densenet161_v2a_consensus_455_val108_v1/"
    "val.csv"
)

PREVIOUS = EXP / (
    "results/gradcam/"
    "densenet161_v1_vs_v2a_val35_v1/"
    "gradcam_per_image_results.csv"
)

MODEL_V2A = EXP / (
    "models/densenet161/"
    "mura_mendeley_consensus_v2a/"
    "best_model.pt"
)

MODEL_V2B = EXP / (
    "models/densenet161/"
    "mura_mendeley_consensus_v2b_negative_572/"
    "best_model.pt"
)

BBOX_ROOT = ROOT / (
    "data/master/annotations/fracture_bbox"
)

MURA_ROOT = (
    ROOT / "data/raw/MURA-v1.1"
).resolve()

OUT = EXP / (
    "results/gradcam/"
    "densenet161_v1_v2a_v2b_val35_v1"
)

for path in [VAL, PREVIOUS, MODEL_V2A, MODEL_V2B]:
    if not path.is_file():
        raise FileNotFoundError(path)

if not BBOX_ROOT.is_dir():
    raise FileNotFoundError(BBOX_ROOT)

if OUT.exists():
    raise FileExistsError(
        f"Rezultatai jau egzistuoja: {OUT}"
    )

if not OUT.resolve().is_relative_to(EXP.resolve()):
    raise RuntimeError("Draudziama rasyti uz EXP ribu.")

print("\n==========================================")
print("GRAD-CAM V1 / V2A / V2B - VALID35")
print("==========================================")


# ==========================================
# 2. VALID35 IR ANKSTESNI REZULTATAI
# ==========================================

val = pd.read_csv(
    VAL,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

previous = pd.read_csv(
    PREVIOUS,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

if len(val) != 108:
    raise RuntimeError("VALID turi buti 108.")

if len(previous) != 35:
    raise RuntimeError("Ankstesnis Grad-CAM turi buti 35.")

positives = val[val["label"] == "1"].copy()

if len(positives) != 36:
    raise RuntimeError("Tiketasi 36 teigiamu.")

for table in [positives, previous]:
    table["sha256"] = (
        table["sha256"].str.strip().str.lower()
    )

if previous["sha256"].duplicated().any():
    raise RuntimeError("Ankstesniame rezultate yra dublikatu.")

for column in [
    "v1_common_hit",
    "v2a_common_hit",
    "v1_native_hit",
    "v2a_native_hit"
]:
    previous[column] = pd.to_numeric(
        previous[column],
        errors="raise"
    ).astype(int)

if int(previous["v1_common_hit"].sum()) != 15:
    raise RuntimeError("V1 rezultatas nesutampa su 15/35.")

if int(previous["v2a_common_hit"].sum()) != 20:
    raise RuntimeError("V2a rezultatas nesutampa su 20/35.")

print("\nAnkstesnis V1: 15/35")
print("Ankstesnis V2a: 20/35")


# ==========================================
# 3. BBOX INDEKSAS
# ==========================================

bbox_map = {}

for path in BBOX_ROOT.rglob("*.txt"):

    if re.fullmatch(r"[0-9a-fA-F]{64}", path.stem):

        bbox_map.setdefault(
            path.stem.lower(), []
        ).append(path)


def read_boxes(sha):

    paths = sorted(bbox_map.get(sha, []))

    if not paths:
        return []

    annotations = []

    for path in paths:

        boxes = []

        for line in path.read_text(
            encoding="utf-8-sig"
        ).splitlines():

            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5 or int(parts[0]) != 0:
                raise RuntimeError(
                    f"Netinkamas BBox: {path}"
                )

            cx, cy, w, h = map(float, parts[1:])

            if not all(
                np.isfinite([cx, cy, w, h])
            ):
                raise RuntimeError("Netinkamos koordinates.")

            if not (
                0 <= cx <= 1
                and 0 <= cy <= 1
                and 0 < w <= 1
                and 0 < h <= 1
            ):
                raise RuntimeError("BBox koordinates uz ribu.")

            boxes.append((cx, cy, w, h))

        annotations.append(sorted(boxes))

    for item in annotations[1:]:

        if item != annotations[0]:
            raise RuntimeError(
                f"Prieštaraujancios BBox anotacijos: {sha}"
            )

    return annotations[0]


records = []

for _, row in positives.iterrows():

    sha = row["sha256"]

    boxes = read_boxes(sha)

    if not boxes:
        continue

    records.append({
        "sha256": sha,
        "image_id": row["image_id"],
        "image_path": row["image_path"],
        "patient_id": row["patient_id"],
        "boxes": boxes
    })

if len(records) != 35:
    raise RuntimeError(
        f"Tiketasi 35 BBox atveju, gauta {len(records)}."
    )

if set(r["sha256"] for r in records) != set(previous.sha256):
    raise RuntimeError(
        "VALID35 nesutampa su ankstesniu Grad-CAM."
    )

print("VALID su BBox:", len(records))
print(
    "Pacientai:",
    len(set(r["patient_id"] for r in records))
)


# ==========================================
# 4. VIENODAS V2A IR V2B PREPROCESSING
# ==========================================

SIZE = 320

transform = transforms.Compose([
    transforms.Resize((SIZE, SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def make_mask(image_size, boxes):

    width, height = image_size

    mask = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(mask)

    for cx, cy, bw, bh in boxes:

        x1 = max(
            0,
            int(np.floor((cx - bw / 2) * width))
        )

        y1 = max(
            0,
            int(np.floor((cy - bh / 2) * height))
        )

        x2 = min(
            width - 1,
            int(np.ceil((cx + bw / 2) * width)) - 1
        )

        y2 = min(
            height - 1,
            int(np.ceil((cy + bh / 2) * height)) - 1
        )

        if x2 < x1 or y2 < y1:
            raise RuntimeError("Netinkamas BBox.")

        draw.rectangle(
            [x1, y1, x2, y2],
            fill=255
        )

    mask = mask.resize(
        (SIZE, SIZE),
        Image.Resampling.NEAREST
    )

    return np.asarray(mask) > 127


# ==========================================
# 5. MODELIU IKELIMAS
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print("\nIreginys:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


def load_model(path):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    model = models.densenet161(weights=None)

    model.classifier = nn.Linear(
        model.classifier.in_features,
        1
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model = model.to(device)
    model.eval()

    return model


model_v2a = load_model(MODEL_V2A)
model_v2b = load_model(MODEL_V2B)


# ==========================================
# 6. GRAD-CAM
# ==========================================

def make_gradcam(model, tensor):

    activations = []

    def forward_hook(module, inputs, output):
        activations.append(output)

    handle = (
        model.features.denseblock4
        .register_forward_hook(forward_hook)
    )

    try:

        with torch.enable_grad():

            x = tensor.unsqueeze(0).to(device)

            logit = model(x).reshape(-1)[0]

            if len(activations) != 1:
                raise RuntimeError(
                    "Grad-CAM aktyvacijos nerastos."
                )

            features = activations[0]

            gradients = torch.autograd.grad(
                logit,
                features
            )[0]

            weights = gradients.mean(
                dim=(2, 3),
                keepdim=True
            )

            cam = torch.relu(
                (weights * features).sum(
                    dim=1,
                    keepdim=True
                )
            )

            cam = F.interpolate(
                cam,
                size=(SIZE, SIZE),
                mode="bilinear",
                align_corners=False
            )

            cam = (
                cam[0, 0]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            probability = float(
                torch.sigmoid(logit.detach())
                .cpu()
                .item()
            )

    finally:
        handle.remove()

    maximum = float(cam.max())

    if maximum > 0:
        cam = cam / maximum

    return cam, probability


# ==========================================
# 7. LOKALIZAVIMO RODIKLIAI
# ==========================================

def calculate_metrics(cam, mask):

    if cam.shape != mask.shape:
        raise RuntimeError("CAM ir BBox dydziai nesutampa.")

    if not mask.any():
        raise RuntimeError("Tuscia BBox kauke.")

    if float(cam.max()) <= 0:

        return {
            "hit": 0,
            "energy_inside": 0.0,
            "energy_enrichment": 0.0
        }

    peak = np.unravel_index(
        int(np.argmax(cam)),
        cam.shape
    )

    hit = int(mask[peak])

    total = float(cam.sum())

    inside = float(cam[mask].sum())

    energy = inside / total if total > 0 else 0.0

    enrichment = (
        energy / float(mask.mean())
        if mask.mean() > 0
        else 0.0
    )

    return {
        "hit": hit,
        "energy_inside": energy,
        "energy_enrichment": enrichment
    }


# ==========================================
# 8. VERTINIMAS
# ==========================================

rows = []

print("\n==========================================")
print("V2A / V2B LOKALIZAVIMO VERTINIMAS")
print("==========================================")

for index, record in enumerate(records, 1):

    path = Path(record["image_path"]).resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    if not path.is_relative_to(MURA_ROOT):
        raise RuntimeError("Vaizdas nera MURA kataloge.")

    with Image.open(path) as source:
        image = source.convert("RGB")

    mask = make_mask(
        image.size,
        record["boxes"]
    )

    tensor = transform(image)

    cam_v2a, prob_v2a = make_gradcam(
        model_v2a,
        tensor
    )

    cam_v2b, prob_v2b = make_gradcam(
        model_v2b,
        tensor
    )

    m_a = calculate_metrics(cam_v2a, mask)
    m_b = calculate_metrics(cam_v2b, mask)

    rows.append({
        "sha256": record["sha256"],
        "patient_id": record["patient_id"],
        "image_id": record["image_id"],

        "v2a_hit": m_a["hit"],
        "v2b_hit": m_b["hit"],

        "v2a_energy_inside": m_a["energy_inside"],
        "v2b_energy_inside": m_b["energy_inside"],

        "v2a_energy_enrichment":
            m_a["energy_enrichment"],

        "v2b_energy_enrichment":
            m_b["energy_enrichment"],

        "v2a_probability": prob_v2a,
        "v2b_probability": prob_v2b
    })

    print(
        f"[{index:02d}/35] "
        f"V2a={m_a['hit']} | "
        f"V2b={m_b['hit']} | "
        f"{record['patient_id']}",
        flush=True
    )


df = pd.DataFrame(rows)

# ==========================================
# 9. ANKSTESNIO V2A ATKURIMAS
# ==========================================

old = previous[
    [
        "sha256",
        "v1_common_hit",
        "v2a_common_hit",
        "v1_energy_inside",
        "v1_energy_enrichment"
    ]
].copy()

df = df.merge(
    old,
    on="sha256",
    how="left",
    validate="one_to_one"
)

if df["v2a_common_hit"].isna().any():
    raise RuntimeError("Nesutampa Grad-CAM vaizdai.")

if not (
    df["v2a_hit"].astype(int)
    == df["v2a_common_hit"].astype(int)
).all():
    raise RuntimeError(
        "V2a per-image rezultatai nesutampa "
        "su ankstesniu eksperimentu."
    )

print("\nV2a ankstesnis rezultatas atkurtas: TAIP")


# ==========================================
# 10. PALYGINIMAS
# ==========================================

v1_hits = int(df["v1_common_hit"].sum())
v2a_hits = int(df["v2a_hit"].sum())
v2b_hits = int(df["v2b_hit"].sum())

if v1_hits != 15 or v2a_hits != 20:
    raise RuntimeError("Ankstesniu modeliu rezultatai neteisingi.")

improved = int((
    (df["v2a_hit"] == 0)
    & (df["v2b_hit"] == 1)
).sum())

worsened = int((
    (df["v2a_hit"] == 1)
    & (df["v2b_hit"] == 0)
).sum())

print("\n==========================================")
print("GRAD-CAM V1 / V2A / V2B - REZULTATAI")
print("==========================================")

print("\n=== POINTING ACCURACY ===")

print(f"V1:  {v1_hits}/35 ({v1_hits/35:.2%})")
print(f"V2a: {v2a_hits}/35 ({v2a_hits/35:.2%})")
print(f"V2b: {v2b_hits}/35 ({v2b_hits/35:.2%})")

print("\n=== V2B VS V2A ===")

print(
    "Pointing Accuracy skirtumas:",
    f"{(v2b_hits-v2a_hits)/35:+.2%}"
)

print("V2b geriau:", improved)
print("V2b blogiau:", worsened)

print("\n=== CAM ENERGY ===")

for metric in ["energy_inside", "energy_enrichment"]:

    print(
        metric,
        "| V2a:",
        round(float(df[f"v2a_{metric}"].mean()), 4),
        "| V2b:",
        round(float(df[f"v2b_{metric}"].mean()), 4)
    )


# ==========================================
# 11. PACIENTU BOOTSTRAP
# ==========================================

rng = np.random.default_rng(20261003)

patients = df["patient_id"].to_numpy()
unique_patients = np.unique(patients)

groups = {
    p: np.where(patients == p)[0]
    for p in unique_patients
}

hits_a = df["v2a_hit"].to_numpy()
hits_b = df["v2b_hit"].to_numpy()

differences = []

for _ in range(3000):

    sample = rng.choice(
        unique_patients,
        size=len(unique_patients),
        replace=True
    )

    indices = np.concatenate([
        groups[p] for p in sample
    ])

    differences.append(
        float(
            hits_b[indices].mean()
            - hits_a[indices].mean()
        )
    )

low, high = np.percentile(
    differences,
    [2.5, 97.5]
)

print("\n=== 95% BOOTSTRAP INTERVALAS ===")

print(
    "V2b - V2a:",
    f"[{low:.4f}; {high:.4f}]"
)


# ==========================================
# 12. ISSAUGOJIMAS
# ==========================================

OUT.mkdir(
    parents=True,
    exist_ok=False
)

df.to_csv(
    OUT / "gradcam_v1_v2a_v2b_per_image.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "experiment": "DenseNet161_V1_V2a_V2b_GradCAM",
    "evaluation": "VALID35",
    "patients": int(len(unique_patients)),
    "layer": "denseblock4",
    "precision": "FP32",

    "v1_hits": v1_hits,
    "v2a_hits": v2a_hits,
    "v2b_hits": v2b_hits,

    "v1_pointing_accuracy": v1_hits / 35,
    "v2a_pointing_accuracy": v2a_hits / 35,
    "v2b_pointing_accuracy": v2b_hits / 35,

    "v2b_vs_v2a_improved": improved,
    "v2b_vs_v2a_worsened": worsened,

    "v2b_minus_v2a_bootstrap_95_ci": [
        float(low),
        float(high)
    ],

    "v2a_reproduced": True,

    "v1_preprocessing": "ResizeWithPadding",
    "v2a_preprocessing": "Resize_320x320",
    "v2b_preprocessing": "Resize_320x320",

    "note": (
        "Development-stage evaluation on validation "
        "images with BBox annotations. "
        "Not independent final test."
    ),

    "test_used": False,
    "secondary_used": False,
    "locked212_used": False
}

with (
    OUT / "gradcam_summary.json"
).open("x", encoding="utf-8") as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False
    )

fig, ax = plt.subplots(figsize=(7, 4.5))

names = [
    "DenseNet161 V1",
    "DenseNet161 V2a",
    "DenseNet161 V2b"
]

hits = [v1_hits, v2a_hits, v2b_hits]
values = [100 * h / 35 for h in hits]

bars = ax.bar(names, values, width=0.6)

for bar, count, value in zip(bars, hits, values):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 2,
        f"{count}/35 ({value:.1f}%)",
        ha="center"
    )

ax.set_ylim(0, 105)
ax.set_ylabel("Pointing accuracy (%)")
ax.set_title("DenseNet161 Grad-CAM localization")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    OUT / "GradCAM_V1_V2a_V2b_300dpi.png",
    dpi=300
)

plt.close(fig)

print("\n==========================================")
print("GRAD-CAM PALYGINIMAS BAIGTAS")
print("==========================================")

print("Rezultatai:", OUT)

print("\nJokie modeliai nepakeisti.")
print("TRAIN / VALID / TEST nepakeisti.")
print("BBox anotacijos nepakeistos.")
print("TEST / SECONDARY / LOCKED212 nenaudoti.")
