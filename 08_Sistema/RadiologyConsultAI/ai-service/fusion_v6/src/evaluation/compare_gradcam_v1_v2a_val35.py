from pathlib import Path
import sys
import json
import re

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image, ImageOps, ImageDraw
from torch import nn
from torchvision import models, transforms

from sklearn.metrics import roc_auc_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ==========================================
# 1. PROJEKTO KATALOGAI
# ==========================================

EXP = Path(__file__).resolve().parents[2]
ROOT = EXP.parent

if ROOT.name != "Magistras_v2":
    raise RuntimeError("Neteisingas pagrindinis projektas.")

if EXP.name != "Magistras_Naujas_Nepriklausomas_Tyrimas":
    raise RuntimeError("Neteisingas eksperimentas.")

sys.path.insert(0, str(EXP))

from src.data.densenet_dataset import get_eval_transform


VAL_PATH = EXP / (
    "data/splits/"
    "densenet161_v2a_consensus_455_val108_v1/"
    "val.csv"
)

V1_PATH = EXP / (
    "models/densenet161/"
    "mura_humerus_baseline_v1/"
    "best_model.pt"
)

V2_PATH = EXP / (
    "models/densenet161/"
    "mura_mendeley_consensus_v2a/"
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
    "densenet161_v1_vs_v2a_val35_v1"
)

SIZE = 320
SEED = 20261003

np.random.seed(SEED)
torch.manual_seed(SEED)


print("\n==========================================")
print("GRAD-CAM V1 VS V2A - VALID35")
print("==========================================")


# ==========================================
# 2. SAUGUMO PATIKROS
# ==========================================

for path in [VAL_PATH, V1_PATH, V2_PATH]:

    if not path.is_file():
        raise FileNotFoundError(path)

if not BBOX_ROOT.is_dir():
    raise FileNotFoundError(BBOX_ROOT)

if OUT.exists():
    raise FileExistsError(
        f"Rezultatai jau egzistuoja: {OUT}"
    )

if not OUT.resolve().is_relative_to(EXP.resolve()):
    raise RuntimeError("Draudziama rasyti uz EXP.")


# ==========================================
# 3. VALID DUOMENYS
# ==========================================

val = pd.read_csv(
    VAL_PATH,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

if len(val) != 108:
    raise RuntimeError("VALID turi buti 108 vaizdai.")

if val["sha256"].duplicated().any():
    raise RuntimeError("VALID turi dublikatu.")

positives = val[
    val["label"] == "1"
].copy()

if len(positives) != 36:
    raise RuntimeError("Teigiamu turi buti 36.")

print("\nVALID teigiami:", len(positives))


# ==========================================
# 4. BBOX ANOTACIJOS
# ==========================================

bbox_files = {}

for path in BBOX_ROOT.rglob("*.txt"):

    if re.fullmatch(
        r"[0-9a-fA-F]{64}",
        path.stem
    ):

        bbox_files.setdefault(
            path.stem.lower(),
            []
        ).append(path)


def read_boxes(path):

    boxes = []

    content = path.read_text(
        encoding="utf-8-sig"
    )

    for line in content.splitlines():

        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise RuntimeError(
                f"Netinkamas BBox formatas: {path}"
            )

        cls = int(parts[0])
        values = list(map(float, parts[1:]))

        if cls != 0:
            raise RuntimeError(
                f"Netiketa BBox klase: {path}"
            )

        if not np.isfinite(values).all():
            raise RuntimeError(
                f"Netinkamos BBox koordinates: {path}"
            )

        cx, cy, w, h = values

        if not (
            0 <= cx <= 1
            and 0 <= cy <= 1
            and 0 < w <= 1
            and 0 < h <= 1
        ):
            raise RuntimeError(
                f"Netinkamas BBox: {path}"
            )

        boxes.append((cx, cy, w, h))

    if not boxes:
        raise RuntimeError(
            f"Tuscia BBox anotacija: {path}"
        )

    return boxes


records = []

for _, row in positives.iterrows():

    sha = row["sha256"].strip().lower()

    paths = sorted(bbox_files.get(sha, []))

    if not paths:
        continue

    all_annotations = [
        read_boxes(path)
        for path in paths
    ]

    # Vieno SHA skirtingu failu konfliktu netoleruojame.
    reference = sorted(all_annotations[0])

    for annotation in all_annotations[1:]:

        if sorted(annotation) != reference:
            raise RuntimeError(
                f"Skirtingos to paties vaizdo BBox anotacijos: {sha}"
            )

    records.append({
        "image_id": row["image_id"],
        "image_path": row["image_path"],
        "patient_id": row["patient_id"],
        "sha256": sha,
        "boxes": reference,
        "bbox_files": len(paths)
    })


if len(records) != 35:
    raise RuntimeError(
        f"Tiketasi 35 BBox vaizdu, gauta {len(records)}."
    )

print("VALID su BBox:", len(records))
print(
    "Unikalus pacientai:",
    len(set(r["patient_id"] for r in records))
)


# ==========================================
# 5. BBOX KAUKES
# ==========================================

def original_bbox_mask(image_size, boxes):

    width, height = image_size

    mask = Image.new(
        "L",
        (width, height),
        0
    )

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
            raise RuntimeError("Netinkamas BBox plotas.")

        draw.rectangle(
            [x1, y1, x2, y2],
            fill=255
        )

    return mask


def get_masks(original_mask):

    # V1: proporcijas islaikantis paruosimas.
    native_v1 = ImageOps.pad(
        original_mask,
        (SIZE, SIZE),
        method=Image.Resampling.NEAREST,
        color=0
    )

    # V2a: tiesioginis Resize.
    native_v2 = original_mask.resize(
        (SIZE, SIZE),
        Image.Resampling.NEAREST
    )

    # Bendra originalaus vaizdo koord. sistema.
    common = original_mask.resize(
        (SIZE, SIZE),
        Image.Resampling.NEAREST
    )

    return (
        np.asarray(native_v1) > 127,
        np.asarray(native_v2) > 127,
        np.asarray(common) > 127
    )


# ==========================================
# 6. VAIZDU PARUOSIMAS
# ==========================================

transform_v1 = get_eval_transform()

transform_v2 = transforms.Compose([
    transforms.Resize(
        (SIZE, SIZE)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


# ==========================================
# 7. MODELIU IKELIMAS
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

    model = models.densenet161(
        weights=None
    )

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


model_v1 = load_model(V1_PATH)
model_v2 = load_model(V2_PATH)


# ==========================================
# 8. GRAD-CAM
# ==========================================

def make_gradcam(model, image_tensor):

    activations = []

    def forward_hook(module, inputs, output):
        activations.append(output)

    handle = (
        model.features.denseblock4
        .register_forward_hook(forward_hook)
    )

    try:

        with torch.enable_grad():

            x = image_tensor.unsqueeze(0).to(device)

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

            score = float(
                torch.sigmoid(logit.detach())
                .cpu()
                .item()
            )

    finally:
        handle.remove()

    maximum = float(cam.max())

    if maximum > 0:
        cam = cam / maximum

    return cam, score


# ==========================================
# 9. V1 CAM PERKELIMAS I BENDRAS KOORD.
# ==========================================

def to_common_coordinates(cam, image):

    # Tas pats proporciju islaikymo principas,
    # kuris naudojamas ImageOps.pad.
    contained = ImageOps.contain(
        image,
        (SIZE, SIZE),
        method=Image.Resampling.LANCZOS
    )

    width, height = contained.size

    left = round((SIZE - width) * 0.5)
    top = round((SIZE - height) * 0.5)

    if (
        left < 0 or top < 0
        or left + width > SIZE
        or top + height > SIZE
    ):
        raise RuntimeError(
            "Netinkamos padding koordinates."
        )

    cropped = cam[
        top:top + height,
        left:left + width
    ]

    if cropped.size == 0:
        raise RuntimeError("Tuscias CAM regionas.")

    common = Image.fromarray(
        cropped.astype(np.float32)
    ).resize(
        (SIZE, SIZE),
        Image.Resampling.BILINEAR
    )

    result = np.asarray(
        common,
        dtype=np.float32
    )

    maximum = float(result.max())

    if maximum > 0:
        result = result / maximum

    return result


# ==========================================
# 10. LOKALIZAVIMO RODIKLIAI
# ==========================================

def localization_metrics(cam, bbox_mask):

    if cam.shape != bbox_mask.shape:
        raise RuntimeError(
            "CAM ir BBox dydziai nesutampa."
        )

    if not bbox_mask.any():
        raise RuntimeError("Tuscia BBox kauke.")

    maximum = float(cam.max())

    if maximum <= 0:

        return {
            "pointing_hit": 0,
            "energy_inside": 0.0,
            "energy_enrichment": 0.0,
            "zero_cam": True
        }

    peak = np.unravel_index(
        int(np.argmax(cam)),
        cam.shape
    )

    hit = int(
        bbox_mask[peak]
    )

    total_energy = float(cam.sum())

    inside_energy = float(
        cam[bbox_mask].sum()
    )

    energy_fraction = (
        inside_energy / total_energy
        if total_energy > 0
        else 0.0
    )

    bbox_area_fraction = float(
        bbox_mask.mean()
    )

    enrichment = (
        energy_fraction / bbox_area_fraction
        if bbox_area_fraction > 0
        else 0.0
    )

    return {
        "pointing_hit": hit,
        "energy_inside": energy_fraction,
        "energy_enrichment": enrichment,
        "zero_cam": False
    }


# ==========================================
# 11. VALID35 EKSPERIMENTAS
# ==========================================

results = []

print("\n==========================================")
print("GRAD-CAM LOKALIZAVIMO VERTINIMAS")
print("==========================================")

for index, record in enumerate(records, 1):

    path = Path(record["image_path"]).resolve()

    if not path.is_file():
        raise FileNotFoundError(path)

    if not path.is_relative_to(MURA_ROOT):
        raise RuntimeError(
            f"Netinkamas MURA vaizdo kelias: {path}"
        )

    with Image.open(path) as source:
        image = source.convert("RGB")

    original_mask = original_bbox_mask(
        image.size,
        record["boxes"]
    )

    mask_v1, mask_v2, mask_common = get_masks(
        original_mask
    )

    # V1 - originalus preprocessing.
    tensor_v1 = transform_v1(image)

    cam_v1, probability_v1 = make_gradcam(
        model_v1,
        tensor_v1
    )

    # V2a - originalus preprocessing.
    tensor_v2 = transform_v2(image)

    cam_v2, probability_v2 = make_gradcam(
        model_v2,
        tensor_v2
    )

    # Lokalizacija savose 320x320 koordinatese.
    v1_native = localization_metrics(
        cam_v1,
        mask_v1
    )

    v2_native = localization_metrics(
        cam_v2,
        mask_v2
    )

    # CAM perkeliamas i bendra koord. sistema.
    cam_v1_common = to_common_coordinates(
        cam_v1,
        image
    )

    cam_v2_common = cam_v2

    # Vienodos BBox koordinates abiem modeliams.
    v1_common = localization_metrics(
        cam_v1_common,
        mask_common
    )

    v2_common = localization_metrics(
        cam_v2_common,
        mask_common
    )

    row = {
        "image_id": record["image_id"],
        "patient_id": record["patient_id"],
        "sha256": record["sha256"],
        "bbox_count": len(record["boxes"]),

        "v1_probability": probability_v1,
        "v2a_probability": probability_v2,

        "v1_native_hit":
            v1_native["pointing_hit"],

        "v2a_native_hit":
            v2_native["pointing_hit"],

        "v1_common_hit":
            v1_common["pointing_hit"],

        "v2a_common_hit":
            v2_common["pointing_hit"],

        "v1_energy_inside":
            v1_common["energy_inside"],

        "v2a_energy_inside":
            v2_common["energy_inside"],

        "v1_energy_enrichment":
            v1_common["energy_enrichment"],

        "v2a_energy_enrichment":
            v2_common["energy_enrichment"],

        "v1_zero_cam":
            v1_common["zero_cam"],

        "v2a_zero_cam":
            v2_common["zero_cam"]
    }

    results.append(row)

    print(
        f"[{index:02d}/35] "
        f"V1 hit={row['v1_common_hit']} | "
        f"V2a hit={row['v2a_common_hit']} | "
        f"{record['patient_id']}",
        flush=True
    )


df = pd.DataFrame(results)

if len(df) != 35:
    raise RuntimeError("Netinkamas rezultatu kiekis.")


# ==========================================
# 12. SUVESTINE
# ==========================================

v1_native_hits = int(
    df["v1_native_hit"].sum()
)

v2_native_hits = int(
    df["v2a_native_hit"].sum()
)

v1_hits = int(
    df["v1_common_hit"].sum()
)

v2_hits = int(
    df["v2a_common_hit"].sum()
)

v1_accuracy = v1_hits / 35
v2_accuracy = v2_hits / 35

improved = int(
    (
        (df["v1_common_hit"] == 0)
        & (df["v2a_common_hit"] == 1)
    ).sum()
)

worsened = int(
    (
        (df["v1_common_hit"] == 1)
        & (df["v2a_common_hit"] == 0)
    ).sum()
)

print("\n==========================================")
print("GRAD-CAM V1 VS V2A - REZULTATAI")
print("==========================================")

print("\n=== ORIGINALIOS KOORDINATES ===")

print(
    "V1 native:",
    f"{v1_native_hits}/35",
    f"({v1_native_hits/35:.2%})"
)

print(
    "V2a native:",
    f"{v2_native_hits}/35",
    f"({v2_native_hits/35:.2%})"
)

print("\n=== BENDROS KOORDINATES ===")

print(
    "V1:",
    f"{v1_hits}/35",
    f"({v1_accuracy:.2%})"
)

print(
    "V2a:",
    f"{v2_hits}/35",
    f"({v2_accuracy:.2%})"
)

print(
    "Pointing Accuracy skirtumas:",
    f"{v2_accuracy-v1_accuracy:+.2%}"
)

print("\n=== KURIUOSE ATVEJUOSE PAKEITE REZULTATA ===")

print("V2a geriau:", improved)
print("V2a blogiau:", worsened)

print("\n=== CAM ENERGY ===")

for metric in [
    "energy_inside",
    "energy_enrichment"
]:

    mean_v1 = df[f"v1_{metric}"].mean()
    mean_v2 = df[f"v2a_{metric}"].mean()

    print(
        f"{metric}: "
        f"V1={mean_v1:.4f} | "
        f"V2a={mean_v2:.4f}"
    )


# ==========================================
# 13. PACIENTU LYGMENS BOOTSTRAP
# ==========================================

rng = np.random.default_rng(SEED)

patients = df["patient_id"].to_numpy()
unique_patients = np.unique(patients)

groups = {
    patient: np.where(
        patients == patient
    )[0]
    for patient in unique_patients
}

hits_v1 = df["v1_common_hit"].to_numpy()
hits_v2 = df["v2a_common_hit"].to_numpy()

differences = []

for _ in range(2000):

    sample = rng.choice(
        unique_patients,
        size=len(unique_patients),
        replace=True
    )

    indices = np.concatenate([
        groups[patient]
        for patient in sample
    ])

    difference = (
        hits_v2[indices].mean()
        - hits_v1[indices].mean()
    )

    differences.append(float(difference))

ci_low, ci_high = np.percentile(
    differences,
    [2.5, 97.5]
)

print("\n=== 95% BOOTSTRAP INTERVALAS ===")

print(
    "Pointing Accuracy skirtumas:",
    f"{v2_accuracy-v1_accuracy:+.4f}"
)

print(
    "95% CI:",
    f"[{ci_low:.4f}; {ci_high:.4f}]"
)


# ==========================================
# 14. ANKSTESNIO V1 PATIKRA
# ==========================================

REFERENCE_V1_HITS = 15

baseline_reproduced = (
    v1_native_hits == REFERENCE_V1_HITS
)

print("\n=== ANKSTESNIO V1 REZULTATO PATIKRA ===")

print("Ankstesnis V1:", "15/35")

print(
    "Dabartinis V1 native:",
    f"{v1_native_hits}/35"
)

print(
    "Sutampa:",
    baseline_reproduced
)

if not baseline_reproduced:

    print(
        "PASTABA: V1 rezultatas nesutampa su "
        "ankstesniu eksperimentu. "
        "Reikia palyginti Grad-CAM realizacija "
        "ir BBox koordinaciu metodika."
    )


# ==========================================
# 15. REZULTATU ISSAUGOJIMAS
# ==========================================

OUT.mkdir(
    parents=True,
    exist_ok=False
)

df.to_csv(
    OUT / "gradcam_per_image_results.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "experiment": "DenseNet161_V1_vs_V2a_GradCAM",
    "split": "VALID108_positive_with_bbox",
    "images": 35,
    "patients": int(len(unique_patients)),
    "target_class": 1,
    "layer": "denseblock4",
    "precision": "FP32",

    "v1_preprocessing": "ResizeWithPadding",
    "v2a_preprocessing": "Resize_320x320",

    "common_coordinate_system": True,

    "v1_native_hits": v1_native_hits,
    "v2a_native_hits": v2_native_hits,

    "v1_common_hits": v1_hits,
    "v2a_common_hits": v2_hits,

    "v1_pointing_accuracy": v1_accuracy,
    "v2a_pointing_accuracy": v2_accuracy,

    "difference_v2a_minus_v1":
        v2_accuracy - v1_accuracy,

    "bootstrap_95_ci": [
        float(ci_low),
        float(ci_high)
    ],

    "improved_cases": improved,
    "worsened_cases": worsened,

    "reference_v1_hits": REFERENCE_V1_HITS,
    "reference_v1_reproduced": baseline_reproduced,

    "method_note": (
        "Both models use the same Grad-CAM calculation "
        "and denseblock4 target layer. "
        "Their native preprocessing differs. "
        "Heatmaps are additionally mapped to a "
        "shared normalized image coordinate system. "
        "This is a development-stage VALID experiment."
    ),

    "test_used": False,
    "secondary_used": False,
    "locked_212_used": False,

    "models_modified": False,
    "annotations_modified": False
}

with (
    OUT / "gradcam_comparison_summary.json"
).open("x", encoding="utf-8") as f:

    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False
    )


# ==========================================
# 16. PALYGINIMO GRAFIKAS
# ==========================================

fig, ax = plt.subplots(
    figsize=(6.3, 4.2)
)

values = [
    100 * v1_accuracy,
    100 * v2_accuracy
]

bars = ax.bar(
    ["DenseNet161 V1", "DenseNet161 V2a"],
    values,
    width=0.55
)

for bar, hits, value in zip(
    bars,
    [v1_hits, v2_hits],
    values
):

    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 2,
        f"{hits}/35 ({value:.1f}%)",
        ha="center",
        fontsize=11
    )

ax.set_ylim(0, 110)

ax.set_ylabel(
    "Pointing accuracy (%)"
)

ax.set_title(
    "Grad-CAM fracture localization comparison"
)

ax.grid(
    axis="y",
    alpha=0.2
)

ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    OUT / "GradCAM_Pointing_Accuracy_300dpi.png",
    dpi=300
)

plt.close(fig)


# ==========================================
# 17. GALUTINE INFORMACIJA
# ==========================================

print("\n==========================================")
print("GRAD-CAM PALYGINIMAS BAIGTAS")
print("==========================================")

print("\nRezultatai:", OUT)

print("\nSukurti failai:")
print("gradcam_per_image_results.csv")
print("gradcam_comparison_summary.json")
print("GradCAM_Pointing_Accuracy_300dpi.png")

print("\nOriginalus projektas nepakeistas.")
print("V1 ir V2a modeliai nepakeisti.")
print("BBox anotacijos nepakeistos.")
print("TEST / SECONDARY / LOCKED212 nenaudoti.")
