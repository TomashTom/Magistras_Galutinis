from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image, ImageOps
from torchvision import transforms

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))

from src.xai.gradcam_densenet161 import build_model
from src.data.densenet_dataset import (
    ResizeWithPadding,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

VERSIONS = ("v4", "v5")

MODEL_NAMES = [
    "DenseNet_V3A",
    "DenseNet_V3B",
    "DenseNet_V3C",
    "DenseNet_V3D",
    "DenseNet_V3E",
    "DenseNet_V3F",
]

LAYERS = [
    "denseblock2",
    "denseblock3",
    "denseblock4",
    "norm5",
]

OUT = EXP / "results/gradcam_v4_v5_layer_selection"

EXPECTED = {
    "v4": {"val": 523, "fracture": 260},
    "v5": {"val": 634, "fracture": 282},
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def checkpoint_path(version, name):
    return (
        EXP
        / f"results/classification_{version}_mixed"
        / "dense_training_workspace/models/densenet161"
        / name
        / "best_model.pt"
    )


def config_path(version, name):
    return (
        EXP
        / f"results/classification_{version}_mixed"
        / "dense_training_workspace/results/classification"
        / name
        / "run_config.json"
    )


def manifest_path(version):
    return (
        EXP
        / f"data/derived/detection_{version}_mixed_v1"
        / "source_manifest.csv"
    )


def classification_val_path(version):
    folder = (
        "classification_v4_mixed_80_10_10"
        if version == "v4"
        else "classification_v5_mixed_v2"
    )
    return EXP / "data/splits" / folder / "val.csv"


def load_cases(version):
    manifest = manifest_path(version)
    df = pd.read_csv(manifest)

    needed = [
        "sha256", "split", "class_id",
        "image_path", "label_path",
    ]

    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise RuntimeError(f"{version}: truksta {missing}")

    val = df[df["split"] == "val"].copy()

    expected = EXPECTED[version]

    if len(val) != expected["val"]:
        raise RuntimeError(
            f"{version}: netinkamas VALID dydis {len(val)}"
        )

    positive = val[val["class_id"] == 1].copy()

    if len(positive) != expected["fracture"]:
        raise RuntimeError(
            f"{version}: netinkamas teigiamu atveju kiekis"
        )

    if val["sha256"].duplicated().any():
        raise RuntimeError(f"{version}: kartojasi SHA256")

    # Patikriname, kad Grad-CAM VALID atitinka klasifikatoriaus VALID.
    cls_val_path = classification_val_path(version)

    cls_val = pd.read_csv(cls_val_path)

    if "sha256" not in cls_val.columns:
        raise RuntimeError(
            f"{version}: classification VALID neturi SHA256"
        )

    sha_detection = set(val["sha256"].astype(str).str.lower())
    sha_classification = set(
        cls_val["sha256"].astype(str).str.lower()
    )

    if sha_detection != sha_classification:
        raise RuntimeError(
            f"{version}: klasifikavimo ir detekcijos "
            "VALID SHA256 nesutampa. "
            "Eksperimentas stabdomas."
        )

    for row in positive.itertuples():
        image = Path(row.image_path)
        label = Path(row.label_path)

        if not image.is_file():
            raise FileNotFoundError(image)

        if not label.is_file():
            raise FileNotFoundError(label)

        if not label.read_text(encoding="utf-8").strip():
            raise RuntimeError(
                f"Teigiamas atvejis be BBox: {label}"
            )

    positive = positive.sort_values("sha256").reset_index(drop=True)

    return positive, sha256(manifest), sha256(cls_val_path)


def load_boxes(path):
    boxes = []

    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        parts = line.split()

        if len(parts) != 5:
            raise RuntimeError(f"Netinkama BBox anotacija: {path}")

        values = list(map(float, parts))
        cls, x, y, w, h = values

        if (
            cls != 0
            or not all(np.isfinite(values))
            or not all(0 <= z <= 1 for z in (x, y, w, h))
            or w <= 0
            or h <= 0
            or x - w / 2 < -1e-5
            or y - h / 2 < -1e-5
            or x + w / 2 > 1 + 1e-5
            or y + h / 2 > 1 + 1e-5
        ):
            raise RuntimeError(f"Netinkamos BBox reiksmes: {path}")

        boxes.append((x, y, w, h))

    if not boxes:
        raise RuntimeError(f"Nera BBox: {path}")

    return boxes


def bbox_mask(image, boxes, size):
    width, height = image.size

    # Tokia pati contain + centering logika kaip ImageOps.pad.
    resized = ImageOps.contain(
        image,
        (size, size),
        method=Image.Resampling.LANCZOS,
    )

    rw, rh = resized.size

    offset_x = round((size - rw) * 0.5)
    offset_y = round((size - rh) * 0.5)

    sx = rw / width
    sy = rh / height

    mask = np.zeros((size, size), dtype=bool)

    for x, y, w, h in boxes:
        x1 = (x - w / 2) * width * sx + offset_x
        x2 = (x + w / 2) * width * sx + offset_x

        y1 = (y - h / 2) * height * sy + offset_y
        y2 = (y + h / 2) * height * sy + offset_y

        x1 = max(0, int(np.floor(x1)))
        y1 = max(0, int(np.floor(y1)))
        x2 = min(size, int(np.ceil(x2)))
        y2 = min(size, int(np.ceil(y2)))

        if x2 <= x1 or y2 <= y1:
            raise RuntimeError("BBox tapo tuscias po transformacijos")

        mask[y1:y2, x1:x2] = True

    if not mask.any():
        raise RuntimeError("Tuscia BBox kauke")

    return mask


def load_network(path, device):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=False,
    )

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state = checkpoint["model_state_dict"]
    else:
        state = checkpoint

    clean = {
        str(k).removeprefix("module."): v
        for k, v in state.items()
    }

    model = build_model()
    model.load_state_dict(clean, strict=True)
    model = model.to(device)
    model.eval()

    return model


class MultiLayerGradCAM:
    def __init__(self, model):
        self.model = model
        self.activations = {}
        self.gradients = {}
        self.handles = []

        for name in LAYERS:
            layer = getattr(model.features, name)

            self.handles.append(
                layer.register_forward_hook(self.make_hook(name))
            )

    def make_hook(self, name):
        def hook(module, inputs, output):
            self.activations[name] = output

            if output.requires_grad:
                output.register_hook(
                    lambda grad, n=name:
                    self.gradients.__setitem__(n, grad)
                )

        return hook

    def calculate(self, tensor, size):
        self.activations.clear()
        self.gradients.clear()

        self.model.zero_grad(set_to_none=True)

        with torch.enable_grad():
            logit = self.model(tensor).reshape(-1)[0]

            # Visada aiskiname FRACTURE klase.
            logit.backward()

        probability = float(
            torch.sigmoid(logit.detach()).item()
        )

        maps = {}

        for name in LAYERS:
            if (
                name not in self.activations
                or name not in self.gradients
            ):
                raise RuntimeError(
                    f"Truksta Grad-CAM duomenu: {name}"
                )

            activation = self.activations[name].detach()
            gradient = self.gradients[name].detach()

            weights = gradient.mean(
                dim=(2, 3),
                keepdim=True,
            )

            cam = (weights * activation).sum(
                dim=1,
                keepdim=True,
            )

            cam = F.relu(cam)

            cam = F.interpolate(
                cam,
                size=(size, size),
                mode="bilinear",
                align_corners=False,
            )

            cam = cam[0, 0]

            low = cam.min()
            high = cam.max()

            if float(high - low) > 1e-12:
                cam = (cam - low) / (high - low)
            else:
                cam = torch.zeros_like(cam)

            maps[name] = cam.cpu().numpy()

        return maps, probability

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def metrics(cam, mask):
    total = float(cam.sum())
    area_fraction = float(mask.mean())

    if not np.isfinite(cam).all():
        raise RuntimeError("Grad-CAM turi netinkamu reiksmiu")

    if total <= 1e-12:
        return {
            "pointing": 0.0,
            "energy_inside": 0.0,
            "enrichment": 0.0,
            "empty_cam": 1,
        }

    yy, xx = np.unravel_index(
        int(np.argmax(cam)),
        cam.shape,
    )

    energy = float(cam[mask].sum() / total)

    return {
        "pointing": float(mask[yy, xx]),
        "energy_inside": energy,
        "enrichment": energy / max(area_fraction, 1e-12),
        "empty_cam": 0,
    }


def save_csv_atomic(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def process_model(version, name, cases, manifest_sha,
                  cls_val_sha, device, smoke=False):

    config_file = config_path(version, name)
    model_file = checkpoint_path(version, name)

    if not config_file.is_file():
        raise FileNotFoundError(config_file)

    if not model_file.is_file():
        raise FileNotFoundError(model_file)

    config = json.loads(
        config_file.read_text(encoding="utf-8")
    )

    size = int(config["image_size"])

    if size not in (320, 384):
        raise RuntimeError(
            f"{version}/{name}: netiketas dydis {size}"
        )

    model_sha = sha256(model_file)

    folder = OUT / version / name
    result_csv = folder / "gradcam_per_image.csv"
    done_file = folder / "_GRADCAM_COMPLETED.json"

    if not smoke and done_file.exists():
        info = json.loads(
            done_file.read_text(encoding="utf-8")
        )

        expected_info = {
            "model_sha256": model_sha,
            "manifest_sha256": manifest_sha,
            "classification_val_sha256": cls_val_sha,
            "image_size": size,
            "num_images": len(cases),
            "layers": LAYERS,
        }

        if all(info.get(k) == v for k, v in expected_info.items()):
            if result_csv.is_file():
                saved = pd.read_csv(result_csv)

                if (
                    len(saved) == len(cases) * len(LAYERS)
                    and set(saved["layer"]) == set(LAYERS)
                    and saved.groupby(
                        ["sha256", "layer"]
                    ).size().eq(1).all()
                ):
                    print(f"SKIP {version}/{name}: jau baigtas")
                    return saved

        raise RuntimeError(
            f"{version}/{name}: esami rezultatai neatitinka "
            "dabartines konfiguracijos; neperrasome"
        )

    if not smoke and (result_csv.exists() or folder.exists()):
        raise RuntimeError(
            f"{version}/{name}: rastas neuzbaigtas rezultatu "
            "katalogas. Nepersirasome automatiskai: "
            f"{folder}"
        )

    print(
        f"\nSTART {version.upper()} {name} "
        f"| image_size={size} | images={len(cases)}",
        flush=True,
    )

    model = load_network(model_file, device)
    gradcam = MultiLayerGradCAM(model)

    preprocess = transforms.Compose([
        ResizeWithPadding(size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])

    rows = []
    subset = cases.head(1) if smoke else cases

    try:
        for index, row in enumerate(
            subset.itertuples(index=False), 1
        ):
            image = Image.open(row.image_path).convert("RGB")

            boxes = load_boxes(row.label_path)
            gt_mask = bbox_mask(image, boxes, size)

            tensor = preprocess(image).unsqueeze(0).to(device)

            cams, probability = gradcam.calculate(
                tensor, size
            )

            for layer in LAYERS:
                result = metrics(cams[layer], gt_mask)

                rows.append({
                    "version": version,
                    "model": name,
                    "sha256": row.sha256,
                    "layer": layer,
                    "fracture_probability": probability,
                    "pointing": result["pointing"],
                    "energy_inside": result["energy_inside"],
                    "enrichment": result["enrichment"],
                    "empty_cam": result["empty_cam"],
                    "bbox_area_fraction": float(gt_mask.mean()),
                    "image_size": size,
                })

            if index % 25 == 0 or index == len(subset):
                print(
                    f"{version}/{name}: "
                    f"{index}/{len(subset)}",
                    flush=True,
                )

            del tensor, cams

    finally:
        gradcam.close()
        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    result = pd.DataFrame(rows)

    if not smoke:
        folder.mkdir(parents=True, exist_ok=False)

        save_csv_atomic(result, result_csv)

        info = {
            "version": version,
            "model": name,
            "model_sha256": model_sha,
            "manifest_sha256": manifest_sha,
            "classification_val_sha256": cls_val_sha,
            "image_size": size,
            "num_images": len(cases),
            "layers": LAYERS,
            "test_used": False,
        }

        done_file.write_text(
            json.dumps(info, indent=2),
            encoding="utf-8",
        )

    return result


def summarize(all_results):
    data = pd.concat(all_results, ignore_index=True)

    summary = (
        data.groupby(["version", "model", "layer"])
        .agg(
            images=("sha256", "nunique"),
            pointing_accuracy=("pointing", "mean"),
            energy_inside=("energy_inside", "mean"),
            energy_enrichment=("enrichment", "mean"),
            empty_cams=("empty_cam", "sum"),
        )
        .reset_index()
    )

    selected = []

    for (version, model), group in summary.groupby(
        ["version", "model"]
    ):
        best = group.sort_values(
            [
                "pointing_accuracy",
                "energy_enrichment",
                "energy_inside",
            ],
            ascending=[False, False, False],
        ).iloc[0]

        selected.append(best)

    selected = pd.DataFrame(selected)

    save_csv_atomic(
        summary,
        OUT / "V4_V5_48_layer_metrics.csv",
    )

    save_csv_atomic(
        selected,
        OUT / "V4_V5_12_selected_layers.csv",
    )

    print("\n" + "=" * 95)
    print("GRAD-CAM REZULTATAI")
    print("=" * 95)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nGERIAUSI SLUOKSNIAI:")

    print(
        selected[
            [
                "version",
                "model",
                "layer",
                "pointing_accuracy",
                "energy_enrichment",
                "energy_inside",
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Vieno vaizdo Grad-CAM patikra",
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type != "cuda":
        raise RuntimeError(
            "Pilnam tyrimui reikalingas CUDA GPU"
        )

    print("=" * 95)
    print("V4 / V5 DENSENET161 GRAD-CAM LAYER SELECTION")
    print("=" * 95)
    print("GPU:", torch.cuda.get_device_name(0))

    all_results = []

    for version in VERSIONS:
        cases, manifest_sha, cls_val_sha = load_cases(version)

        print(
            f"\n{version.upper()}: "
            f"{len(cases)} VALID fracture images"
        )

        for name in MODEL_NAMES:
            result = process_model(
                version,
                name,
                cases,
                manifest_sha,
                cls_val_sha,
                device,
                smoke=args.smoke,
            )

            all_results.append(result)

            if args.smoke:
                print("\nSMOKE TEST SUCCESS")
                print(result.to_string(index=False))
                print("Jokie rezultatu failai nesukurti.")
                return

    summarize(all_results)

    print("\n" + "=" * 95)
    print("VISI V4 IR V5 GRAD-CAM EKSPERIMENTAI BAIGTI")
    print("=" * 95)
    print("Rezultatai:", OUT)
    print("TEST515 NENAUDOTAS.")


if __name__ == "__main__":
    main()
