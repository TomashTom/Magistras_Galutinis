from pathlib import Path
import sys
import json
import hashlib
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))

import run_v4_v5_gradcam_layer_selection as old

from src.data.densenet_dataset import (
    ResizeWithPadding,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

OUT = EXP / "results/gradcam_v4_v5_improved_v2"

EXPERIMENTS = [
    ("v4", "DenseNet_V3F"),
    ("v5", "DenseNet_V3D"),
]

LAYERS = ["denseblock3", "denseblock4"]

METHODS = [
    "GradCAM_denseblock3",
    "GradCAM_denseblock4",
    "LayerCAM_denseblock3",
    "LayerCAM_denseblock4",
    "GradCAM_Fusion_3_4",
    "LayerCAM_Fusion_3_4",
]


def normalize(cam):
    low = cam.min()
    high = cam.max()

    if float(high - low) > 1e-12:
        return (cam - low) / (high - low)

    return torch.zeros_like(cam)


class CAMMethods:

    def __init__(self, model):
        self.model = model
        self.activations = {}
        self.gradients = {}
        self.handles = []

        for name in LAYERS:
            layer = getattr(model.features, name)

            self.handles.append(
                layer.register_forward_hook(
                    self.make_hook(name)
                )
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

            # Paaiskiname FRACTURE klase.
            logit.backward()

        probability = float(
            torch.sigmoid(logit.detach()).item()
        )

        maps = {}

        for name in LAYERS:

            a = self.activations[name].detach()
            g = self.gradients[name].detach()

            # STANDARTINIS GRAD-CAM
            weights = g.mean(
                dim=(2, 3),
                keepdim=True,
            )

            standard = F.relu(
                (weights * a).sum(
                    dim=1,
                    keepdim=True,
                )
            )

            # LAYERCAM
            # Vietiniai teigiami gradientai.
            layercam = F.relu(
                (F.relu(g) * a).sum(
                    dim=1,
                    keepdim=True,
                )
            )

            for method, cam in [
                ("GradCAM", standard),
                ("LayerCAM", layercam),
            ]:

                cam = F.interpolate(
                    cam,
                    size=(size, size),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]

                maps[f"{method}_{name}"] = (
                    normalize(cam)
                    .cpu()
                    .numpy()
                )

        # Is anksto nustatyti vienodi 0.5/0.5 svoriai.
        # BBox neitraukiami i derinimo formule.
        for method in ["GradCAM", "LayerCAM"]:

            a = maps[f"{method}_denseblock3"]
            b = maps[f"{method}_denseblock4"]

            fused = 0.5 * a + 0.5 * b

            maps[f"{method}_Fusion_3_4"] = (
                fused / max(float(fused.max()), 1e-12)
            )

        return maps, probability

    def close(self):
        for handle in self.handles:
            handle.remove()


def distance_to_bbox(cam, mask):
    y, x = np.unravel_index(
        int(np.argmax(cam)),
        cam.shape,
    )

    if mask[y, x]:
        return 0.0

    ys, xs = np.where(mask)

    distance = np.sqrt(
        (xs - x) ** 2 + (ys - y) ** 2
    ).min()

    return float(distance)


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def run_experiment(version, name, device, smoke):

    cases, manifest_sha, val_sha = (
        old.load_cases(version)
    )

    config_path = old.config_path(version, name)
    model_path = old.checkpoint_path(version, name)

    config = json.loads(
        config_path.read_text(encoding="utf-8")
    )

    size = int(config["image_size"])
    model_sha = sha256_file(model_path)

    folder = OUT / version / name

    csv_path = folder / "improved_cam_per_image.csv"
    completed_path = folder / "_COMPLETED.json"

    signature = {
        "version": version,
        "model": name,
        "model_sha256": model_sha,
        "manifest_sha256": manifest_sha,
        "classification_val_sha256": val_sha,
        "image_size": size,
        "num_images": len(cases),
        "methods": METHODS,
    }

    if not smoke and completed_path.exists():

        saved = json.loads(
            completed_path.read_text(encoding="utf-8")
        )

        if not all(
            saved.get(k) == v
            for k, v in signature.items()
        ):
            raise RuntimeError(
                f"Pasikeite eksperimentas: {version}/{name}"
            )

        if not csv_path.is_file():
            raise RuntimeError(
                "Yra completion marker, bet nera CSV"
            )

        df = pd.read_csv(csv_path)

        if (
            len(df) != len(cases) * len(METHODS)
            or df.groupby(["sha256", "method"]).size().ne(1).any()
            or set(df["method"]) != set(METHODS)
        ):
            raise RuntimeError(
                "Issaugoti rezultatai nepilni"
            )

        print(f"SKIP {version}/{name}: jau baigtas")
        return df

    if not smoke and folder.exists():
        raise RuntimeError(
            f"Rastas neuzbaigtas katalogas: {folder}. "
            "Automatiskai neperrasome."
        )

    print(
        f"\nSTART {version.upper()} {name} "
        f"| images={len(cases)} | size={size}",
        flush=True,
    )

    model = old.load_network(model_path, device)
    analyzer = CAMMethods(model)

    preprocess = transforms.Compose([
        ResizeWithPadding(size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])

    rows = []

    subset = cases.head(2) if smoke else cases

    try:

        for i, row in enumerate(
            subset.itertuples(index=False), 1
        ):

            with Image.open(row.image_path) as source:
                image = source.convert("RGB")

            boxes = old.load_boxes(row.label_path)

            mask = old.bbox_mask(
                image,
                boxes,
                size,
            )

            tensor = preprocess(image).unsqueeze(0).to(
                device
            )

            maps, probability = analyzer.calculate(
                tensor,
                size,
            )

            for method in METHODS:

                cam = maps[method]

                result = old.metrics(
                    cam,
                    mask,
                )

                distance = distance_to_bbox(
                    cam,
                    mask,
                )

                rows.append({
                    "version": version,
                    "model": name,
                    "sha256": row.sha256,
                    "method": method,
                    "fracture_probability": probability,
                    "pointing": result["pointing"],
                    "energy_inside": result["energy_inside"],
                    "enrichment": result["enrichment"],
                    "distance_to_bbox_px": distance,
                    "empty_cam": result["empty_cam"],
                    "bbox_area_fraction": float(mask.mean()),
                    "image_size": size,
                })

            if i % 25 == 0 or i == len(subset):
                print(
                    f"{version}/{name}: {i}/{len(subset)}",
                    flush=True,
                )

            del tensor, maps

    finally:
        analyzer.close()
        del model

        if device.type == "cuda":
            torch.cuda.empty_cache()

    result = pd.DataFrame(rows)

    if not smoke:

        folder.mkdir(parents=True, exist_ok=False)

        # Pirmiausia issaugomi rezultatai,
        # tik tada uzbaigimo zymeklis.
        result.to_csv(
            csv_path,
            index=False,
            encoding="utf-8-sig",
        )

        completed_path.write_text(
            json.dumps(
                {
                    **signature,
                    "test_used": False,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return result


def summarize(frames):

    df = pd.concat(frames, ignore_index=True)

    summary = (
        df.groupby(
            ["version", "model", "method"]
        )
        .agg(
            images=("sha256", "nunique"),
            pointing_accuracy=("pointing", "mean"),
            energy_inside=("energy_inside", "mean"),
            energy_enrichment=("enrichment", "mean"),
            mean_distance_px=("distance_to_bbox_px", "mean"),
        )
        .reset_index()
    )

    summary["pointing_accuracy_pct"] = (
        summary["pointing_accuracy"] * 100
    )

    OUT.mkdir(parents=True, exist_ok=True)

    output = OUT / "V4_V5_improved_method_comparison.csv"

    if output.exists():
        raise RuntimeError(
            f"Rezultatu failas jau egzistuoja: {output}"
        )

    summary.to_csv(
        output,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 95)
    print("PATOBULINTU GRAD-CAM METODU REZULTATAI")
    print("=" * 95)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nIssaugota:", output)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
    )

    args = parser.parse_args()

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    if device.type != "cuda":
        raise RuntimeError("CUDA GPU nerastas")

    print("=" * 95)
    print("V4 / V5 IMPROVED GRAD-CAM EXPERIMENT")
    print("=" * 95)

    print("GPU:", torch.cuda.get_device_name(0))

    frames = []

    for version, name in EXPERIMENTS:

        result = run_experiment(
            version,
            name,
            device,
            args.smoke,
        )

        frames.append(result)

        if args.smoke:
            print("\nSMOKE TEST SUCCESS")
            print(
                result[
                    [
                        "version",
                        "model",
                        "method",
                        "pointing",
                        "distance_to_bbox_px",
                    ]
                ].to_string(index=False)
            )
            print("Rezultatu failai nesukurti.")
            return

    summarize(frames)

    print("\n" + "=" * 95)
    print("IMPROVED GRAD-CAM EXPERIMENT COMPLETED")
    print("=" * 95)
    print("TEST515 NENAUDOTAS.")


if __name__ == "__main__":
    main()
