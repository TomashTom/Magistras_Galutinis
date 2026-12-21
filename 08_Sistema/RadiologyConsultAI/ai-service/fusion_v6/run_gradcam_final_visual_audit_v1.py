from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from ultralytics import YOLO

import run_gradcam_distance_mix_v1 as dm
import run_v4_v5_gradcam_anatomy_fusion as af
import run_v4_v5_gradcam_improved as improved
import run_v4_v5_gradcam_layer_selection as old

from src.data.densenet_dataset import (
    ResizeWithPadding,
    IMAGENET_MEAN,
    IMAGENET_STD,
)

EXP = Path(__file__).resolve().parent

OUT = EXP / "results/gradcam_final_visual_audit_v1"

RESULTS = (
    EXP / "results/gradcam_distance_mix_v1"
)

PREVIOUS = (
    EXP / "results/gradcam_v4_v5_anatomy_fusion_v1"
)

BEST = {
    "v4": "Add_DB3_0.00_Distance_0.50",
    "v5": "Multiply_DB3_0.25_Distance_0.50",
}

SEED = 42


def select_cases(df, best):

    pivot = df.pivot(
        index="sha256",
        columns="method",
        values="top1",
    )

    empty = (
        df.groupby("sha256")["anatomy_empty"]
        .first()
        .astype(bool)
    )

    standard = pivot["Baseline_Standard"]
    distance = pivot["Baseline_Distance_Only"]
    mix = pivot[best]

    groups = [
        (
            "Standard_wrong_MIX_correct",
            (standard == 0) & (mix == 1) & ~empty,
            3,
        ),
        (
            "Distance_wrong_MIX_correct",
            (distance == 0) & (mix == 1) & ~empty,
            3,
        ),
        (
            "Distance_correct_MIX_wrong",
            (distance == 1) & (mix == 0) & ~empty,
            2,
        ),
        (
            "Both_wrong",
            (distance == 0) & (mix == 0) & ~empty,
            2,
        ),
        (
            "Missing_anatomy",
            empty,
            2,
        ),
    ]

    used = set()
    rows = []

    for group, condition, count in groups:

        candidates = sorted(
            set(pivot.index[condition]) - used
        )

        sample = pd.Series(
            candidates,
            dtype=str
        ).sample(
            n=min(count, len(candidates)),
            random_state=SEED,
        )

        for sha in sample:

            used.add(sha)

            rows.append({
                "sha256": sha,
                "group": group,
                "standard_hit": int(standard.loc[sha]),
                "distance_hit": int(distance.loc[sha]),
                "mix_hit": int(mix.loc[sha]),
                "anatomy_empty": int(empty.loc[sha]),
            })

    return pd.DataFrame(rows)


def draw_bbox(ax, bbox):

    ax.contour(
        bbox.astype(float),
        levels=[0.5],
        colors=["lime"],
        linewidths=1.3,
    )


def draw_heatmap(ax, image, heatmap, bbox, title):

    ax.imshow(image, cmap="gray")

    if heatmap.max() > 1e-12:

        ax.imshow(
            heatmap,
            cmap="jet",
            alpha=0.50 * heatmap,
            vmin=0,
            vmax=1,
        )

        y, x = np.unravel_index(
            np.argmax(heatmap),
            heatmap.shape,
        )

        hit = bool(bbox[y, x])

        ax.scatter(
            x, y,
            marker="+",
            s=80,
            linewidths=1.8,
            color="white",
        )

        title += "\nHIT" if hit else "\nMISS"

    else:
        title += "\nEMPTY"

    draw_bbox(ax, bbox)

    ax.set_title(title, fontsize=11)
    ax.axis("off")


def main():

    if OUT.exists():
        raise RuntimeError(
            f"Output exists: {OUT}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not found")

    df = pd.read_csv(
        RESULTS / "distance_mix_per_image.csv"
    )

    anatomy_model = YOLO(
        str(af.ANATOMY_WEIGHTS)
    )

    OUT.mkdir(parents=True, exist_ok=False)

    all_selected = []

    for version, name in af.EXPERIMENTS:

        best = BEST[version]

        folder = PREVIOUS / version / name

        manifest = pd.read_csv(
            folder / "evaluation_manifest.csv"
        )

        config = json.loads(
            (folder / "_COMPLETED.json")
            .read_text(encoding="utf-8")
        )

        size = int(config["image_size"])

        checkpoint = old.checkpoint_path(
            version, name
        )

        if af.sha256_file(checkpoint) != config["model_sha256"]:
            raise RuntimeError(
                "Classification checkpoint changed"
            )

        if af.sha256_file(af.ANATOMY_WEIGHTS) != config["anatomy_sha256"]:
            raise RuntimeError(
                "Anatomy checkpoint changed"
            )

        current = df[df["version"] == version]

        selected = select_cases(current, best)

        selected["version"] = version
        selected["model"] = name
        selected["mix_method"] = best

        selected = selected.merge(
            manifest[
                ["sha256", "image_path", "label_path"]
            ],
            on="sha256",
            validate="one_to_one",
        )

        all_selected.append(selected)

        device = torch.device("cuda")

        model = old.load_network(
            checkpoint, device
        )

        analyzer = improved.CAMMethods(model)

        preprocess = transforms.Compose([
            ResizeWithPadding(size),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=IMAGENET_MEAN,
                std=IMAGENET_STD,
            ),
        ])

        save_dir = OUT / version
        save_dir.mkdir()

        print("\n" + "=" * 90)
        print(version.upper(), name)
        print("=" * 90)
        print(selected["group"].value_counts())
        print("Selected:", len(selected))

        try:

            for i, row in enumerate(
                selected.itertuples(index=False), 1
            ):

                with Image.open(row.image_path) as source:
                    image = source.convert("RGB")

                boxes = old.load_boxes(
                    row.label_path
                )

                bbox = old.bbox_mask(
                    image, boxes, size
                )

                anatomy = af.predict_anatomy(
                    anatomy_model,
                    image,
                    size,
                )

                tensor = preprocess(image).unsqueeze(0).to(
                    device
                )

                maps, probability = analyzer.calculate(
                    tensor, size
                )

                variants = dm.make_variants(
                    maps, anatomy
                )

                for method, expected in [
                    ("Baseline_Standard", row.standard_hit),
                    ("Baseline_Distance_Only", row.distance_hit),
                    (best, row.mix_hit),
                ]:

                    actual = old.metrics(
                        variants[method],
                        bbox,
                    )["pointing"]

                    if int(actual) != int(expected):
                        raise RuntimeError(
                            f"Visual audit mismatch: "
                            f"{row.sha256} {method}"
                        )

                padded = ResizeWithPadding(size)(image)

                display = np.asarray(
                    padded.convert("L")
                )

                fig, axes = plt.subplots(
                    2, 3,
                    figsize=(12, 8),
                )

                ax = axes.ravel()

                ax[0].imshow(
                    display, cmap="gray"
                )
                ax[0].set_title("Original radiograph")
                ax[0].axis("off")

                ax[1].imshow(
                    display, cmap="gray"
                )
                draw_bbox(ax[1], bbox)
                ax[1].set_title("Ground truth BBox")
                ax[1].axis("off")

                ax[2].imshow(
                    display, cmap="gray"
                )

                overlay = np.zeros(
                    (size, size, 4)
                )

                overlay[anatomy] = [
                    0.0, 0.8, 1.0, 0.45
                ]

                ax[2].imshow(overlay)
                draw_bbox(ax[2], bbox)
                ax[2].set_title("Predicted anatomy mask")
                ax[2].axis("off")

                draw_heatmap(
                    ax[3],
                    display,
                    variants["Baseline_Standard"],
                    bbox,
                    "Standard Grad-CAM",
                )

                draw_heatmap(
                    ax[4],
                    display,
                    variants["Baseline_Distance_Only"],
                    bbox,
                    "Anatomy Distance",
                )

                draw_heatmap(
                    ax[5],
                    display,
                    variants[best],
                    bbox,
                    "Grad-CAM Distance MIX",
                )

                fig.suptitle(
                    f"{version.upper()} | "
                    f"{row.group.replace('_', ' ')} | "
                    f"P(fracture)={probability:.3f}",
                    fontsize=12,
                )

                fig.tight_layout(
                    rect=[0, 0, 1, 0.95]
                )

                filename = (
                    f"{i:02d}_{row.group}_"
                    f"{row.sha256[:12]}.png"
                )

                fig.savefig(
                    save_dir / filename,
                    dpi=200,
                    bbox_inches="tight",
                )

                plt.close(fig)

                del tensor, maps, variants

                print(
                    f"{i}/{len(selected)} | {filename}",
                    flush=True,
                )

        finally:

            analyzer.close()
            del analyzer, model
            torch.cuda.empty_cache()

    selection = pd.concat(
        all_selected,
        ignore_index=True,
    )

    selection.to_csv(
        OUT / "visual_audit_manifest.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 90)
    print("VISUAL AUDIT COMPLETED")
    print("Generated images:", len(selection))
    print("RESULTS:", OUT)
    print("TEST515 NOT USED")
    print("=" * 90)


if __name__ == "__main__":
    main()
