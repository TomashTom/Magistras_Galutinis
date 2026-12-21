from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "results" / "article_figures"
OUTPUT.mkdir(parents=True, exist_ok=True)


MODELS = [
    {
        "name": "YOLOv8s",
        "path": ROOT / "models/fracture_yolo/fracture_yolov8s_v3/results.csv",
        "metric": "metrics/mAP50-95(B)",
    },
    {
        "name": "YOLO11s",
        "path": ROOT / "models/fracture_yolo11/fracture_yolo11s_v2/results.csv",
        "metric": "metrics/mAP50-95(B)",
    },
    {
        "name": "YOLO26s",
        "path": ROOT / "models/fracture_yolo26/fracture_yolo26s_v1/results.csv",
        "metric": "metrics/mAP50-95(B)",
    },
    {
        "name": "Faster R-CNN",
        "path": ROOT / "results/fracture_detection/fracture_faster_rcnn_resnet50_fpn_v1/training_history.csv",
        "metric": "valid_map50_95",
    },
]


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 300,
})


fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))

axes = axes.flatten()

for ax, config in zip(axes, MODELS):

    name = config["name"]
    path = config["path"]

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    metric = config["metric"]

    if metric not in df.columns:
        raise ValueError(f"{name}: missing column {metric}")

    values = pd.to_numeric(df[metric], errors="coerce")

    if values.isna().any():
        raise ValueError(f"{name}: invalid validation metric values")

    # Sequential CSV record numbers preserve resumed training records.
    x = list(range(1, len(df) + 1))

    ax.plot(
        x,
        values,
        linewidth=1.7,
        label="Validation mAP50-95",
    )

    best_index = values.idxmax()
    best_x = best_index + 1
    best_value = values.iloc[best_index]

    ax.scatter(
        [best_x],
        [best_value],
        s=45,
        zorder=5,
        label="Highest recorded value",
    )

    # Mark repeated epoch numbers caused by checkpoint resumption.
    epochs = pd.to_numeric(df["epoch"], errors="raise")
    resumed = df.index[epochs.duplicated(keep="first")].tolist()

    for i, idx in enumerate(resumed):
        ax.axvline(
            idx + 1,
            linestyle="--",
            linewidth=1,
            alpha=0.65,
            label="Repeated epoch after resume" if i == 0 else None,
        )

    ax.set_title(name)
    ax.set_xlabel("Training history record")
    ax.set_ylabel("Validation mAP50-95")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5, loc="best")

    print(f"\n{name}")
    print(f"  Records: {len(df)}")
    print(f"  Best validation mAP50-95: {best_value:.5f}")
    print(f"  Best epoch: {int(epochs.iloc[best_index])}")
    print(f"  Repeated epoch records: {len(resumed)}")


fig.suptitle(
    "Validation performance during model training",
    fontsize=14,
    fontweight="bold",
)

fig.tight_layout(rect=(0, 0.02, 1, 0.96))

png_path = OUTPUT / "training_validation_map5095.png"
pdf_path = OUTPUT / "training_validation_map5095.pdf"

fig.savefig(png_path, bbox_inches="tight")
fig.savefig(pdf_path, bbox_inches="tight")

plt.close(fig)

print("\n" + "=" * 60)
print("FIGURES GENERATED")
print("=" * 60)
print(png_path)
print(pdf_path)
