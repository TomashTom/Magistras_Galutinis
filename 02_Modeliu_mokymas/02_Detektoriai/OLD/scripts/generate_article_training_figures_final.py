from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "article_figures"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    {
        "name": "YOLOv8s",
        "path": ROOT / "models/fracture_yolo/fracture_yolov8s_v3/results.csv",
        "map": "metrics/mAP50-95(B)",
        "train": "train/box_loss",
        "valid": "val/box_loss",
    },
    {
        "name": "YOLO11s",
        "path": ROOT / "models/fracture_yolo11/fracture_yolo11s_v2/results.csv",
        "map": "metrics/mAP50-95(B)",
        "train": "train/box_loss",
        "valid": "val/box_loss",
    },
    {
        "name": "YOLO26s",
        "path": ROOT / "models/fracture_yolo26/fracture_yolo26s_v1/results.csv",
        "map": "metrics/mAP50-95(B)",
        "train": "train/box_loss",
        "valid": "val/box_loss",
    },
    {
        "name": "Faster R-CNN",
        "path": ROOT / "results/fracture_detection/"
                "fracture_faster_rcnn_resnet50_fpn_v1/training_history.csv",
        "map": "valid_map50_95",
        "train": "train_loss",
        "valid": None,
    },
]

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
})

DATA = []

for config in MODELS:
    df = pd.read_csv(config["path"])
    df.columns = df.columns.str.strip()

    if "epoch" not in df.columns:
        raise ValueError(f"{config['name']}: missing epoch column")

    epochs = pd.to_numeric(df["epoch"], errors="raise")

    # Chronological record index, preserving repeated epochs
    # after checkpoint resumption.
    x = epochs.reset_index(drop=True)

    resume_positions = [
        int(epochs.iloc[i])
        for i in df.index[epochs.duplicated(keep="first")]
    ]

    DATA.append({
        **config,
        "df": df,
        "epochs": epochs,
        "x": x,
        "resume_positions": resume_positions,
    })


def format_axis(ax, name, ylabel):
    ax.set_title(name, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.grid(True, linewidth=0.5, alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def add_resume_lines(ax, positions):
    for position in positions:
        ax.axvline(
            position,
            color="gray",
            linestyle="--",
            linewidth=1.0,
            alpha=0.8,
            zorder=1,
        )


# ======================================================
# FIGURE A: VALIDATION mAP50-95
# ======================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 7.3),
    constrained_layout=True
)

for ax, item in zip(axes.flat, DATA):
    df = item["df"]

    values = pd.to_numeric(
        df[item["map"]],
        errors="raise"
    )

    ax.plot(
        item["x"],
        values,
        color="#2166AC",
        linewidth=1.6,
        zorder=2,
    )

    best_idx = int(values.idxmax())
    best_record = int(item["epochs"].iloc[best_idx])
    best_value = float(values.iloc[best_idx])
    best_epoch = int(item["epochs"].iloc[best_idx])

    ax.scatter(
        best_record,
        best_value,
        color="#B2182B",
        s=35,
        zorder=4,
    )

    add_resume_lines(
        ax,
        item["resume_positions"]
    )

    format_axis(
        ax,
        item["name"],
        "Validation mAP50–95"
    )

    ax.set_ylim(bottom=0)

    ax.annotate(
        f"Best: {best_value:.3f}\nEpoch {best_epoch}",
        xy=(best_record, best_value),
        xytext=(0, -31),
        textcoords="offset points",
        ha="center",
        fontsize=8,
        color="#B2182B",
    )

    print(
        f"{item['name']}: "
        f"best mAP50-95={best_value:.5f}, "
        f"epoch={best_epoch}, "
        f"record={best_record}"
    )

fig.legend(
    handles=[
        Line2D(
            [0], [0],
            color="#2166AC",
            linewidth=1.6,
            label="Validation mAP50–95"
        ),
        Line2D(
            [0], [0],
            marker="o",
            color="none",
            markerfacecolor="#B2182B",
            markeredgecolor="#B2182B",
            markersize=6,
            label="Highest recorded value"
        ),
        Line2D(
            [0], [0],
            color="gray",
            linestyle="--",
            linewidth=1,
            label="Training resumption"
        ),
    ],
    loc="outside lower center",
    ncol=3,
    frameon=False,
    fontsize=8,
)

fig.savefig(
    OUT / "article_validation_map5095_FINAL.png",
    bbox_inches="tight"
)

fig.savefig(
    OUT / "article_validation_map5095_FINAL.pdf",
    bbox_inches="tight"
)

plt.close(fig)


# ======================================================
# FIGURE B: TRAINING AND VALIDATION LOSSES
# ======================================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(11, 7.3),
    constrained_layout=True
)

for ax, item in zip(axes.flat, DATA):
    df = item["df"]

    train = pd.to_numeric(
        df[item["train"]],
        errors="raise"
    )

    ax.plot(
        item["x"],
        train,
        color="#2166AC",
        linewidth=1.6,
        label="Training loss"
    )

    if item["valid"] is not None:
        valid = pd.to_numeric(
            df[item["valid"]],
            errors="raise"
        )

        ax.plot(
            item["x"],
            valid,
            color="#B2182B",
            linewidth=1.6,
            label="Validation loss"
        )
    else:
        ax.text(
            0.5,
            0.92,
            "Validation loss not recorded",
            transform=ax.transAxes,
            ha="center",
            fontsize=8,
        )

    add_resume_lines(
        ax,
        item["resume_positions"]
    )

    ylabel = (
        "Total training loss"
        if item["name"] == "Faster R-CNN"
        else "Bounding-box loss"
    )

    format_axis(
        ax,
        item["name"],
        ylabel
    )

    ax.legend(
        loc="best",
        frameon=False,
        fontsize=8
    )

fig.savefig(
    OUT / "article_training_validation_loss_FINAL.png",
    bbox_inches="tight"
)

fig.savefig(
    OUT / "article_training_validation_loss_FINAL.pdf",
    bbox_inches="tight"
)

plt.close(fig)

print("\n" + "=" * 65)
print("FINAL ARTICLE FIGURES GENERATED")
print("=" * 65)

for filename in [
    "article_validation_map5095_FINAL.png",
    "article_validation_map5095_FINAL.pdf",
    "article_training_validation_loss_FINAL.png",
    "article_training_validation_loss_FINAL.pdf",
]:
    print(OUT / filename)
