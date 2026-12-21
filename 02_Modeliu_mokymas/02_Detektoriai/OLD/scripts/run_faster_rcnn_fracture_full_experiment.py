from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF


# ============================================================
# KELIAI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

MANIFEST = (
    ROOT
    / "data"
    / "splits"
    / "fracture_yolo_v3"
    / "all_samples.csv"
)

MODEL_DIR = (
    ROOT
    / "models"
    / "faster_rcnn"
    / "fracture_faster_rcnn_resnet50_fpn_v1"
)

RESULTS_DIR = (
    ROOT
    / "results"
    / "fracture_detection"
    / "fracture_faster_rcnn_resnet50_fpn_v1"
)

FIGURES_DIR = (
    ROOT
    / "reports"
    / "figures"
    / "fracture_faster_rcnn"
)

TABLES_DIR = (
    ROOT
    / "reports"
    / "tables"
    / "fracture_faster_rcnn"
)

for p in (MODEL_DIR, RESULTS_DIR, FIGURES_DIR, TABLES_DIR):
    p.mkdir(parents=True, exist_ok=True)

BEST_MODEL = MODEL_DIR / "best.pt"
LAST_MODEL = MODEL_DIR / "last.pt"


# ============================================================
# EKSPERIMENTO NUSTATYMAI
# ============================================================

SEED = 0
IMAGE_SIZE = 640

BATCH_SIZE = 2
NUM_WORKERS = 0

MAX_EPOCHS = 30
EARLY_STOP_PATIENCE = 8

LEARNING_RATE = 0.0025
MOMENTUM = 0.9
WEIGHT_DECAY = 0.0005

PREDICTION_SCORE_FLOOR = 0.001
MAX_DETECTIONS_PER_IMAGE = 100

IOU_THRESHOLDS_COCO = np.arange(0.50, 0.96, 0.05)
LOCALIZATION_IOU = 0.50

THRESHOLD_GRID = np.round(
    np.concatenate(
        [
            np.array([0.005]),
            np.arange(0.01, 1.00, 0.01),
        ]
    ),
    3,
)


# ============================================================
# REPRODUKUOJAMUMAS
# ============================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DUOMENŲ PARUOŠIMAS
# ============================================================

def resolve_path(value: str) -> Path:
    path = Path(str(value))

    if path.is_absolute():
        return path

    return ROOT / path


def read_yolo_boxes_absolute(
    label_path: Path,
    width: int,
    height: int,
) -> torch.Tensor:
    boxes = []

    if not label_path.exists():
        return torch.zeros((0, 4), dtype=torch.float32)

    for line in label_path.read_text(
        encoding="utf-8",
        errors="ignore",
    ).splitlines():
        parts = line.strip().split()

        if len(parts) != 5:
            continue

        _, xc, yc, w, h = map(float, parts)

        x1 = (xc - w / 2) * width
        y1 = (yc - h / 2) * height
        x2 = (xc + w / 2) * width
        y2 = (yc + h / 2) * height

        x1 = max(0.0, min(x1, width - 1.0))
        y1 = max(0.0, min(y1, height - 1.0))
        x2 = max(x1 + 1.0, min(x2, float(width)))
        y2 = max(y1 + 1.0, min(y2, float(height)))

        boxes.append([x1, y1, x2, y2])

    if not boxes:
        return torch.zeros((0, 4), dtype=torch.float32)

    return torch.tensor(boxes, dtype=torch.float32)


class FractureDetectionDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        training: bool,
    ):
        self.frame = frame.reset_index(drop=True).copy()
        self.training = training

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]

        image_path = resolve_path(row["image_path"])
        label_path = resolve_path(row["label_path"])

        with Image.open(image_path) as img:
            img = img.convert("RGB")
            width, height = img.size

            boxes = read_yolo_boxes_absolute(
                label_path,
                width,
                height,
            )

            # Saugus horizontalus apvertimas tik TRAIN rinkinyje.
            if self.training and random.random() < 0.5:
                img = TF.hflip(img)

                if len(boxes):
                    boxes = boxes.clone()
                    old_x1 = boxes[:, 0].clone()
                    old_x2 = boxes[:, 2].clone()
                    boxes[:, 0] = width - old_x2
                    boxes[:, 2] = width - old_x1

            image_tensor = TF.to_tensor(img)

        labels = torch.ones(
            (len(boxes),),
            dtype=torch.int64,
        )

        if len(boxes):
            area = (
                (boxes[:, 2] - boxes[:, 0])
                * (boxes[:, 3] - boxes[:, 1])
            )
        else:
            area = torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index], dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros(
                (len(boxes),),
                dtype=torch.int64,
            ),
        }

        meta = {
            "sha256": str(row.get("sha256", "")),
            "image_path": str(image_path),
            "target_name": str(row["target"]),
        }

        return image_tensor, target, meta


def collate_fn(batch):
    images, targets, metas = zip(*batch)
    return list(images), list(targets), list(metas)


def load_split_manifest():
    if not MANIFEST.exists():
        raise FileNotFoundError(MANIFEST)

    frame = pd.read_csv(
        MANIFEST,
        keep_default_na=False,
    )

    required = {
        "split",
        "image_path",
        "label_path",
        "target",
    }

    missing = required - set(frame.columns)

    if missing:
        raise RuntimeError(
            f"Manifestui trūksta stulpelių: {sorted(missing)}"
        )

    split_col = (
        frame["split"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    train = frame[split_col.eq("train")].copy()
    valid = frame[split_col.eq("valid")].copy()
    test = frame[split_col.eq("test")].copy()

    expected = {
        "TRAIN": (train, 644),
        "VALID": (valid, 66),
        "TEST": (test, 66),
    }

    for name, (df, expected_n) in expected.items():
        if len(df) != expected_n:
            raise RuntimeError(
                f"{name}: tikėtasi {expected_n}, rasta {len(df)}."
            )

    return train, valid, test


# ============================================================
# MODELIS
# ============================================================

def build_model():
    weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT

    model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
        weights=weights,
        min_size=IMAGE_SIZE,
        max_size=IMAGE_SIZE,
        box_detections_per_img=MAX_DETECTIONS_PER_IMAGE,
    )

    in_features = model.roi_heads.box_predictor.cls_score.in_features

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        2,  # background + fracture
    )

    return model


# ============================================================
# IoU IR AP
# ============================================================

def box_iou_numpy(
    boxes_a: np.ndarray,
    boxes_b: np.ndarray,
) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros(
            (len(boxes_a), len(boxes_b)),
            dtype=float,
        )

    a = boxes_a[:, None, :]
    b = boxes_b[None, :, :]

    x1 = np.maximum(a[..., 0], b[..., 0])
    y1 = np.maximum(a[..., 1], b[..., 1])
    x2 = np.minimum(a[..., 2], b[..., 2])
    y2 = np.minimum(a[..., 3], b[..., 3])

    inter = (
        np.maximum(0.0, x2 - x1)
        * np.maximum(0.0, y2 - y1)
    )

    area_a = (
        np.maximum(0.0, a[..., 2] - a[..., 0])
        * np.maximum(0.0, a[..., 3] - a[..., 1])
    )

    area_b = (
        np.maximum(0.0, b[..., 2] - b[..., 0])
        * np.maximum(0.0, b[..., 3] - b[..., 1])
    )

    union = area_a + area_b - inter

    return np.divide(
        inter,
        union,
        out=np.zeros_like(inter),
        where=union > 0,
    )


def coco_style_ap(
    gt_by_image: list[np.ndarray],
    pred_by_image: list[dict],
    iou_threshold: float,
) -> float:
    total_gt = sum(len(x) for x in gt_by_image)

    if total_gt == 0:
        return 0.0

    detections = []

    for image_idx, pred in enumerate(pred_by_image):
        boxes = pred["boxes"]
        scores = pred["scores"]

        for box, score in zip(boxes, scores):
            if score < PREDICTION_SCORE_FLOOR:
                continue

            detections.append(
                (
                    float(score),
                    image_idx,
                    box,
                )
            )

    detections.sort(
        key=lambda x: x[0],
        reverse=True,
    )

    matched = [
        np.zeros(
            len(gt),
            dtype=bool,
        )
        for gt in gt_by_image
    ]

    tp = []
    fp = []

    for _, image_idx, pred_box in detections:
        gt_boxes = gt_by_image[image_idx]

        if len(gt_boxes) == 0:
            tp.append(0.0)
            fp.append(1.0)
            continue

        ious = box_iou_numpy(
            np.asarray(pred_box, dtype=float).reshape(1, 4),
            gt_boxes,
        )[0]

        order = np.argsort(ious)[::-1]

        found_match = False

        for gt_idx in order:
            if (
                ious[gt_idx] >= iou_threshold
                and not matched[image_idx][gt_idx]
            ):
                matched[image_idx][gt_idx] = True
                found_match = True
                break

        tp.append(1.0 if found_match else 0.0)
        fp.append(0.0 if found_match else 1.0)

    if not tp:
        return 0.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recall = tp_cum / total_gt
    precision = tp_cum / np.maximum(
        tp_cum + fp_cum,
        1e-12,
    )

    recall_points = np.linspace(0, 1, 101)

    interpolated_precision = []

    for r in recall_points:
        mask = recall >= r

        if np.any(mask):
            interpolated_precision.append(
                float(np.max(precision[mask]))
            )
        else:
            interpolated_precision.append(0.0)

    return float(np.mean(interpolated_precision))


def detection_map_metrics(
    gt_by_image: list[np.ndarray],
    pred_by_image: list[dict],
):
    ap_by_iou = {}

    for thr in IOU_THRESHOLDS_COCO:
        ap = coco_style_ap(
            gt_by_image,
            pred_by_image,
            float(thr),
        )

        ap_by_iou[
            f"AP@{thr:.2f}"
        ] = ap

    map50 = ap_by_iou["AP@0.50"]

    map50_95 = float(
        np.mean(
            list(ap_by_iou.values())
        )
    )

    return {
        "mAP50": map50,
        "mAP50_95": map50_95,
        **ap_by_iou,
    }


# ============================================================
# INFERENCIJA
# ============================================================

@torch.inference_mode()
def collect_predictions(
    model,
    loader,
    device,
):
    model.eval()

    gt_by_image = []
    pred_by_image = []
    per_image = []

    for images, targets, metas in loader:
        images_device = [
            img.to(
                device,
                non_blocking=True,
            )
            for img in images
        ]

        outputs = model(images_device)

        for target, output, meta in zip(
            targets,
            outputs,
            metas,
        ):
            gt_boxes = (
                target["boxes"]
                .cpu()
                .numpy()
                .astype(float)
            )

            pred_boxes = (
                output["boxes"]
                .detach()
                .cpu()
                .numpy()
                .astype(float)
            )

            scores = (
                output["scores"]
                .detach()
                .cpu()
                .numpy()
                .astype(float)
            )

            labels = (
                output["labels"]
                .detach()
                .cpu()
                .numpy()
                .astype(int)
            )

            keep = labels == 1

            pred_boxes = pred_boxes[keep]
            scores = scores[keep]

            if len(scores):
                order = np.argsort(scores)[::-1]

                pred_boxes = pred_boxes[order]
                scores = scores[order]

            gt_by_image.append(gt_boxes)

            pred_by_image.append(
                {
                    "boxes": pred_boxes,
                    "scores": scores,
                }
            )

            ious = box_iou_numpy(
                pred_boxes,
                gt_boxes,
            )

            if ious.size:
                best_iou_per_prediction = ious.max(axis=1)
            else:
                best_iou_per_prediction = np.zeros(
                    len(pred_boxes),
                    dtype=float,
                )

            per_image.append(
                {
                    "sha256": meta["sha256"],
                    "image_path": meta["image_path"],
                    "gt_positive": bool(
                        len(gt_boxes) > 0
                    ),
                    "gt_box_count": int(
                        len(gt_boxes)
                    ),
                    "max_confidence": float(
                        scores.max()
                    )
                    if len(scores)
                    else 0.0,
                    "scores": scores.tolist(),
                    "best_ious": best_iou_per_prediction.tolist(),
                }
            )

    return gt_by_image, pred_by_image, per_image


# ============================================================
# VAIZDO LYGMENS THRESHOLD METRIKOS
# ============================================================

def safe_div(a, b):
    return float(a / b) if b else 0.0


def threshold_metrics(
    per_image: list[dict],
    threshold: float,
):
    gt = np.asarray(
        [
            x["gt_positive"]
            for x in per_image
        ],
        dtype=bool,
    )

    pred = np.asarray(
        [
            x["max_confidence"] >= threshold
            for x in per_image
        ],
        dtype=bool,
    )

    tp = int(np.sum(gt & pred))
    tn = int(np.sum((~gt) & (~pred)))
    fp = int(np.sum((~gt) & pred))
    fn = int(np.sum(gt & (~pred)))

    precision = safe_div(
        tp,
        tp + fp,
    )
    recall = safe_div(
        tp,
        tp + fn,
    )
    specificity = safe_div(
        tn,
        tn + fp,
    )
    f1 = safe_div(
        2 * precision * recall,
        precision + recall,
    )
    balanced_accuracy = (
        recall + specificity
    ) / 2

    positives = [
        x
        for x in per_image
        if x["gt_positive"]
    ]

    localized = 0

    for item in positives:
        ok = any(
            score >= threshold
            and iou >= LOCALIZATION_IOU
            for score, iou in zip(
                item["scores"],
                item["best_ious"],
            )
        )

        localized += int(ok)

    return {
        "threshold": float(threshold),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "localized_iou_ge_050": localized,
        "positive_images": len(positives),
        "localization_success_iou_ge_050": safe_div(
            localized,
            len(positives),
        ),
    }


def calibrate_threshold(
    per_image: list[dict],
):
    table = pd.DataFrame(
        [
            threshold_metrics(
                per_image,
                threshold,
            )
            for threshold in THRESHOLD_GRID
        ]
    )

    selected = (
        table.sort_values(
            by=[
                "f1",
                "balanced_accuracy",
                "localization_success_iou_ge_050",
                "threshold",
            ],
            ascending=[
                False,
                False,
                False,
                True,
            ],
        )
        .iloc[0]
        .to_dict()
    )

    return table, selected


# ============================================================
# MOKYMAS
# ============================================================

def train_one_epoch(
    model,
    loader,
    optimizer,
    scaler,
    device,
):
    model.train()

    running_loss = 0.0
    n_batches = 0

    for images, targets, _ in loader:
        images = [
            img.to(
                device,
                non_blocking=True,
            )
            for img in images
        ]

        targets = [
            {
                k: (
                    v.to(
                        device,
                        non_blocking=True,
                    )
                    if torch.is_tensor(v)
                    else v
                )
                for k, v in target.items()
            }
            for target in targets
        ]

        optimizer.zero_grad(
            set_to_none=True
        )

        with torch.amp.autocast(
            device_type="cuda",
            enabled=device.type == "cuda",
        ):
            losses = model(
                images,
                targets,
            )

            loss = sum(
                value
                for value in losses.values()
            )

        scaler.scale(
            loss
        ).backward()

        scaler.unscale_(
            optimizer
        )

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=10.0,
        )

        scaler.step(
            optimizer
        )
        scaler.update()

        running_loss += float(
            loss.detach().cpu()
        )
        n_batches += 1

    return safe_div(
        running_loss,
        n_batches,
    )


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    epoch: int,
    best_map50_95: float,
):
    torch.save(
        {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_map50_95": best_map50_95,
        },
        path,
    )


# ============================================================
# PAVEIKSLAI
# ============================================================

def plot_training_history(history: pd.DataFrame):
    fig, ax = plt.subplots(
        figsize=(9.5, 6.2)
    )

    ax.plot(
        history["epoch"],
        history["train_loss"],
        marker="o",
        linewidth=1.8,
    )

    ax.set_title(
        "Faster R-CNN mokymo nuostolio kitimas"
    )
    ax.set_xlabel("Epocha")
    ax.set_ylabel("Mokymo nuostolis")
    ax.grid(
        axis="y",
        alpha=0.25,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / "faster_rcnn_mokymo_nuostolis.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)

    fig, ax = plt.subplots(
        figsize=(9.5, 6.2)
    )

    ax.plot(
        history["epoch"],
        history["valid_map50"] * 100,
        marker="o",
        linewidth=1.8,
        label="mAP50",
    )

    ax.plot(
        history["epoch"],
        history["valid_map50_95"] * 100,
        marker="o",
        linewidth=1.8,
        label="mAP50–95",
    )

    ax.set_title(
        "Faster R-CNN VALID lokalizacijos rodikliai"
    )
    ax.set_xlabel("Epocha")
    ax.set_ylabel("Rodiklis, %")
    ax.grid(
        axis="y",
        alpha=0.25,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / "faster_rcnn_valid_map_kreives.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_confusion_matrix(
    metrics: dict,
):
    matrix = np.array(
        [
            [
                metrics["tn"],
                metrics["fp"],
            ],
            [
                metrics["fn"],
                metrics["tp"],
            ],
        ]
    )

    fig, ax = plt.subplots(
        figsize=(6.5, 5.7)
    )

    im = ax.imshow(matrix)

    ax.set_title(
        "Faster R-CNN klaidų matrica – galutinis TEST"
    )
    ax.set_xlabel("Prognozuota klasė")
    ax.set_ylabel("Tikroji klasė")
    ax.set_xticks(
        [0, 1],
        ["Be lūžio", "Lūžis"],
    )
    ax.set_yticks(
        [0, 1],
        ["Be lūžio", "Lūžis"],
    )

    for i in range(2):
        for j in range(2):
            ax.text(
                j,
                i,
                str(
                    matrix[i, j]
                ),
                ha="center",
                va="center",
                fontsize=18,
            )

    fig.colorbar(
        im,
        ax=ax,
        fraction=0.046,
        pad=0.04,
    )

    fig.tight_layout()

    fig.savefig(
        FIGURES_DIR
        / "faster_rcnn_klaidu_matrica_test.png",
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    set_seed(SEED)

    print("=" * 110)
    print("FASTER R-CNN RESNET-50 FPN – PILNAS LŪŽIO LOKALIZACIJOS EKSPERIMENTAS")
    print("=" * 110)
    print("Naudojamas TAS PATS V3 bbox TRAIN / VALID / TEST skaidymas kaip YOLO.")
    print(f"Įvesties mastelis: {IMAGE_SIZE}px")
    print("Modelio pasirinkimas ir confidence threshold kalibravimas atliekami TIK VALID rinkinyje.")
    print("TEST naudojamas tik vieną kartą galutiniam įvertinimui po visų sprendimų užfiksavimo.")
    print("=" * 110)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA nepasiekiama. Faster R-CNN mokymą vykdome su GPU."
        )

    device = torch.device("cuda")

    print(f"PyTorch: {torch.__version__}")
    print(f"Torchvision: {torchvision.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_df, valid_df, test_df = load_split_manifest()

    def split_counts(df):
        positive = int(
            df["target"]
            .astype(str)
            .eq("fracture")
            .sum()
        )

        return positive, len(df) - positive

    for name, df in (
        ("TRAIN", train_df),
        ("VALID", valid_df),
        ("TEST", test_df),
    ):
        p, n = split_counts(df)

        print(
            f"{name}: {len(df)} vaizdų | "
            f"lūžis={p} | be lūžio={n}"
        )

    train_dataset = FractureDetectionDataset(
        train_df,
        training=True,
    )

    valid_dataset = FractureDetectionDataset(
        valid_df,
        training=False,
    )

    test_dataset = FractureDetectionDataset(
        test_df,
        training=False,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    model = build_model().to(device)

    optimizer = torch.optim.SGD(
        [
            p
            for p in model.parameters()
            if p.requires_grad
        ],
        lr=LEARNING_RATE,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=10,
        gamma=0.1,
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=True,
    )

    history_rows = []

    best_map50_95 = -math.inf
    epochs_without_improvement = 0

    print()
    print("=" * 110)
    print("MOKYMAS")
    print("=" * 110)

    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.time()

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scaler,
            device,
        )

        gt_valid, pred_valid, _ = collect_predictions(
            model,
            valid_loader,
            device,
        )

        valid_map = detection_map_metrics(
            gt_valid,
            pred_valid,
        )

        lr = float(
            optimizer.param_groups[0]["lr"]
        )

        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_map50": valid_map["mAP50"],
                "valid_map50_95": valid_map["mAP50_95"],
                "learning_rate": lr,
                "seconds": time.time() - start,
            }
        )

        print(
            f"Epocha {epoch:02d}/{MAX_EPOCHS} | "
            f"loss={train_loss:.4f} | "
            f"VALID mAP50={valid_map['mAP50'] * 100:.2f}% | "
            f"mAP50-95={valid_map['mAP50_95'] * 100:.2f}% | "
            f"lr={lr:.6f}"
        )

        improved = (
            valid_map["mAP50_95"]
            > best_map50_95 + 1e-9
        )

        if improved:
            best_map50_95 = valid_map[
                "mAP50_95"
            ]
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "best_map50_95": best_map50_95,
                },
                BEST_MODEL,
            )

            print(
                f"  -> naujas BEST: mAP50-95="
                f"{best_map50_95 * 100:.2f}%"
            )

        else:
            epochs_without_improvement += 1

        save_checkpoint(
            LAST_MODEL,
            model,
            optimizer,
            scheduler,
            epoch,
            best_map50_95,
        )

        scheduler.step()

        if (
            epochs_without_improvement
            >= EARLY_STOP_PATIENCE
        ):
            print(
                f"Early stopping: {EARLY_STOP_PATIENCE} epochų "
                "be VALID mAP50-95 pagerėjimo."
            )
            break

    history = pd.DataFrame(
        history_rows
    )

    history.to_csv(
        RESULTS_DIR
        / "training_history.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_training_history(
        history
    )

    if not BEST_MODEL.exists():
        raise RuntimeError(
            "best.pt nesukurtas."
        )

    best_checkpoint = torch.load(
        BEST_MODEL,
        map_location=device,
        weights_only=False,
    )

    model.load_state_dict(
        best_checkpoint[
            "model_state_dict"
        ]
    )

    best_epoch = int(
        best_checkpoint[
            "epoch"
        ]
    )

    print()
    print("=" * 110)
    print("VALID – GALUTINIS MODELIO IR THRESHOLD UŽFIKSAVIMAS")
    print("=" * 110)
    print(f"BEST epocha: {best_epoch}")

    gt_valid, pred_valid, valid_per_image = collect_predictions(
        model,
        valid_loader,
        device,
    )

    valid_map = detection_map_metrics(
        gt_valid,
        pred_valid,
    )

    threshold_table, selected_threshold = calibrate_threshold(
        valid_per_image
    )

    threshold_table.to_csv(
        RESULTS_DIR
        / "valid_threshold_curve.csv",
        index=False,
        encoding="utf-8-sig",
    )

    selected_threshold_value = float(
        selected_threshold["threshold"]
    )

    valid_threshold_metrics = threshold_metrics(
        valid_per_image,
        selected_threshold_value,
    )

    pd.DataFrame(
        valid_per_image
    ).to_csv(
        RESULTS_DIR
        / "valid_per_image_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print(
        f"Užfiksuotas VALID confidence threshold: "
        f"{selected_threshold_value:.3f}"
    )
    print(
        f"VALID F1: "
        f"{valid_threshold_metrics['f1'] * 100:.2f}%"
    )
    print(
        f"VALID Balanced accuracy: "
        f"{valid_threshold_metrics['balanced_accuracy'] * 100:.2f}%"
    )
    print(
        f"VALID lokalizacija IoU>=0.50: "
        f"{valid_threshold_metrics['localized_iou_ge_050']}/"
        f"{valid_threshold_metrics['positive_images']} "
        f"= "
        f"{valid_threshold_metrics['localization_success_iou_ge_050'] * 100:.2f}%"
    )
    print(
        f"VALID mAP50: "
        f"{valid_map['mAP50'] * 100:.2f}%"
    )
    print(
        f"VALID mAP50-95: "
        f"{valid_map['mAP50_95'] * 100:.2f}%"
    )

    frozen_config = {
        "best_epoch": best_epoch,
        "confidence_threshold": selected_threshold_value,
        "image_size": IMAGE_SIZE,
        "selection_metric": "VALID mAP50-95",
        "threshold_selection": (
            "VALID image-level F1, "
            "tie-break balanced accuracy, localization, threshold"
        ),
    }

    (
        RESULTS_DIR
        / "frozen_before_test.json"
    ).write_text(
        json.dumps(
            frozen_config,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print()
    print("=" * 110)
    print("TEST – VIENKARTINIS GALUTINIS ĮVERTINIMAS")
    print("=" * 110)
    print(
        "Nuo šio momento TEST rezultatai NENAUDOJAMI jokiam papildomam tuninimui."
    )

    gt_test, pred_test, test_per_image = collect_predictions(
        model,
        test_loader,
        device,
    )

    test_map = detection_map_metrics(
        gt_test,
        pred_test,
    )

    test_threshold_metrics = threshold_metrics(
        test_per_image,
        selected_threshold_value,
    )

    pd.DataFrame(
        test_per_image
    ).to_csv(
        RESULTS_DIR
        / "test_per_image_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    final_summary = {
        "model": "Faster R-CNN ResNet-50 FPN",
        "best_epoch": best_epoch,
        "image_size": IMAGE_SIZE,
        "frozen_threshold": selected_threshold_value,
        "valid": {
            **valid_threshold_metrics,
            "mAP50": valid_map["mAP50"],
            "mAP50_95": valid_map["mAP50_95"],
        },
        "test": {
            **test_threshold_metrics,
            "mAP50": test_map["mAP50"],
            "mAP50_95": test_map["mAP50_95"],
        },
    }

    (
        RESULTS_DIR
        / "final_summary.json"
    ).write_text(
        json.dumps(
            final_summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    final_table = pd.DataFrame(
        [
            {
                "Rinkinys": "VALID",
                "Confidence slenkstis": selected_threshold_value,
                "Tikslumas": valid_threshold_metrics["precision"],
                "Jautrumas": valid_threshold_metrics["recall"],
                "Specifiškumas": valid_threshold_metrics["specificity"],
                "F1": valid_threshold_metrics["f1"],
                "Subalansuotas tikslumas": valid_threshold_metrics["balanced_accuracy"],
                "Lokalizacija IoU >= 0,50": valid_threshold_metrics["localization_success_iou_ge_050"],
                "mAP50": valid_map["mAP50"],
                "mAP50-95": valid_map["mAP50_95"],
            },
            {
                "Rinkinys": "TEST",
                "Confidence slenkstis": selected_threshold_value,
                "Tikslumas": test_threshold_metrics["precision"],
                "Jautrumas": test_threshold_metrics["recall"],
                "Specifiškumas": test_threshold_metrics["specificity"],
                "F1": test_threshold_metrics["f1"],
                "Subalansuotas tikslumas": test_threshold_metrics["balanced_accuracy"],
                "Lokalizacija IoU >= 0,50": test_threshold_metrics["localization_success_iou_ge_050"],
                "mAP50": test_map["mAP50"],
                "mAP50-95": test_map["mAP50_95"],
            },
        ]
    )

    final_table.to_csv(
        TABLES_DIR
        / "faster_rcnn_galutiniai_rezultatai_lt.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_confusion_matrix(
        test_threshold_metrics
    )

    print()
    print("=" * 110)
    print("FASTER R-CNN GALUTINIAI TEST REZULTATAI")
    print("=" * 110)
    print(
        f"BEST epocha: {best_epoch}"
    )
    print(
        f"Fiksuotas VALID threshold: "
        f"{selected_threshold_value:.3f}"
    )
    print(
        f"Precision:          "
        f"{test_threshold_metrics['precision'] * 100:.2f}%"
    )
    print(
        f"Recall / jautrumas: "
        f"{test_threshold_metrics['recall'] * 100:.2f}%"
    )
    print(
        f"Specifiškumas:      "
        f"{test_threshold_metrics['specificity'] * 100:.2f}%"
    )
    print(
        f"F1:                 "
        f"{test_threshold_metrics['f1'] * 100:.2f}%"
    )
    print(
        f"Balanced accuracy:  "
        f"{test_threshold_metrics['balanced_accuracy'] * 100:.2f}%"
    )
    print(
        f"Lokalizacija:       "
        f"{test_threshold_metrics['localized_iou_ge_050']}/"
        f"{test_threshold_metrics['positive_images']} "
        f"= "
        f"{test_threshold_metrics['localization_success_iou_ge_050'] * 100:.2f}%"
    )
    print(
        f"mAP50:              "
        f"{test_map['mAP50'] * 100:.2f}%"
    )
    print(
        f"mAP50-95:           "
        f"{test_map['mAP50_95'] * 100:.2f}%"
    )

    print()
    print(f"Best modelis: {BEST_MODEL}")
    print(f"Rezultatai:   {RESULTS_DIR}")
    print(f"Lentelės:     {TABLES_DIR}")
    print(f"Paveikslai:   {FIGURES_DIR}")
    print()
    print("TEST nuo šiol laikomas užrakintu ir pagal jį modelio nebetuniname.")
    print("=" * 110)


if __name__ == "__main__":
    main()
