import os
import gc
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

os.environ["TORCH_HOME"] = str(
    ROOT / "cache" / "torch"
)

import torch
import torchvision

from torch.utils.data import Dataset, DataLoader
from torchvision.transforms.functional import to_tensor
from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights
)
from torchvision.models.detection.faster_rcnn import (
    FastRCNNPredictor
)
from torchvision.ops import box_iou

# ==========================================
# KONFIGURACIJA
# ==========================================

DATA = ROOT / "data/derived/fracture_detection_B_500pedia_v1"

MANIFEST = DATA / "source_manifest.csv"

OUT = ROOT / (
    "models/fracture_detection_B/"
    "fasterrcnn_resnet50_fpn_B_v1"
)

EPOCHS = 80
PATIENCE = 15
BATCH = 2
LR = 0.0001
WEIGHT_DECAY = 0.0005
SEED = 42
IMAGE_SIZE = 640

DEVICE = torch.device("cuda:0")

print("\n==========================================")
print("FASTER R-CNN - EKSPERIMENTAS A")
print("==========================================")

# ==========================================
# SAUGUMAS
# ==========================================

if ROOT.name != "Magistras_Naujas_Nepriklausomas_Tyrimas":
    raise RuntimeError("Neteisingas projekto katalogas.")

if not DATA.is_dir():
    raise FileNotFoundError(DATA)

if not MANIFEST.is_file():
    raise FileNotFoundError(MANIFEST)

if OUT.exists():
    raise FileExistsError(
        f"Modelio katalogas jau egzistuoja: {OUT}"
    )

if not OUT.resolve().is_relative_to(ROOT.resolve()):
    raise RuntimeError("Netinkamas rezultatu katalogas.")

if not torch.cuda.is_available():
    raise RuntimeError("CUDA neveikia. Mokymas nepradetas.")

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("GPU:", torch.cuda.get_device_name(0))

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.benchmark = False

# ==========================================
# DUOMENU RINKINYS
# ==========================================

class FractureDataset(Dataset):

    def __init__(self, rows, training=False):
        self.rows = rows.reset_index(drop=True)
        self.training = training

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):

        row = self.rows.iloc[index]

        image_path = DATA / row["dataset_image"]
        label_path = DATA / row["dataset_label"]

        with Image.open(image_path) as im:
            image = im.convert("RGB")

        width, height = image.size

        image = to_tensor(image)

        boxes = []

        for line in label_path.read_text(
            encoding="utf-8-sig"
        ).splitlines():

            if not line.strip():
                continue

            parts = line.split()

            if len(parts) != 5 or parts[0] != "0":
                raise RuntimeError(
                    f"Netinkama anotacija: {label_path}"
                )

            x, y, w, h = map(float, parts[1:])

            x1 = max(0.0, (x - w / 2) * width)
            y1 = max(0.0, (y - h / 2) * height)
            x2 = min(float(width), (x + w / 2) * width)
            y2 = min(float(height), (y + h / 2) * height)

            if x2 <= x1 or y2 <= y1:
                raise RuntimeError(
                    f"Netinkamas BBox: {label_path}"
                )

            boxes.append([x1, y1, x2, y2])

        if boxes:
            boxes = torch.tensor(
                boxes, dtype=torch.float32
            )
        else:
            boxes = torch.zeros(
                (0, 4), dtype=torch.float32
            )

        labels = torch.ones(
            (len(boxes),), dtype=torch.int64
        )

        # Horizontali augmentacija TRAIN rinkinyje.
        if self.training and random.random() < 0.5:
            image = torch.flip(image, dims=[2])

            if len(boxes):
                old_x1 = boxes[:, 0].clone()
                old_x2 = boxes[:, 2].clone()

                boxes[:, 0] = width - old_x2
                boxes[:, 2] = width - old_x1

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([index]),
        }

        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


df = pd.read_csv(
    MANIFEST,
    dtype=str,
    keep_default_na=False,
    encoding="utf-8-sig"
)

train_df = df[df["split"] == "train"].copy()
valid_df = df[df["split"] == "val"].copy()

assert len(train_df) == 943
assert len(valid_df) == 107

assert int(
    (train_df["fracture_label"] == "1").sum()
) == 652

assert int(
    (valid_df["fracture_label"] == "1").sum()
) == 35

assert not (
    set(train_df["sha256"])
    & set(valid_df["sha256"])
)

train_ds = FractureDataset(train_df, training=True)
valid_ds = FractureDataset(valid_df, training=False)

train_loader = DataLoader(
    train_ds,
    batch_size=BATCH,
    shuffle=True,
    num_workers=0,
    collate_fn=collate_fn
)

valid_loader = DataLoader(
    valid_ds,
    batch_size=1,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_fn
)

print("\nTRAIN:", len(train_ds))
print("VALID:", len(valid_ds))

# ==========================================
# MODELIS
# ==========================================

print("\n=== MODELIO PARUOSIMAS ===")

weights = FasterRCNN_ResNet50_FPN_Weights.COCO_V1

model = fasterrcnn_resnet50_fpn(
    weights=weights,
    min_size=IMAGE_SIZE,
    max_size=IMAGE_SIZE,
    box_score_thresh=0.001,
    box_nms_thresh=0.7,
    box_detections_per_img=100
)

in_features = (
    model.roi_heads.box_predictor.cls_score.in_features
)

model.roi_heads.box_predictor = FastRCNNPredictor(
    in_features,
    2
)

model.to(DEVICE)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scaler = torch.amp.GradScaler("cuda")

# ==========================================
# VALIDAVIMO AP@0.5
# ==========================================

@torch.no_grad()
def evaluate_ap50(model, loader):

    model.eval()

    predictions = []
    n_gt = 0

    for images, targets in loader:

        images = [
            image.to(DEVICE)
            for image in images
        ]

        outputs = model(images)

        for output, target in zip(outputs, targets):

            pred_boxes = output["boxes"].cpu()
            scores = output["scores"].cpu()

            gt_boxes = target["boxes"]

            n_gt += len(gt_boxes)

            matched = set()

            order = torch.argsort(
                scores, descending=True
            )

            for idx in order:

                score = float(scores[idx])

                if score < 0.001:
                    continue

                tp = 0

                if len(gt_boxes):

                    ious = box_iou(
                        pred_boxes[idx].unsqueeze(0),
                        gt_boxes
                    )[0]

                    best_iou, best_idx = (
                        torch.max(ious, dim=0)
                    )

                    match_idx = int(best_idx)

                    if (
                        float(best_iou) >= 0.5
                        and match_idx not in matched
                    ):
                        tp = 1
                        matched.add(match_idx)

                predictions.append((score, tp))

    if n_gt == 0:
        raise RuntimeError("VALID neturi BBox.")

    predictions.sort(
        key=lambda value: value[0],
        reverse=True
    )

    if not predictions:
        return 0.0, 0.0, 0.0

    tp = np.array(
        [p[1] for p in predictions],
        dtype=np.float64
    )

    fp = 1.0 - tp

    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(fp)

    recall = cumulative_tp / n_gt

    precision = cumulative_tp / np.maximum(
        cumulative_tp + cumulative_fp, 1
    )

    # PR kreives integralas su precision envelope.
    mrec = np.concatenate(
        ([0.0], recall, [1.0])
    )

    mpre = np.concatenate(
        ([1.0], precision, [0.0])
    )

    mpre = np.maximum.accumulate(
        mpre[::-1]
    )[::-1]

    changes = np.where(
        mrec[1:] != mrec[:-1]
    )[0]

    ap50 = float(np.sum(
        (mrec[changes + 1] - mrec[changes])
        * mpre[changes + 1]
    ))

    return (
        ap50,
        float(recall[-1]),
        float(precision[-1])
    )

# ==========================================
# MOKYMAS
# ==========================================

OUT.mkdir(parents=True, exist_ok=False)

config = {
    "model": "Faster R-CNN ResNet50-FPN",
    "pretrained": "COCO_V1",
    "train_images": 943,
    "valid_images": 107,
    "epochs_max": EPOCHS,
    "patience": PATIENCE,
    "batch": BATCH,
    "lr": LR,
    "weight_decay": WEIGHT_DECAY,
    "image_size": IMAGE_SIZE,
    "seed": SEED,
    "selection_metric": "validation_AP50",
    "validation_iou": 0.5,
    "validation_min_conf": 0.001,
    "patient_independence_fully_verified": False,
    "test_evaluated": False
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)

history = []

best_ap = -1.0
best_epoch = 0
no_improvement = 0

print("\n==========================================")
print("PRADEDAMAS FASTER R-CNN MOKYMAS")
print("==========================================")

for epoch in range(1, EPOCHS + 1):

    start = time.time()

    model.train()

    losses = []

    for images, targets in train_loader:

        images = [
            image.to(DEVICE)
            for image in images
        ]

        targets = [
            {
                k: v.to(DEVICE)
                for k, v in target.items()
            }
            for target in targets
        ]

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            "cuda", dtype=torch.float16
        ):
            loss_dict = model(images, targets)

            total_loss = sum(
                value for value in loss_dict.values()
            )

        if not torch.isfinite(total_loss):
            raise RuntimeError(
                f"Netinkama loss reiksme epochoje {epoch}."
            )

        scaler.scale(total_loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 5.0
        )

        scaler.step(optimizer)
        scaler.update()

        losses.append(float(total_loss.item()))

    ap50, recall50, precision50 = evaluate_ap50(
        model, valid_loader
    )

    avg_loss = float(np.mean(losses))

    history.append({
        "epoch": epoch,
        "train_loss": avg_loss,
        "val_ap50": ap50,
        "val_recall50": recall50,
        "val_precision50": precision50,
        "seconds": round(time.time() - start, 1)
    })

    pd.DataFrame(history).to_csv(
        OUT / "results.csv",
        index=False,
        encoding="utf-8-sig"
    )

    if ap50 > best_ap + 1e-6:

        best_ap = ap50
        best_epoch = epoch
        no_improvement = 0

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "ap50": ap50,
                "config": config
            },
            OUT / "best.pt"
        )

    else:
        no_improvement += 1

    print(
        f"Epoch {epoch:03d}/{EPOCHS} | "
        f"loss={avg_loss:.4f} | "
        f"AP50={ap50:.4f} | "
        f"Recall50={recall50:.4f} | "
        f"best={best_ap:.4f} "
        f"(epoch {best_epoch})",
        flush=True
    )

    if no_improvement >= PATIENCE:
        print(
            f"\nEarly stopping: {PATIENCE} "
            "epochu be AP50 pagerejimo."
        )
        break

# ==========================================
# GALUTINIAI REZULTATAI
# ==========================================

torch.save(
    {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "config": config
    },
    OUT / "last.pt"
)

summary = {
    "epochs_completed": epoch,
    "best_epoch": best_epoch,
    "best_validation_ap50": best_ap,
    "best_model": str(OUT / "best.pt"),
    "last_model": str(OUT / "last.pt"),
    "evaluation_status": "VALID_ONLY",
    "test_evaluated": False
}

(OUT / "summary.json").write_text(
    json.dumps(
        summary, indent=2, ensure_ascii=False
    ),
    encoding="utf-8"
)

print("\n==========================================")
print("FASTER R-CNN MOKYMAS BAIGTAS")
print("==========================================")

print("Epochos:", epoch)
print("Geriausia epocha:", best_epoch)
print("Geriausias VALID AP50:", round(best_ap, 4))

print("\nBEST:", OUT / "best.pt")
print("LAST:", OUT / "last.pt")
print("HISTORY:", OUT / "results.csv")

print("\nOriginalus modeliai nepakeisti.")
print("A eksperimento duomenys nepakeisti.")
print("Nepriklausomas TEST nevertintas.")

