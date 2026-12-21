from __future__ import annotations

import json
import sys
from pathlib import Path

import torch


# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# CONFIG
# ============================================================

RUN_NAME = "fracture_yolov8s_v2_no_implant"

DATA_YAML = (
    PROJECT_ROOT
    / "data"
    / "derived"
    / "fracture_yolo_v2_no_implant"
    / "data.yaml"
)

MODEL_ROOT = (
    PROJECT_ROOT
    / "models"
    / "fracture_yolo"
)

RUN_DIR = (
    MODEL_ROOT
    / RUN_NAME
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "fracture_detection"
    / RUN_NAME
)

SEED = 20261003

BASE_MODEL = "yolov8s.pt"

EPOCHS = 120
IMAGE_SIZE = 640
BATCH_SIZE = 8
PATIENCE = 20

DEVICE = 0 if torch.cuda.is_available() else "cpu"


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Nerastas YOLO data.yaml:\n{DATA_YAML}"
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Nerastas 'ultralytics' paketas šiame .venv.\n"
            "Įdiekite: python -m pip install ultralytics"
        ) from exc

    MODEL_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    config = {
        "run_name": RUN_NAME,
        "experiment_type": "implant-positive training ablation",
        "comparison_baseline": "fracture_yolov8s_v1",
        "base_model": BASE_MODEL,
        "pretrained": True,
        "data_yaml": str(DATA_YAML),
        "epochs": EPOCHS,
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "patience": PATIENCE,
        "optimizer": "AdamW",
        "lr0": 0.001,
        "lrf": 0.01,
        "weight_decay": 0.0005,
        "cos_lr": True,
        "close_mosaic": 10,
        "seed": SEED,
        "deterministic": True,
        "device": str(DEVICE),
        "workers": 0,
        "amp": True,
        "dataset": {
            "train_images": 258,
            "train_fracture_without_implant": 103,
            "train_fracture_with_implant": 0,
            "train_no_fracture": 155,
            "validation_images": 66,
            "validation_fracture_without_implant": 18,
            "validation_fracture_with_implant": 15,
            "validation_no_fracture": 33,
            "test_images": 66,
            "test_fracture_without_implant": 18,
            "test_fracture_with_implant": 15,
            "test_no_fracture": 33,
        },
        "validation_identical_to_v1": True,
        "test_identical_to_v1": True,
        "final_mano_darbas_holdout_used": False,
    }

    config_path = (
        RESULT_DIR
        / "run_config.json"
    )

    with open(
        config_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            config,
            f,
            indent=4,
            ensure_ascii=False,
        )

    print()
    print("=" * 110)
    print("YOLOv8 V2 – MOKYMAS BE IMPLANTĄ TURINČIŲ TEIGIAMŲ TRAIN VAIZDŲ")
    print("=" * 110)
    print("Run:", RUN_NAME)
    print("Base model:", BASE_MODEL)
    print("Data:", DATA_YAML)
    print("Epochs:", EPOCHS)
    print("Image size:", IMAGE_SIZE)
    print("Batch size:", BATCH_SIZE)
    print("Patience:", PATIENCE)
    print("Device:", DEVICE)

    if torch.cuda.is_available():
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    print()
    print("TRAIN:")
    print("  lūžis be implanto: 103")
    print("  lūžis su implantu:   0")
    print("  lūžio nėra:         155")
    print()
    print("VALIDATION: identiškas V1")
    print("TEST: identiškas V1, mokymo metu nenaudojamas")
    print("Galutinis Mano_darbas holdout: NENAUDOJAMAS")
    print("=" * 110)
    print()

    model = YOLO(
        BASE_MODEL
    )

    model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        device=DEVICE,
        workers=0,
        seed=SEED,
        deterministic=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        cos_lr=True,
        patience=PATIENCE,
        close_mosaic=10,
        amp=True,
        cache=False,
        plots=True,
        save=True,
        project=str(MODEL_ROOT),
        name=RUN_NAME,
        exist_ok=True,
        verbose=True,
    )

    best_model = (
        RUN_DIR
        / "weights"
        / "best.pt"
    )

    last_model = (
        RUN_DIR
        / "weights"
        / "last.pt"
    )

    results_csv = (
        RUN_DIR
        / "results.csv"
    )

    print()
    print("=" * 110)
    print("YOLOv8 V2 MOKYMAS BAIGTAS")
    print("=" * 110)
    print("Best model:", best_model)
    print("Last model:", last_model)
    print("Training results:", results_csv)
    print("Run config:", config_path)
    print("Run directory:", RUN_DIR)

    if not best_model.exists():
        raise RuntimeError(
            "Mokymas baigėsi, bet best.pt nerastas."
        )

    if not results_csv.exists():
        raise RuntimeError(
            "Mokymas baigėsi, bet results.csv nerastas."
        )

    print()
    print("=" * 110)
    print("TRAINING PASSED")
    print("=" * 110)


if __name__ == "__main__":
    main()
