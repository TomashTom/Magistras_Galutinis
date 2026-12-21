from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = (
    ROOT
    / "data"
    / "derived"
    / "anatomy_yolo_v1"
    / "data.yaml"
)

SPLIT_SUMMARY = (
    ROOT
    / "data"
    / "splits"
    / "anatomy_yolo_v1"
    / "split_summary.csv"
)

MODEL_PROJECT = (
    ROOT
    / "models"
    / "anatomy_yolo"
)

RUN_NAME = "anatomy_yolov8s_seg_v1"

RESULTS_DIR = (
    ROOT
    / "results"
    / "anatomy_segmentation"
    / RUN_NAME
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

# ------------------------------------------------------------
# Mokymo konfigūracija
# ------------------------------------------------------------

BASE_MODEL = "yolov8s-seg.pt"

IMGSZ = 640
BATCH = 4
EPOCHS = 120
PATIENCE = 25
WORKERS = 0
SEED = 42

CLASS_NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft",
}


def safe_float(value):
    try:
        return float(value)
    except Exception:
        return None


def metric_value(obj, attr):
    try:
        return safe_float(
            getattr(obj, attr)
        )
    except Exception:
        return None


def class_maps(obj):
    try:
        values = getattr(obj, "maps")
        return [
            float(x)
            for x in values
        ]
    except Exception:
        return []


def main():
    print("=" * 110)
    print("YOLOv8s-SEG ANATOMIJOS SEGMENTACIJA V1 – TRAIN + VALID")
    print("=" * 110)

    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Nerastas data.yaml: {DATA_YAML}"
        )

    if not SPLIT_SUMMARY.exists():
        raise FileNotFoundError(
            f"Nerasta split suvestinė: {SPLIT_SUMMARY}"
        )

    split_df = pd.read_csv(
        SPLIT_SUMMARY
    )

    print("Naudojamas dataset:")
    print(
        split_df.to_string(
            index=False
        )
    )

    print()
    print("Užrakintas class mapping:")
    for class_id, name in CLASS_NAMES.items():
        print(
            f"  class {class_id} = {name}"
        )

    print()
    print("Aparatinė aplinka:")
    print(
        f"  PyTorch: {torch.__version__}"
    )
    print(
        f"  CUDA: {torch.cuda.is_available()}"
    )

    if torch.cuda.is_available():
        print(
            f"  GPU: {torch.cuda.get_device_name(0)}"
        )

    print()
    print("Mokymo parametrai:")
    print(
        f"  Modelis: {BASE_MODEL}"
    )
    print(
        f"  imgsz={IMGSZ}, batch={BATCH}, epochs={EPOCHS}, patience={PATIENCE}"
    )
    print(
        "  optimizer=AdamW, lr0=0.001, workers=0"
    )
    print(
        "  augmentacija: fliplr=0.5, degrees=7, translate=0.05, scale=0.10"
    )
    print(
        "  mosaic=0, mixup=0, flipud=0, HSV=0"
    )
    print()
    print(
        "SVARBU: šiame etape naudojami tik TRAIN ir VALID."
    )
    print(
        "TEST rinkinys NENAUDOJAMAS ir lieka užrakintas galutiniam vertinimui."
    )
    print()

    model = YOLO(
        BASE_MODEL
    )

    train_results = model.train(
        data=str(
            DATA_YAML
        ),
        imgsz=IMGSZ,
        batch=BATCH,
        epochs=EPOCHS,
        patience=PATIENCE,
        optimizer="AdamW",
        lr0=0.001,
        weight_decay=0.0005,
        workers=WORKERS,
        seed=SEED,
        deterministic=True,
        device=0 if torch.cuda.is_available() else "cpu",
        project=str(
            MODEL_PROJECT
        ),
        name=RUN_NAME,
        exist_ok=True,
        pretrained=True,
        plots=True,
        verbose=True,

        # Radiogramoms tinkama saikinga augmentacija
        fliplr=0.5,
        flipud=0.0,
        degrees=7.0,
        translate=0.05,
        scale=0.10,
        shear=0.0,
        perspective=0.0,

        # Vengiame nerealistiškų kelių rentgenogramų kompozicijų
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,

        # Rentgenogramos pilkumo skalės – spalvinės HSV augmentacijos nereikalingos
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,

        cache=False,
    )

    run_dir = Path(
        model.trainer.save_dir
    )

    best_path = (
        run_dir
        / "weights"
        / "best.pt"
    )

    last_path = (
        run_dir
        / "weights"
        / "last.pt"
    )

    if not best_path.exists():
        raise FileNotFoundError(
            f"Po mokymo nerastas best.pt: {best_path}"
        )

    print()
    print("=" * 110)
    print("MOKYMAS BAIGTAS")
    print("=" * 110)
    print(
        f"Run katalogas: {run_dir}"
    )
    print(
        f"BEST modelis:  {best_path}"
    )
    print(
        f"LAST modelis:  {last_path}"
    )

    print()
    print("Vertinamas BEST modelis tik VALID rinkinyje...")

    best_model = YOLO(
        str(
            best_path
        )
    )

    metrics = best_model.val(
        data=str(
            DATA_YAML
        ),
        split="val",
        imgsz=IMGSZ,
        batch=BATCH,
        workers=WORKERS,
        device=0 if torch.cuda.is_available() else "cpu",
        plots=True,
        project=str(
            RESULTS_DIR
        ),
        name="valid_best",
        exist_ok=True,
        verbose=True,
    )

    # --------------------------------------------------------
    # Surenkame pagrindinius box + segmentation rodiklius
    # --------------------------------------------------------

    box = getattr(
        metrics,
        "box",
        None,
    )

    seg = getattr(
        metrics,
        "seg",
        None,
    )

    summary = {
        "run_name": RUN_NAME,
        "base_model": BASE_MODEL,
        "data_yaml": str(DATA_YAML),
        "best_model": str(best_path),
        "test_used": False,
        "class_mapping": CLASS_NAMES,
        "training": {
            "imgsz": IMGSZ,
            "batch": BATCH,
            "epochs_requested": EPOCHS,
            "patience": PATIENCE,
            "optimizer": "AdamW",
            "lr0": 0.001,
            "workers": WORKERS,
            "seed": SEED,
        },
        "valid": {
            "box_precision": metric_value(box, "mp") if box is not None else None,
            "box_recall": metric_value(box, "mr") if box is not None else None,
            "box_mAP50": metric_value(box, "map50") if box is not None else None,
            "box_mAP50_95": metric_value(box, "map") if box is not None else None,
            "mask_precision": metric_value(seg, "mp") if seg is not None else None,
            "mask_recall": metric_value(seg, "mr") if seg is not None else None,
            "mask_mAP50": metric_value(seg, "map50") if seg is not None else None,
            "mask_mAP50_95": metric_value(seg, "map") if seg is not None else None,
            "box_mAP50_95_per_class": class_maps(box) if box is not None else [],
            "mask_mAP50_95_per_class": class_maps(seg) if seg is not None else [],
        },
    }

    summary_path = (
        RESULTS_DIR
        / "valid_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    class_rows = []

    box_maps = summary[
        "valid"
    ][
        "box_mAP50_95_per_class"
    ]

    mask_maps = summary[
        "valid"
    ][
        "mask_mAP50_95_per_class"
    ]

    for class_id, class_name in CLASS_NAMES.items():
        class_rows.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "box_mAP50_95": (
                    box_maps[class_id]
                    if class_id < len(box_maps)
                    else None
                ),
                "mask_mAP50_95": (
                    mask_maps[class_id]
                    if class_id < len(mask_maps)
                    else None
                ),
            }
        )

    pd.DataFrame(
        class_rows
    ).to_csv(
        RESULTS_DIR
        / "valid_per_class_map.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print("=" * 110)
    print("VALID REZULTATAI")
    print("=" * 110)

    if box is not None:
        print(
            f"BOX Precision:  {summary['valid']['box_precision']}"
        )
        print(
            f"BOX Recall:     {summary['valid']['box_recall']}"
        )
        print(
            f"BOX mAP50:      {summary['valid']['box_mAP50']}"
        )
        print(
            f"BOX mAP50-95:   {summary['valid']['box_mAP50_95']}"
        )

    if seg is not None:
        print()
        print(
            f"MASK Precision: {summary['valid']['mask_precision']}"
        )
        print(
            f"MASK Recall:    {summary['valid']['mask_recall']}"
        )
        print(
            f"MASK mAP50:     {summary['valid']['mask_mAP50']}"
        )
        print(
            f"MASK mAP50-95:  {summary['valid']['mask_mAP50_95']}"
        )

    print()
    print("MASK mAP50-95 pagal klasę:")

    for row in class_rows:
        print(
            f"  {row['class_name']}: {row['mask_mAP50_95']}"
        )

    print()
    print("=" * 110)
    print("BAIGTA")
    print("=" * 110)
    print(
        f"BEST modelis: {best_path}"
    )
    print(
        f"VALID santrauka: {summary_path}"
    )
    print(
        f"Rezultatai: {RESULTS_DIR}"
    )
    print()
    print(
        "TEST vis dar NENAUDOTAS."
    )
    print("=" * 110)


if __name__ == "__main__":
    main()
