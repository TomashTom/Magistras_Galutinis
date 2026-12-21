from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent

DATA_YAML = ROOT / "data" / "anatomy_segmentation_v3" / "data.yaml"

MODEL_ROOT = ROOT / "models" / "anatomy_yolo"

RUN_NAME = "anatomy_yolov8s_seg_v3_independent"
RUN_DIR = MODEL_ROOT / RUN_NAME

RESULTS_DIR = (
    ROOT
    / "results"
    / "anatomy_segmentation"
    / RUN_NAME
)

BASE_MODEL = "yolov8s-seg.pt"

SEED = 42

# Sąmoningai paliekame tokius pačius pagrindinius nustatymus kaip V1,
# kad V1 vs V2 skirtumą kuo labiau lemtų papildomos anotacijos,
# o ne pakeisti hiperparametrai.
TRAIN_ARGS = {
    "data": str(DATA_YAML),
    "epochs": 120,
    "imgsz": 640,
    "batch": 4,
    "patience": 25,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "workers": 0,
    "seed": SEED,
    "deterministic": True,
    "device": 0,
    "pretrained": True,
    "project": str(MODEL_ROOT),
    "name": RUN_NAME,
    "exist_ok": False,
    "verbose": True,

    # Tokia pati lengva geometrijos augmentacija kaip V1.
    "fliplr": 0.5,
    "degrees": 7.0,
    "translate": 0.05,
    "scale": 0.10,

    # Išjungta, kaip V1.
    "mosaic": 0.0,
    "mixup": 0.0,
    "hsv_h": 0.0,
    "hsv_s": 0.0,
    "hsv_v": 0.0,

    # TEST nenaudojamas nei mokymui, nei modelio parinkimui.
    "plots": True,
    "save": True,
}


def ensure_clean_output() -> None:
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Nerastas V3 data.yaml: {DATA_YAML}"
        )

    if RUN_DIR.exists():
        raise RuntimeError(
            f"RUN katalogas jau egzistuoja:\n{RUN_DIR}\n"
            "Kad netyčia neperrašytume ankstesnio eksperimento, "
            "pirmiausia jį pervadink arba pašalink."
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


def print_environment() -> None:
    print("=" * 118)
    print("ANATOMIJOS YOLOV8S-SEG V3 – NEPRIKLAUSOMAS MOKYMAS")
    print("=" * 118)
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA:    {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        print(
            f"GPU:     {torch.cuda.get_device_name(0)}"
        )
        print(
            "VRAM:    "
            f"{torch.cuda.get_device_properties(0).total_memory / 1024**2:.0f} MiB"
        )

    print()
    print(f"Dataset: {DATA_YAML}")
    print(f"Base:    {BASE_MODEL}")
    print(f"Run:     {RUN_DIR}")
    print()
    print(
        "Svarbu: mokymo metu naudojami tik TRAIN ir VALID. "
        "Užrakintas TEST-212 nenaudojamas."
    )
    print("=" * 118)


def save_config() -> None:
    payload = {
        "base_model": BASE_MODEL,
        "seed": SEED,
        "train_args": TRAIN_ARGS,
        "comparison_note": (
            "V2 mokomas nuo to paties pretrained YOLOv8s-seg bazinio modelio "
            "ir su tais pačiais pagrindiniais nustatymais kaip V1, "
            "siekiant pakartoti originalią metodiką su nauju nepriklausomu TRAIN/VAL."
        ),
        "test_policy": (
            "Nepriklausomas TEST-212 nenaudojamas mokymo ar hiperparametrų derinimo metu."
        ),
    }

    (
        RESULTS_DIR
        / "training_config.json"
    ).write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def metric_value(obj, path: str):
    cur = obj

    for part in path.split("."):
        cur = getattr(
            cur,
            part,
            None,
        )

        if cur is None:
            return None

    try:
        return float(cur)
    except Exception:
        return cur


def summarize_validation(metrics) -> dict:
    return {
        "box_precision": metric_value(
            metrics,
            "box.mp",
        ),
        "box_recall": metric_value(
            metrics,
            "box.mr",
        ),
        "box_map50": metric_value(
            metrics,
            "box.map50",
        ),
        "box_map50_95": metric_value(
            metrics,
            "box.map",
        ),
        "mask_precision": metric_value(
            metrics,
            "seg.mp",
        ),
        "mask_recall": metric_value(
            metrics,
            "seg.mr",
        ),
        "mask_map50": metric_value(
            metrics,
            "seg.map50",
        ),
        "mask_map50_95": metric_value(
            metrics,
            "seg.map",
        ),
    }


def main():
    ensure_clean_output()
    print_environment()
    save_config()

    model = YOLO(
        BASE_MODEL
    )

    print()
    print("Pradedamas V2 mokymas...")
    print()

    train_result = model.train(
        **TRAIN_ARGS
    )

    best_path = (
        RUN_DIR
        / "weights"
        / "best.pt"
    )

    last_path = (
        RUN_DIR
        / "weights"
        / "last.pt"
    )

    if not best_path.exists():
        raise FileNotFoundError(
            f"Po mokymo nerastas best.pt: {best_path}"
        )

    print()
    print("=" * 118)
    print("MOKYMAS BAIGTAS")
    print("=" * 118)
    print(f"BEST: {best_path}")
    print(f"LAST: {last_path}")
    print()

    # --------------------------------------------------------
    # Tik VALID – TEST dar neliečiame.
    # --------------------------------------------------------

    best_model = YOLO(
        str(best_path)
    )

    print("Atliekamas galutinis BEST modelio VALID įvertinimas...")
    print()

    val_metrics = best_model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=640,
        batch=4,
        device=0,
        workers=0,
        plots=True,
        project=str(RESULTS_DIR),
        name="final_valid",
        exist_ok=True,
        verbose=True,
    )

    summary = summarize_validation(
        val_metrics
    )

    (
        RESULTS_DIR
        / "final_valid_summary.json"
    ).write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Ultralytics results.csv išsaugome papildomai į thesis-friendly vietą.
    source_results_csv = RUN_DIR / "results.csv"

    if source_results_csv.exists():
        shutil.copy2(
            source_results_csv,
            RESULTS_DIR / "training_history.csv",
        )

        df = pd.read_csv(
            source_results_csv
        )

        # Best epoch pagal segmentacijos mAP50-95, jei stulpelis yra.
        seg_col_candidates = [
            c
            for c in df.columns
            if "metrics/mAP50-95(M)" in c
            or "metrics/mAP50-95(M)" == c.strip()
        ]

        if seg_col_candidates:
            col = seg_col_candidates[0]
            best_idx = df[col].astype(float).idxmax()
            best_epoch = int(
                df.loc[
                    best_idx,
                    "epoch",
                ]
            )

            best_valid_map = float(
                df.loc[
                    best_idx,
                    col,
                ]
            )

            (
                RESULTS_DIR
                / "best_epoch.txt"
            ).write_text(
                f"best_epoch={best_epoch}\n"
                f"best_valid_mask_map50_95={best_valid_map:.6f}\n",
                encoding="utf-8",
            )

    print()
    print("=" * 118)
    print("V2 VALID SUVESTINĖ")
    print("=" * 118)

    for key, value in summary.items():
        if isinstance(value, float):
            print(
                f"{key}: {value:.6f}"
            )
        else:
            print(
                f"{key}: {value}"
            )

    print()
    print(
        "TEST vis dar NEPALIESTAS. "
        "Kitas etapas bus vienkartinis V1 ir V2 palyginimas ant to paties 49 vaizdų TEST."
    )
    print()
    print(f"Modelis:    {best_path}")
    print(f"Rezultatai: {RESULTS_DIR}")
    print("=" * 118)


if __name__ == "__main__":
    main()
