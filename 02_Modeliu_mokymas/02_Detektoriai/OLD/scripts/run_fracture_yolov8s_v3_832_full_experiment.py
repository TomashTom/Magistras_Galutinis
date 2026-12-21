from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


# ============================================================
# BENDRI KELIAI
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = (
    ROOT
    / "data"
    / "derived"
    / "fracture_yolo_v3"
    / "data.yaml"
)

MANIFEST = (
    ROOT
    / "data"
    / "splits"
    / "fracture_yolo_v3"
    / "all_samples.csv"
)

MODELS_ROOT = (
    ROOT
    / "models"
    / "fracture_yolo"
)

RUN_640 = (
    MODELS_ROOT
    / "fracture_yolov8s_v3"
)

RUN_832 = (
    MODELS_ROOT
    / "fracture_yolov8s_v3_832"
)

RUN_1024 = (
    MODELS_ROOT
    / "fracture_yolov8s_v3_1024"
)

MODEL_640 = RUN_640 / "weights" / "best.pt"
MODEL_832 = RUN_832 / "weights" / "best.pt"
MODEL_1024 = RUN_1024 / "weights" / "best.pt"

LAST_832 = RUN_832 / "weights" / "last.pt"

RESULTS_OUT = (
    ROOT
    / "results"
    / "fracture_detection"
    / "fracture_yolov8s_v3_832_resolution_ablation"
)

TABLES_OUT = (
    ROOT
    / "reports"
    / "tables"
)

FIGURES_OUT = (
    ROOT
    / "reports"
    / "figures"
    / "fracture_yolo_resolution_ablation"
)

RESULTS_OUT.mkdir(parents=True, exist_ok=True)
TABLES_OUT.mkdir(parents=True, exist_ok=True)
FIGURES_OUT.mkdir(parents=True, exist_ok=True)


# ============================================================
# EKSPERIMENTO NUSTATYMAI
# ============================================================

IMGSZ_640 = 640
IMGSZ_832 = 832
IMGSZ_1024 = 1024

THRESHOLD_640 = 0.075
THRESHOLD_1024 = 0.095

PREDICT_CONF = 0.001
LOCALIZATION_IOU = 0.50

SEARCH_THRESHOLDS = np.round(
    np.arange(0.005, 0.501, 0.005),
    3,
)

TRAIN_BATCH = 8
TRAIN_WORKERS = 0
EPOCHS = 120
PATIENCE = 20
LR0 = 0.001
SEED = 0


# ============================================================
# PAGALBINĖS FUNKCIJOS
# ============================================================

def safe_div(a, b):
    return float(a / b) if b else 0.0


def read_yolo_boxes(path: Path) -> np.ndarray:
    rows = []

    if not path.exists():
        return np.empty((0, 4), dtype=float)

    for line in path.read_text(
        encoding="utf-8",
        errors="ignore",
    ).splitlines():
        parts = line.strip().split()

        if len(parts) != 5:
            continue

        _, xc, yc, w, h = map(float, parts)

        rows.append(
            [
                xc - w / 2,
                yc - h / 2,
                xc + w / 2,
                yc + h / 2,
            ]
        )

    return np.asarray(rows, dtype=float).reshape(-1, 4)


def iou_matrix(
    pred_boxes: np.ndarray,
    gt_boxes: np.ndarray,
) -> np.ndarray:
    if len(pred_boxes) == 0 or len(gt_boxes) == 0:
        return np.zeros(
            (len(pred_boxes), len(gt_boxes)),
            dtype=float,
        )

    p = pred_boxes[:, None, :]
    g = gt_boxes[None, :, :]

    x1 = np.maximum(p[..., 0], g[..., 0])
    y1 = np.maximum(p[..., 1], g[..., 1])
    x2 = np.minimum(p[..., 2], g[..., 2])
    y2 = np.minimum(p[..., 3], g[..., 3])

    inter = (
        np.maximum(0.0, x2 - x1)
        * np.maximum(0.0, y2 - y1)
    )

    p_area = (
        np.maximum(0.0, p[..., 2] - p[..., 0])
        * np.maximum(0.0, p[..., 3] - p[..., 1])
    )

    g_area = (
        np.maximum(0.0, g[..., 2] - g[..., 0])
        * np.maximum(0.0, g[..., 3] - g[..., 1])
    )

    union = p_area + g_area - inter

    return np.divide(
        inter,
        union,
        out=np.zeros_like(inter),
        where=union > 0,
    )


def resolve_project_path(value: str) -> Path:
    path = Path(str(value))

    if path.is_absolute():
        return path

    return ROOT / path


def train_or_resume_832():
    print()
    print("=" * 110)
    print("1 ETAPAS – YOLOV8S V3-832 MOKYMAS")
    print("=" * 110)

    if MODEL_832.exists():
        print("V3-832 best.pt jau egzistuoja – mokymo nekartojame.")
        print(f"Modelis: {MODEL_832}")
        return

    if RUN_832.exists() and LAST_832.exists():
        print("Rastas nebaigtas V3-832 mokymas.")
        print(f"Tęsiame nuo: {LAST_832}")
        print("Naudojame workers=0, kad išvengtume OpenCV/RAM problemos.")

        model = YOLO(str(LAST_832))

        model.train(
            resume=True,
            imgsz=IMGSZ_832,
            batch=TRAIN_BATCH,
            workers=TRAIN_WORKERS,
            device=0,
        )

    else:
        if RUN_832.exists():
            print(
                "Rastas nepilnas V3-832 katalogas be checkpointų – "
                "jis automatiškai pašalinamas."
            )
            shutil.rmtree(RUN_832)

        print("Pradedamas naujas V3-832 eksperimentas.")
        print(f"imgsz={IMGSZ_832}")
        print(f"batch={TRAIN_BATCH}")
        print(f"workers={TRAIN_WORKERS}")
        print(f"epochs={EPOCHS}")
        print(f"patience={PATIENCE}")
        print("TEST NENAUDOJAMAS.")

        model = YOLO("yolov8s.pt")

        model.train(
            data=str(DATA_YAML),
            imgsz=IMGSZ_832,
            batch=TRAIN_BATCH,
            epochs=EPOCHS,
            patience=PATIENCE,
            optimizer="AdamW",
            lr0=LR0,
            seed=SEED,
            device=0,
            project=str(MODELS_ROOT),
            name=RUN_832.name,
            pretrained=True,
            plots=True,
            save=True,
            val=True,
            exist_ok=False,
            workers=TRAIN_WORKERS,
        )

    if not MODEL_832.exists():
        raise RuntimeError(
            "Mokymas baigėsi, tačiau best.pt nerastas:\n"
            f"{MODEL_832}"
        )

    print()
    print(f"V3-832 best modelis: {MODEL_832}")


def load_valid_manifest() -> pd.DataFrame:
    manifest = pd.read_csv(
        MANIFEST,
        keep_default_na=False,
    )

    valid = manifest[
        manifest["split"]
        .astype(str)
        .str.lower()
        .eq("valid")
    ].copy()

    if len(valid) != 66:
        raise RuntimeError(
            f"Tikėtasi 66 VALID vaizdų, rasta {len(valid)}."
        )

    fracture_n = int(
        valid["target"]
        .astype(str)
        .eq("fracture")
        .sum()
    )

    no_fracture_n = len(valid) - fracture_n

    if fracture_n != 33 or no_fracture_n != 33:
        raise RuntimeError(
            "VALID sudėtis neatitinka užrakinto rinkinio: "
            f"fracture={fracture_n}, no_fracture={no_fracture_n}"
        )

    return valid


def infer_valid(
    model_path: Path,
    imgsz: int,
    valid: pd.DataFrame,
    model_name: str,
):
    model = YOLO(str(model_path))

    rows = []

    print()
    print(f"Inferencija: {model_name} | imgsz={imgsz}")

    for idx, (_, row) in enumerate(
        valid.iterrows(),
        start=1,
    ):
        image_path = resolve_project_path(
            row["image_path"]
        )

        label_path = resolve_project_path(
            row["label_path"]
        )

        gt_positive = (
            str(row["target"]) == "fracture"
        )

        gt_boxes = read_yolo_boxes(
            label_path
        )

        result = model.predict(
            source=str(image_path),
            conf=PREDICT_CONF,
            imgsz=imgsz,
            device=0,
            verbose=False,
        )[0]

        if (
            result.boxes is not None
            and len(result.boxes) > 0
        ):
            confidences = (
                result.boxes.conf
                .detach()
                .cpu()
                .numpy()
                .astype(float)
            )

            pred_boxes = (
                result.boxes.xyxyn
                .detach()
                .cpu()
                .numpy()
                .astype(float)
            )
        else:
            confidences = np.zeros(
                0,
                dtype=float,
            )

            pred_boxes = np.empty(
                (0, 4),
                dtype=float,
            )

        ious = iou_matrix(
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

        rows.append(
            {
                "sha256": str(row["sha256"]),
                "gt_positive": gt_positive,
                "max_confidence": (
                    float(confidences.max())
                    if len(confidences)
                    else 0.0
                ),
                "confidences": confidences.tolist(),
                "best_ious": best_iou_per_prediction.tolist(),
            }
        )

        if idx % 10 == 0 or idx == len(valid):
            print(f"  Apdorota {idx}/{len(valid)}")

    return rows


def threshold_metrics(rows, threshold: float):
    gt = np.asarray(
        [r["gt_positive"] for r in rows],
        dtype=bool,
    )

    pred = np.asarray(
        [
            r["max_confidence"] >= threshold
            for r in rows
        ],
        dtype=bool,
    )

    tp = int(np.sum(gt & pred))
    tn = int(np.sum((~gt) & (~pred)))
    fp = int(np.sum((~gt) & pred))
    fn = int(np.sum(gt & (~pred)))

    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    specificity = safe_div(tn, tn + fp)
    f1 = safe_div(
        2 * precision * recall,
        precision + recall,
    )

    balanced_accuracy = (
        recall + specificity
    ) / 2

    positives = [
        r for r in rows
        if r["gt_positive"]
    ]

    localized = 0

    for r in positives:
        ok = any(
            conf >= threshold
            and iou >= LOCALIZATION_IOU
            for conf, iou in zip(
                r["confidences"],
                r["best_ious"],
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


def calibrate_832(rows_832):
    table = pd.DataFrame(
        [
            threshold_metrics(
                rows_832,
                threshold,
            )
            for threshold in SEARCH_THRESHOLDS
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

    table.to_csv(
        RESULTS_OUT
        / "v3_832_valid_threshold_curve.csv",
        index=False,
        encoding="utf-8-sig",
    )

    return table, selected


def get_ultralytics_map(
    model_path: Path,
    imgsz: int,
    name: str,
):
    model = YOLO(str(model_path))

    metrics = model.val(
        data=str(DATA_YAML),
        split="val",
        imgsz=imgsz,
        conf=PREDICT_CONF,
        device=0,
        plots=False,
        verbose=False,
        project=str(
            RESULTS_OUT
            / "ultralytics_validation"
        ),
        name=name,
        exist_ok=True,
    )

    return {
        "ultralytics_precision": float(metrics.box.mp),
        "ultralytics_recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
    }


def to_lithuanian_table(
    comparison: pd.DataFrame,
) -> pd.DataFrame:
    out = comparison.copy()

    out = out.rename(
        columns={
            "model": "Modelis",
            "imgsz": "Įvesties raiška",
            "threshold": "Confidence slenkstis",
            "precision": "Tikslumas",
            "recall": "Jautrumas",
            "specificity": "Specifiškumas",
            "f1": "F1",
            "balanced_accuracy": "Subalansuotas tikslumas",
            "localization_success_iou_ge_050": "Lokalizacija IoU ≥ 0,50",
            "map50": "mAP50",
            "map50_95": "mAP50–95",
        }
    )

    keep = [
        "Modelis",
        "Įvesties raiška",
        "Confidence slenkstis",
        "Tikslumas",
        "Jautrumas",
        "Specifiškumas",
        "F1",
        "Subalansuotas tikslumas",
        "Lokalizacija IoU ≥ 0,50",
        "mAP50",
        "mAP50–95",
    ]

    return out[keep]


def make_figure(
    comparison: pd.DataFrame,
):
    plot_df = comparison.set_index(
        "model"
    )[
        [
            "f1",
            "balanced_accuracy",
            "localization_success_iou_ge_050",
            "map50",
        ]
    ] * 100.0

    plot_df.columns = [
        "F1",
        "Subalansuotas tikslumas",
        "Lokalizacija (IoU ≥ 0,50)",
        "mAP50",
    ]

    ax = plot_df.plot(
        kind="bar",
        figsize=(12, 7),
        width=0.78,
    )

    ax.set_title(
        "YOLOv8s V3 įvesties raiškos įtaka VALID rinkinyje"
    )
    ax.set_xlabel("Modelio variantas")
    ax.set_ylabel("Rodiklis, %")
    ax.set_ylim(0, 100)
    ax.grid(
        axis="y",
        alpha=0.25,
    )
    ax.legend(
        title="Rodiklis",
        loc="lower center",
        bbox_to_anchor=(0.5, -0.28),
        ncol=2,
    )

    ax.set_xticklabels(
        [
            "V3–640",
            "V3–832",
            "V3–1024",
        ],
        rotation=0,
    )

    plt.tight_layout()

    path = (
        FIGURES_OUT
        / "yolov8s_v3_640_832_1024_valid_palyginimas.png"
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return path


def main():
    print("=" * 110)
    print("YOLOV8S V3-832 – PILNAS RAIŠKOS EKSPERIMENTAS")
    print("=" * 110)
    print("Vienas skriptas atliks:")
    print("1. V3-832 mokymą arba pratęs nutrūkusį mokymą.")
    print("2. V3-832 confidence threshold kalibravimą tik VALID rinkinyje.")
    print("3. V3-640, V3-832 ir V3-1024 palyginimą tuo pačiu VALID rinkiniu.")
    print("4. mAP50 ir mAP50–95 perskaičiavimą.")
    print("5. CSV / JSON rezultatų ir lietuviškos diagramos išsaugojimą.")
    print()
    print("SVARBU: TEST ŠIAME SKRIPTE APSKRITAI NENAUDOJAMAS.")
    print("=" * 110)

    for required in (
        DATA_YAML,
        MANIFEST,
        MODEL_640,
        MODEL_1024,
    ):
        if not required.exists():
            raise FileNotFoundError(
                f"Nerastas būtinas failas:\n{required}"
            )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA nepasiekiama."
        )

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    # --------------------------------------------------------
    # 1. MOKYMAS
    # --------------------------------------------------------
    train_or_resume_832()

    # --------------------------------------------------------
    # 2. VALID INFERENCIJA
    # --------------------------------------------------------
    print()
    print("=" * 110)
    print("2 ETAPAS – VALID INFERENCIJA IR THRESHOLD KALIBRAVIMAS")
    print("=" * 110)

    valid = load_valid_manifest()

    rows_640 = infer_valid(
        MODEL_640,
        IMGSZ_640,
        valid,
        "V3-640",
    )

    rows_832 = infer_valid(
        MODEL_832,
        IMGSZ_832,
        valid,
        "V3-832",
    )

    rows_1024 = infer_valid(
        MODEL_1024,
        IMGSZ_1024,
        valid,
        "V3-1024",
    )

    _, selected_832 = calibrate_832(
        rows_832
    )

    threshold_832 = float(
        selected_832["threshold"]
    )

    print()
    print(
        "PASIRINKTAS V3-832 VALID THRESHOLD: "
        f"{threshold_832:.3f}"
    )

    # --------------------------------------------------------
    # 3. IMAGE-LEVEL + LOKALIZACIJOS PALYGINIMAS
    # --------------------------------------------------------
    m640 = threshold_metrics(
        rows_640,
        THRESHOLD_640,
    )

    m832 = threshold_metrics(
        rows_832,
        threshold_832,
    )

    m1024 = threshold_metrics(
        rows_1024,
        THRESHOLD_1024,
    )

    # --------------------------------------------------------
    # 4. ULTRALYTICS mAP
    # --------------------------------------------------------
    print()
    print("=" * 110)
    print("3 ETAPAS – STANDARTINIŲ mAP RODIKLIŲ PERSKAIČIAVIMAS")
    print("=" * 110)

    map640 = get_ultralytics_map(
        MODEL_640,
        IMGSZ_640,
        "v3_640_valid",
    )

    map832 = get_ultralytics_map(
        MODEL_832,
        IMGSZ_832,
        "v3_832_valid",
    )

    map1024 = get_ultralytics_map(
        MODEL_1024,
        IMGSZ_1024,
        "v3_1024_valid",
    )

    comparison = pd.DataFrame(
        [
            {
                "model": "V3-640",
                "imgsz": IMGSZ_640,
                **m640,
                **map640,
            },
            {
                "model": "V3-832",
                "imgsz": IMGSZ_832,
                **m832,
                **map832,
            },
            {
                "model": "V3-1024",
                "imgsz": IMGSZ_1024,
                **m1024,
                **map1024,
            },
        ]
    )

    comparison_path = (
        RESULTS_OUT
        / "valid_resolution_comparison.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False,
        encoding="utf-8-sig",
    )

    lt_table = to_lithuanian_table(
        comparison
    )

    lt_table_path = (
        TABLES_OUT
        / "fracture_yolo_640_832_1024_valid_palyginimas_lt.csv"
    )

    lt_table.to_csv(
        lt_table_path,
        index=False,
        encoding="utf-8-sig",
    )

    json_path = (
        RESULTS_OUT
        / "valid_resolution_comparison.json"
    )

    json_path.write_text(
        json.dumps(
            comparison.to_dict(
                orient="records"
            ),
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    figure_path = make_figure(
        comparison
    )

    # --------------------------------------------------------
    # 5. GALUTINĖ TERMINALO SUVESTINĖ
    # --------------------------------------------------------
    print()
    print("=" * 110)
    print("GALUTINIS VALID RAIŠKOS PALYGINIMAS")
    print("=" * 110)

    for _, row in comparison.iterrows():
        print()
        print(
            f"{row['model']} | imgsz={int(row['imgsz'])} "
            f"| threshold={row['threshold']:.3f}"
        )
        print(
            f"  Precision:           "
            f"{row['precision'] * 100:.2f}%"
        )
        print(
            f"  Recall / jautrumas:  "
            f"{row['recall'] * 100:.2f}%"
        )
        print(
            f"  Specifiškumas:       "
            f"{row['specificity'] * 100:.2f}%"
        )
        print(
            f"  F1:                  "
            f"{row['f1'] * 100:.2f}%"
        )
        print(
            f"  Balanced accuracy:   "
            f"{row['balanced_accuracy'] * 100:.2f}%"
        )
        print(
            f"  Lokalizacija IoU>=.50: "
            f"{int(row['localized_iou_ge_050'])}/"
            f"{int(row['positive_images'])} "
            f"= "
            f"{row['localization_success_iou_ge_050'] * 100:.2f}%"
        )
        print(
            f"  mAP50:               "
            f"{row['map50'] * 100:.2f}%"
        )
        print(
            f"  mAP50-95:            "
            f"{row['map50_95'] * 100:.2f}%"
        )

    print()
    print("=" * 110)
    print("FAILAI")
    print("=" * 110)
    print(f"V3-832 modelis: {MODEL_832}")
    print(f"Pilnas CSV:      {comparison_path}")
    print(f"LT lentelė:      {lt_table_path}")
    print(f"JSON:            {json_path}")
    print(f"Diagrama:        {figure_path}")
    print()
    print("TEST NELIESTAS.")
    print("=" * 110)


if __name__ == "__main__":
    main()
