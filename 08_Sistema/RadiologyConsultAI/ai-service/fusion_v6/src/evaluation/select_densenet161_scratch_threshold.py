from pathlib import Path
import sys
import json
import hashlib

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader
from torchvision.models import densenet161

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    roc_curve,
)


# ============================================================
# PROJECT ROOT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )


from src.data.densenet_dataset import (
    HumerusFractureDataset,
    get_eval_transform,
    SPLIT_FILES,
    IMAGE_SIZE,
    SEED,
)


# ============================================================
# RUN
# ============================================================

RUN_NAME = "mura_humerus_scratch_v1"

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "densenet161"
    / RUN_NAME
    / "best_model.pt"
)

RUN_CONFIG_PATH = (
    PROJECT_ROOT
    / "results"
    / "classification"
    / RUN_NAME
    / "run_config.json"
)

VAL_CSV = SPLIT_FILES["val"]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "classification"
    / RUN_NAME
    / "threshold_selection"
)

PREDICTIONS_CSV = (
    OUTPUT_DIR
    / "val_predictions.csv"
)

THRESHOLD_SCAN_CSV = (
    OUTPUT_DIR
    / "threshold_scan.csv"
)

RESULT_JSON = (
    OUTPUT_DIR
    / "selected_threshold.json"
)


# ============================================================
# KONFIGŪRACIJA
# ============================================================

BATCH_SIZE = 8
NUM_WORKERS = 0


# ============================================================
# FUNKCIJOS
# ============================================================

def sha256_file(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


def calculate_metrics(
    y_true,
    probabilities,
    threshold,
):

    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    predictions = (
        probabilities >= threshold
    ).astype(int)


    accuracy = accuracy_score(
        y_true,
        predictions,
    )

    balanced_accuracy = (
        balanced_accuracy_score(
            y_true,
            predictions,
        )
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0,
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities,
    )

    pr_auc = average_precision_score(
        y_true,
        probabilities,
    )


    tn, fp, fn, tp = (
        confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).ravel()
    )


    sensitivity = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )


    return {
        "threshold":
            float(threshold),

        "accuracy":
            float(accuracy),

        "balanced_accuracy":
            float(balanced_accuracy),

        "f1":
            float(f1),

        "roc_auc":
            float(roc_auc),

        "pr_auc":
            float(pr_auc),

        "sensitivity":
            float(sensitivity),

        "specificity":
            float(specificity),

        "tn":
            int(tn),

        "fp":
            int(fp),

        "fn":
            int(fn),

        "tp":
            int(tp),
    }


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 110)
    print("DENSENET161 VALIDATION THRESHOLD SELECTION")
    print("=" * 110)


    # --------------------------------------------------------
    # FAILAI
    # --------------------------------------------------------

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            MODEL_PATH
        )

    if not RUN_CONFIG_PATH.exists():
        raise FileNotFoundError(
            RUN_CONFIG_PATH
        )

    if not VAL_CSV.exists():
        raise FileNotFoundError(
            VAL_CSV
        )


    # --------------------------------------------------------
    # RUN CONFIG + SPLIT FINGERPRINT
    # --------------------------------------------------------

    with open(
        RUN_CONFIG_PATH,
        "r",
        encoding="utf-8",
    ) as f:

        run_config = json.load(f)


    expected_val_sha = (
        run_config[
            "split_fingerprints"
        ][
            "val_csv_sha256"
        ]
    )

    current_val_sha = sha256_file(
        VAL_CSV
    )


    print(
        "Validation CSV fingerprint match:",
        current_val_sha
        == expected_val_sha,
    )


    if current_val_sha != expected_val_sha:

        raise RuntimeError(
            "Validation CSV pasikeitė po modelio mokymo."
        )


    # --------------------------------------------------------
    # DEVICE
    # --------------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )


    print(
        "Device:",
        device,
    )

    if device.type == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )


    # --------------------------------------------------------
    # CHECKPOINT
    # --------------------------------------------------------

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False,
    )


    print()
    print("CHECKPOINT")
    print("-" * 110)

    print(
        "Epoch:",
        checkpoint["epoch"],
    )

    print(
        "Saved validation ROC-AUC:",
        round(
            checkpoint[
                "val_metrics"
            ][
                "roc_auc"
            ],
            6,
        ),
    )

    print(
        "Image size:",
        checkpoint["image_size"],
    )

    print(
        "Seed:",
        checkpoint["seed"],
    )


    if checkpoint["image_size"] != IMAGE_SIZE:

        raise RuntimeError(
            "Checkpoint image_size nesutampa."
        )


    if checkpoint["seed"] != SEED:

        raise RuntimeError(
            "Checkpoint seed nesutampa."
        )


    # --------------------------------------------------------
    # MODELIS
    #
    # weights=None, nes įkeliame jau išmokytą checkpoint.
    # --------------------------------------------------------

    model = densenet161(
        weights=None
    )

    model.classifier = nn.Linear(
        model.classifier.in_features,
        1,
    )


    model.load_state_dict(
        checkpoint[
            "model_state_dict"
        ],
        strict=True,
    )


    model = model.to(
        device
    )

    model.eval()


    # --------------------------------------------------------
    # TIK VALIDATION DATASET
    #
    # TEST ir SECONDARY čia net nekuriami.
    # --------------------------------------------------------

    val_dataset = HumerusFractureDataset(
        VAL_CSV,
        transform=get_eval_transform(),
    )


    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(
            device.type == "cuda"
        ),
        drop_last=False,
    )


    print()
    print(
        "Validation images:",
        len(val_dataset),
    )

    print(
        "Validation patients:",
        val_dataset.df[
            "patient_id"
        ].nunique(),
    )


    # --------------------------------------------------------
    # INFERENCE
    # --------------------------------------------------------

    y_true = []
    probabilities = []

    patient_ids = []
    sha256_values = []
    source_refs = []


    with torch.no_grad():

        for batch in val_loader:

            images = batch[
                "image"
            ].to(
                device,
                non_blocking=True,
            )


            with torch.amp.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=(
                    device.type
                    == "cuda"
                ),
            ):

                logits = model(
                    images
                )


            probs = torch.sigmoid(
                logits
            )


            y_true.extend(
                batch[
                    "label"
                ]
                .view(-1)
                .cpu()
                .numpy()
                .astype(int)
                .tolist()
            )


            probabilities.extend(
                probs
                .view(-1)
                .cpu()
                .numpy()
                .tolist()
            )


            patient_ids.extend(
                batch[
                    "patient_id"
                ]
            )

            sha256_values.extend(
                batch[
                    "sha256"
                ]
            )

            source_refs.extend(
                batch[
                    "source_ref"
                ]
            )


    y_true = np.asarray(
        y_true,
        dtype=int,
    )

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )


    if len(y_true) != 108:
        raise RuntimeError(
            f"Tikėtasi 108 VAL vaizdų, "
            f"bet gauta {len(y_true)}."
        )


    # --------------------------------------------------------
    # BENDROS THRESHOLD-INDEPENDENT METRIKOS
    # --------------------------------------------------------

    roc_auc = roc_auc_score(
        y_true,
        probabilities,
    )

    pr_auc = average_precision_score(
        y_true,
        probabilities,
    )


    print()
    print("VALIDATION PROBABILITY METRICS")
    print("-" * 110)

    print(
        "ROC-AUC:",
        f"{roc_auc:.6f}",
    )

    print(
        "PR-AUC:",
        f"{pr_auc:.6f}",
    )


    # --------------------------------------------------------
    # ROC THRESHOLDS / YOUDEN J
    #
    # J = sensitivity + specificity - 1
    #
    # Balanced Accuracy = (J + 1) / 2
    # --------------------------------------------------------

    fpr, tpr, thresholds = roc_curve(
        y_true,
        probabilities,
    )


    scan_rows = []


    for threshold, false_positive_rate, true_positive_rate in zip(
        thresholds,
        fpr,
        tpr,
    ):

        if not np.isfinite(
            threshold
        ):
            continue


        specificity = (
            1.0
            - false_positive_rate
        )

        youden_j = (
            true_positive_rate
            + specificity
            - 1.0
        )

        balanced_accuracy = (
            (
                true_positive_rate
                + specificity
            )
            / 2.0
        )


        scan_rows.append(
            {
                "threshold":
                    float(threshold),

                "sensitivity":
                    float(
                        true_positive_rate
                    ),

                "specificity":
                    float(
                        specificity
                    ),

                "youden_j":
                    float(
                        youden_j
                    ),

                "balanced_accuracy":
                    float(
                        balanced_accuracy
                    ),

                "distance_from_0_5":
                    float(
                        abs(
                            threshold
                            - 0.5
                        )
                    ),
            }
        )


    scan = pd.DataFrame(
        scan_rows
    )


    # --------------------------------------------------------
    # GERIAUSIAS THRESHOLD
    #
    # 1. maksimalus Youden J
    # 2. jei lygios reikšmės – threshold arčiausiai 0.5
    # --------------------------------------------------------

    best_j = scan[
        "youden_j"
    ].max()


    best_candidates = scan[
        np.isclose(
            scan[
                "youden_j"
            ],
            best_j,
            atol=1e-12,
        )
    ].copy()


    best_candidates = (
        best_candidates
        .sort_values(
            [
                "distance_from_0_5",
                "threshold",
            ],
            ascending=[
                True,
                True,
            ],
        )
    )


    selected_threshold = float(
        best_candidates.iloc[0][
            "threshold"
        ]
    )


    # --------------------------------------------------------
    # METRIKOS: 0.5 VS SELECTED
    # --------------------------------------------------------

    metrics_05 = calculate_metrics(
        y_true,
        probabilities,
        threshold=0.5,
    )


    metrics_selected = calculate_metrics(
        y_true,
        probabilities,
        threshold=selected_threshold,
    )


    # --------------------------------------------------------
    # SAVE PREDICTIONS
    # --------------------------------------------------------

    predictions_df = pd.DataFrame(
        {
            "patient_id":
                patient_ids,

            "sha256":
                sha256_values,

            "source_ref":
                source_refs,

            "true_label":
                y_true,

            "probability_fracture":
                probabilities,

            "prediction_threshold_0_5":
                (
                    probabilities
                    >= 0.5
                ).astype(int),

            "prediction_selected_threshold":
                (
                    probabilities
                    >= selected_threshold
                ).astype(int),
        }
    )


    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )


    predictions_df.to_csv(
        PREDICTIONS_CSV,
        index=False,
        encoding="utf-8-sig",
    )


    scan.to_csv(
        THRESHOLD_SCAN_CSV,
        index=False,
        encoding="utf-8-sig",
    )


    # --------------------------------------------------------
    # RESULT JSON
    # --------------------------------------------------------

    result = {
        "run_name":
            RUN_NAME,

        "model_path":
            str(MODEL_PATH),

        "checkpoint_epoch":
            int(
                checkpoint["epoch"]
            ),

        "model_selection_metric":
            "validation ROC-AUC",

        "validation_roc_auc":
            float(roc_auc),

        "validation_pr_auc":
            float(pr_auc),

        "threshold_selection_method":
            (
                "Maximum Youden J "
                "(equivalent to maximum balanced accuracy)"
            ),

        "selected_threshold":
            selected_threshold,

        "metrics_threshold_0_5":
            metrics_05,

        "metrics_selected_threshold":
            metrics_selected,

        "validation_images":
            int(
                len(y_true)
            ),

        "validation_patients":
            int(
                val_dataset.df[
                    "patient_id"
                ].nunique()
            ),

        "val_csv_sha256":
            current_val_sha,

        "test_evaluated":
            False,

        "secondary_evaluation_evaluated":
            False,
    }


    with open(
        RESULT_JSON,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            result,
            f,
            indent=4,
            ensure_ascii=False,
        )


    # --------------------------------------------------------
    # PRINT
    # --------------------------------------------------------

    print()
    print("=" * 110)
    print("THRESHOLD SELECTION RESULT")
    print("=" * 110)

    print(
        "Selected threshold:",
        f"{selected_threshold:.6f}",
    )

    print(
        "Method:",
        "Maximum Youden J / Balanced Accuracy",
    )


    print()
    print("THRESHOLD = 0.500000")
    print("-" * 110)

    print(
        "Balanced accuracy:",
        f"{metrics_05['balanced_accuracy']:.4f}",
    )

    print(
        "Sensitivity:",
        f"{metrics_05['sensitivity']:.4f}",
    )

    print(
        "Specificity:",
        f"{metrics_05['specificity']:.4f}",
    )

    print(
        "F1:",
        f"{metrics_05['f1']:.4f}",
    )

    print(
        "Confusion matrix:",
        f"TN={metrics_05['tn']}, "
        f"FP={metrics_05['fp']}, "
        f"FN={metrics_05['fn']}, "
        f"TP={metrics_05['tp']}",
    )


    print()
    print(
        f"THRESHOLD = "
        f"{selected_threshold:.6f}"
    )
    print("-" * 110)

    print(
        "Balanced accuracy:",
        f"{metrics_selected['balanced_accuracy']:.4f}",
    )

    print(
        "Sensitivity:",
        f"{metrics_selected['sensitivity']:.4f}",
    )

    print(
        "Specificity:",
        f"{metrics_selected['specificity']:.4f}",
    )

    print(
        "F1:",
        f"{metrics_selected['f1']:.4f}",
    )

    print(
        "Confusion matrix:",
        f"TN={metrics_selected['tn']}, "
        f"FP={metrics_selected['fp']}, "
        f"FN={metrics_selected['fn']}, "
        f"TP={metrics_selected['tp']}",
    )


    print()
    print("FILES")
    print("-" * 110)

    print(PREDICTIONS_CSV)
    print(THRESHOLD_SCAN_CSV)
    print(RESULT_JSON)


    print()
    print(
        "TEST evaluated:",
        False,
    )

    print(
        "SECONDARY evaluated:",
        False,
    )


    print()
    print("=" * 110)
    print("VALIDATION THRESHOLD LOCKED")
    print("=" * 110)


if __name__ == "__main__":
    main()
