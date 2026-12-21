from pathlib import Path
from itertools import combinations
import json

import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

DENSE_ROOT = (
    EXP
    / "results/ensemble_v1/densenet_valid_predictions_amp"
)

OTHER_ROOT = EXP / "results/classification"

OUT = EXP / "results/ensemble_v1/ensemble_analysis_v1"

VAL_CSV = (
    EXP / "data/splits/densenet161_v2_final/val.csv"
)

DENSE = {
    "DenseNet_V2": "densenet161_v2_independent",
    "DenseNet_V3A": "densenet161_v3a_lower_lr",
    "DenseNet_V3B": "densenet161_v3b_384",
    "DenseNet_V3C": "densenet161_v3c_weight_decay",
    "DenseNet_V3D": "densenet161_v3d_higher_lr",
    "DenseNet_V3E": "densenet161_v3e_augmentations",
    "DenseNet_V3F": "densenet161_v3f_weighted_sampling",
}

OTHERS = {
    "EfficientNetV2S": "efficientnetv2_s_v1_independent",
    "ConvNeXtTiny": "convnext_tiny_v1_independent",
    "ResNet50": "resnet50_v1_independent",
    "SwinTiny": "swin_tiny_v1_independent",
}

ENSEMBLES = {
    "A_DenseD_ConvNeXt": [
        "DenseNet_V3D",
        "ConvNeXtTiny",
    ],
    "B_DenseE_Swin": [
        "DenseNet_V3E",
        "SwinTiny",
    ],
    "C_DenseC_ConvNeXt": [
        "DenseNet_V3C",
        "ConvNeXtTiny",
    ],
    "D_DenseD_ConvNeXt_Swin": [
        "DenseNet_V3D",
        "ConvNeXtTiny",
        "SwinTiny",
    ],
    "E_DenseE_ConvNeXt_Swin": [
        "DenseNet_V3E",
        "ConvNeXtTiny",
        "SwinTiny",
    ],
    "F_DenseC_Efficient_ConvNeXt": [
        "DenseNet_V3C",
        "EfficientNetV2S",
        "ConvNeXtTiny",
    ],
    "G_DenseD_Efficient_ConvNeXt_Swin": [
        "DenseNet_V3D",
        "EfficientNetV2S",
        "ConvNeXtTiny",
        "SwinTiny",
    ],
}

WEIGHTED = {
    "W1_DenseE_ConvNeXt_Swin": {
        "DenseNet_V3E": 0.40,
        "ConvNeXtTiny": 0.30,
        "SwinTiny": 0.30,
    },
    "W2_DenseD_ConvNeXt_Swin": {
        "DenseNet_V3D": 0.40,
        "ConvNeXtTiny": 0.30,
        "SwinTiny": 0.30,
    },
    "W3_DenseC_Efficient_ConvNeXt": {
        "DenseNet_V3C": 0.40,
        "EfficientNetV2S": 0.30,
        "ConvNeXtTiny": 0.30,
    },
}

THRESHOLD = 0.5


def metrics(y, p):

    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)

    pred = (p >= THRESHOLD).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y, pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": accuracy_score(y, pred),
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "precision": precision_score(
            y, pred, zero_division=0
        ),
        "f1": f1_score(
            y, pred, zero_division=0
        ),
        "sensitivity": recall_score(y, pred),
        "specificity": tn / (tn + fp),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def read_predictions(path, name, reference):

    if not path.is_file():
        raise FileNotFoundError(path)

    df = pd.read_csv(path, dtype=str)

    required = {
        "sha256",
        "class_id",
        "fracture_probability",
    }

    if not required.issubset(df.columns):
        raise RuntimeError(
            f"{name}: truksta prognoziu stulpeliu"
        )

    if len(df) != len(reference):
        raise RuntimeError(
            f"{name}: neteisingas VALID dydis"
        )

    df["sha256"] = (
        df["sha256"].str.strip().str.lower()
    )

    if df["sha256"].duplicated().any():
        raise RuntimeError(
            f"{name}: SHA256 dublikatai"
        )

    df = df.set_index("sha256")

    expected = reference.set_index("sha256")

    if set(df.index) != set(expected.index):
        raise RuntimeError(
            f"{name}: VALID SHA256 nesutampa"
        )

    df = df.reindex(expected.index)

    if not np.array_equal(
        df["class_id"].astype(int).to_numpy(),
        expected["class_id"].astype(int).to_numpy(),
    ):
        raise RuntimeError(
            f"{name}: neteisingos klasiu zymos"
        )

    probabilities = pd.to_numeric(
        df["fracture_probability"],
        errors="raise"
    ).to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise RuntimeError(
            f"{name}: NaN arba Inf"
        )

    if np.any(
        (probabilities < 0)
        | (probabilities > 1)
    ):
        raise RuntimeError(
            f"{name}: tikimybes uz [0,1]"
        )

    return probabilities


def main():

    print("=" * 90)
    print("ENSEMBLE V1 - 11 MODELIU VALID ANALIZE")
    print("=" * 90)

    if OUT.exists():
        raise RuntimeError(
            "Ensemble V1 rezultatai jau egzistuoja. "
            "Ju neperrasysime."
        )

    reference = pd.read_csv(
        VAL_CSV,
        dtype=str
    )

    reference["sha256"] = (
        reference["sha256"].str.strip().str.lower()
    )

    if len(reference) != 700:
        raise RuntimeError(
            "VALID turi buti 700 vaizdu"
        )

    if reference["sha256"].duplicated().any():
        raise RuntimeError(
            "VALID yra SHA256 dublikatu"
        )

    y = reference["class_id"].astype(int).to_numpy()

    if (y == 1).sum() != 340 or (y == 0).sum() != 360:
        raise RuntimeError(
            "Netiketas VALID klasiu balansas"
        )

    predictions = {}

    for name, folder in DENSE.items():

        path = (
            DENSE_ROOT
            / folder
            / "best_val_predictions.csv"
        )

        predictions[name] = read_predictions(
            path, name, reference
        )

    for name, folder in OTHERS.items():

        path = (
            OTHER_ROOT
            / folder
            / "best_val_predictions.csv"
        )

        predictions[name] = read_predictions(
            path, name, reference
        )

    if len(predictions) != 11:
        raise RuntimeError(
            "Neikelti visi 11 modeliu"
        )

    print("Modeliu:", len(predictions))
    print("VALID:", len(y))
    print("Prognoziu:", len(predictions) * len(y))
    print("TEST-212: NENAUDOJAMAS")

    single_results = []

    for name, p in predictions.items():

        result = {
            "model": name,
            **metrics(y, p),
        }

        single_results.append(result)

    single_df = pd.DataFrame(single_results)

    print("\n" + "=" * 90)
    print("PAVIENIU MODELIU REZULTATAI")
    print("=" * 90)

    print(
        single_df.sort_values(
            "roc_auc",
            ascending=False
        )[
            [
                "model",
                "roc_auc",
                "pr_auc",
                "f1",
                "sensitivity",
                "specificity",
                "fn",
                "fp",
            ]
        ].to_string(index=False)
    )

    # ====================================================
    # BENDRU KLAIDU ANALIZE
    # ====================================================

    pairwise = []

    for a, b in combinations(predictions, 2):

        pa = predictions[a] >= THRESHOLD
        pb = predictions[b] >= THRESHOLD

        wrong_a = pa != y
        wrong_b = pb != y

        fn_a = (y == 1) & (~pa)
        fn_b = (y == 1) & (~pb)

        pairwise.append({
            "model_a": a,
            "model_b": b,
            "both_wrong": int(
                (wrong_a & wrong_b).sum()
            ),
            "only_a_wrong": int(
                (wrong_a & ~wrong_b).sum()
            ),
            "only_b_wrong": int(
                (~wrong_a & wrong_b).sum()
            ),
            "both_missed_fractures": int(
                (fn_a & fn_b).sum()
            ),
            "fractures_missed_only_a": int(
                (fn_a & ~fn_b).sum()
            ),
            "fractures_missed_only_b": int(
                (~fn_a & fn_b).sum()
            ),
            "prediction_disagreement": int(
                (pa != pb).sum()
            ),
        })

    pairwise_df = pd.DataFrame(pairwise)

    # ====================================================
    # SOFT VOTING
    # ====================================================

    ensemble_results = []
    ensemble_predictions = {}

    for name, members in ENSEMBLES.items():

        combined = np.mean(
            [predictions[m] for m in members],
            axis=0
        )

        ensemble_predictions[name] = combined

        ensemble_results.append({
            "ensemble": name,
            "method": "soft_voting",
            "members": "|".join(members),
            **metrics(y, combined),
        })

    # ====================================================
    # WEIGHTED VOTING
    # ====================================================

    for name, weights in WEIGHTED.items():

        if not np.isclose(
            sum(weights.values()),
            1.0
        ):
            raise RuntimeError(
                f"{name}: svoriu suma nelygi 1"
            )

        combined = sum(
            predictions[model] * weight
            for model, weight in weights.items()
        )

        ensemble_predictions[name] = combined

        ensemble_results.append({
            "ensemble": name,
            "method": "weighted_voting",
            "members": json.dumps(weights),
            **metrics(y, combined),
        })

    ensemble_df = pd.DataFrame(ensemble_results)

    ensemble_df = ensemble_df.sort_values(
        ["roc_auc", "f1"],
        ascending=False
    )

    print("\n" + "=" * 90)
    print("ENSEMBLE REZULTATAI")
    print("=" * 90)

    print(
        ensemble_df[
            [
                "ensemble",
                "roc_auc",
                "pr_auc",
                "f1",
                "sensitivity",
                "specificity",
                "fn",
                "fp",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 90)
    print("MAZIAUSIAI BENDRU PRALEISTU LUZU POROS")
    print("=" * 90)

    print(
        pairwise_df.sort_values(
            [
                "both_missed_fractures",
                "prediction_disagreement",
            ],
            ascending=[True, False]
        ).head(15).to_string(index=False)
    )

    # ====================================================
    # OUTPUT
    # ====================================================

    OUT.mkdir(
        parents=True,
        exist_ok=False
    )

    single_df.to_csv(
        OUT / "single_model_metrics.csv",
        index=False
    )

    pairwise_df.to_csv(
        OUT / "pairwise_error_analysis.csv",
        index=False
    )

    ensemble_df.to_csv(
        OUT / "ensemble_metrics.csv",
        index=False
    )

    result_df = reference.copy()

    result_df["gt_fracture"] = y

    for name, p in predictions.items():

        result_df[f"prob_{name}"] = p

    for name, p in ensemble_predictions.items():

        result_df[f"prob_{name}"] = p

    result_df.to_csv(
        OUT / "all_model_and_ensemble_predictions.csv",
        index=False
    )

    config = {
        "experiment": "Ensemble V1",
        "validation_samples": 700,
        "positive": 340,
        "negative": 360,
        "models": list(predictions),
        "threshold": THRESHOLD,
        "ensembles": ENSEMBLES,
        "weighted_ensembles": WEIGHTED,
        "checkpoint_selection": "validation ROC-AUC",
        "evaluation_type": "development_validation",
        "test212_used": False,
    }

    with (
        OUT / "experiment_config.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            config,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\n" + "=" * 90)
    print("ENSEMBLE V1 ANALIZE BAIGTA")
    print("=" * 90)

    print("Rezultatu katalogas:", OUT)

    print("\nIssaugota:")
    print(" single_model_metrics.csv")
    print(" pairwise_error_analysis.csv")
    print(" ensemble_metrics.csv")
    print(" all_model_and_ensemble_predictions.csv")
    print(" experiment_config.json")

    print("\nTEST-212 nepanaudotas.")
    print("Ankstesni modeliai nepakeisti.")


if __name__ == "__main__":
    main()
