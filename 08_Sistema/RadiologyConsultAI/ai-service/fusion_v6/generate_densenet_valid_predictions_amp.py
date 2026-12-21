from pathlib import Path
import json
import random

import numpy as np
import pandas as pd

from PIL import Image

import torch
import torch.nn as nn

from torch.utils.data import Dataset, DataLoader
from torchvision.models import densenet161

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

from src.data import densenet_dataset


ROOT = Path(
    r"C:\Users\smols\Documents\Magistras_v2"
)

EXP = (
    ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
)

VAL_CSV = (
    EXP / "data/splits/densenet161_v2_final/val.csv"
)

MODEL_ROOT = EXP / "models/densenet161"

OUTPUT_ROOT = (
    EXP / "results/ensemble_v1/densenet_valid_predictions_amp"
)

MODELS = {
    "V2": "densenet161_v2_independent",
    "V3-A": "densenet161_v3a_lower_lr",
    "V3-B": "densenet161_v3b_384",
    "V3-C": "densenet161_v3c_weight_decay",
    "V3-D": "densenet161_v3d_higher_lr",
    "V3-E": "densenet161_v3e_augmentations",
    "V3-F": "densenet161_v3f_weighted_sampling",
}

SEED = 20261003


def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)

    torch.manual_seed(SEED)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


class ValidationDataset(Dataset):

    def __init__(self, dataframe, transform):

        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        path = Path(row["canonical_source_ref"])

        with Image.open(path) as im:
            image = im.convert("RGB")

        image = self.transform(image)

        label = int(row["class_id"])

        return (
            image,
            label,
            index
        )


def compute_metrics(y_true, probabilities):

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(
            accuracy_score(y_true, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y_true, predictions)
        ),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0
            )
        ),
        "sensitivity": float(
            recall_score(y_true, predictions)
        ),
        "specificity": float(
            tn / (tn + fp)
        ),
        "f1": float(
            f1_score(y_true, predictions)
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities
            )
        ),
        "pr_auc": float(
            average_precision_score(
                y_true,
                probabilities
            )
        ),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


@torch.inference_mode()
def predict(model, loader, device):

    model.eval()

    all_indices = []
    all_labels = []
    all_probs = []

    for images, labels, indices in loader:

        images = images.to(device)

        # Atkuriame originalia DenseNet161 VALID metodika.
        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=(device.type == "cuda"),
        ):
            logits = model(images).flatten()

        probs = (
            torch.sigmoid(logits)
            .cpu()
            .numpy()
        )

        all_indices.extend(
            indices.numpy().tolist()
        )

        all_labels.extend(
            labels.numpy().tolist()
        )

        all_probs.extend(
            probs.tolist()
        )

    return (
        np.asarray(all_indices),
        np.asarray(all_labels),
        np.asarray(all_probs)
    )


def main():

    print("=" * 90)
    print("DENSENET161 V2 / V3-A-F")
    print("ENSEMBLE V1 - VALID PROGNOZIU GENERAVIMAS")
    print("=" * 90)

    set_seed()

    if not VAL_CSV.is_file():
        raise FileNotFoundError(VAL_CSV)

    val_df = pd.read_csv(
        VAL_CSV,
        dtype=str
    )

    if len(val_df) != 700:
        raise RuntimeError(
            "Neteisingas VALID dydis"
        )

    if val_df["sha256"].duplicated().any():
        raise RuntimeError(
            "VALID SHA256 dublikatai"
        )

    if not val_df["class_id"].isin(
        ["0", "1"]
    ).all():
        raise RuntimeError(
            "Neteisingos VALID klases"
        )

    if int(
        (val_df["class_id"] == "1").sum()
    ) != 340:
        raise RuntimeError(
            "Netiketas VALID fracture kiekis"
        )

    for image_path in val_df["canonical_source_ref"]:

        if not Path(image_path).is_file():
            raise FileNotFoundError(image_path)

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

    print("VALID:", len(val_df))
    print("Fracture:", 340)
    print("No fracture:", 360)
    print("TEST-212: NENAUDOJAMAS")

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = []

    for name, folder in MODELS.items():

        print("\n" + "=" * 90)
        print("MODELIS:", name)
        print("=" * 90)

        checkpoint_path = (
            MODEL_ROOT /
            folder /
            "best_model.pt"
        )

        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                checkpoint_path
            )

        out_dir = OUTPUT_ROOT / folder

        prediction_path = (
            out_dir / "best_val_predictions.csv"
        )

        metrics_path = (
            out_dir / "best_val_metrics.json"
        )

        if prediction_path.exists() or metrics_path.exists():
            raise RuntimeError(
                "Rezultatai jau egzistuoja: "
                f"{out_dir}\n"
                "Ju neperrasysime."
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        image_size = int(
            checkpoint["image_size"]
        )

        print("Checkpoint epoch:", checkpoint["epoch"])
        print("Image size:", image_size)

        if image_size not in (320, 384):
            raise RuntimeError(
                "Netiketa image size"
            )

        densenet_dataset.IMAGE_SIZE = image_size

        val_transform = (
            densenet_dataset.get_eval_transform()
        )

        val_dataset = ValidationDataset(
            val_df,
            val_transform
        )

        batch_size = (
            4 if image_size == 384 else 8
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
        )

        model = densenet161(
            weights=None
        )

        in_features = (
            model.classifier.in_features
        )

        if in_features != 2208:
            raise RuntimeError(
                "Netiketa DenseNet161 struktura"
            )

        model.classifier = nn.Linear(
            in_features,
            1
        )

        model.load_state_dict(
            checkpoint["model_state_dict"],
            strict=True
        )

        model = model.to(device)

        indices, y_true, probabilities = predict(
            model,
            val_loader,
            device
        )

        if len(indices) != 700:
            raise RuntimeError(
                "Neteisingas prognoziu skaicius"
            )

        if not np.array_equal(
            indices,
            np.arange(700)
        ):
            raise RuntimeError(
                "VALID vaizdu tvarka neatitinka"
            )

        expected_labels = (
            val_df["class_id"]
            .astype(int)
            .to_numpy()
        )

        if not np.array_equal(
            y_true,
            expected_labels
        ):
            raise RuntimeError(
                "VALID klasiu neatitikimas"
            )

        if not np.isfinite(probabilities).all():
            raise RuntimeError(
                "Prognozese yra NaN / Inf"
            )

        metrics = compute_metrics(
            y_true,
            probabilities
        )

        print(
            "VALID ROC-AUC:",
            round(metrics["roc_auc"], 6)
        )

        print(
            "VALID PR-AUC:",
            round(metrics["pr_auc"], 6)
        )

        print(
            "VALID F1:",
            round(metrics["f1"], 6)
        )

        print(
            "Sensitivity:",
            round(metrics["sensitivity"], 6)
        )

        print(
            "Specificity:",
            round(metrics["specificity"], 6)
        )

        saved_metrics = checkpoint.get(
            "val_metrics", {}
        )

        print("\nCheckpoint val_metrics:")
        print(saved_metrics)

        if not isinstance(saved_metrics, dict):
            raise RuntimeError(
                "Checkpoint val_metrics nera dict"
            )

        expected_auc = saved_metrics.get(
            "roc_auc",
            saved_metrics.get("val_roc_auc")
        )

        if expected_auc is None:
            raise RuntimeError(
                "Checkpoint nepateikia ROC-AUC. "
                "Negalima patvirtinti prognoziu."
            )

        expected_auc = float(expected_auc)

        difference = abs(
            expected_auc - metrics["roc_auc"]
        )

        print(
            "\nCheckpoint ROC-AUC:",
            round(expected_auc, 6)
        )

        print(
            "Perskaiciuotas ROC-AUC:",
            round(metrics["roc_auc"], 6)
        )

        print(
            "Skirtumas:",
            round(difference, 8)
        )

        # Tikriname ne tik ROC-AUC, bet ir sprendimu
        # atitikima originaliam checkpoint.

        count_keys = ("tp", "tn", "fp", "fn")

        for key in count_keys:

            if key not in saved_metrics:
                raise RuntimeError(
                    f"Checkpoint truksta {key}"
                )

            if int(saved_metrics[key]) != int(metrics[key]):
                raise RuntimeError(
                    f"{key} neatitinka: "
                    f"checkpoint={saved_metrics[key]}, "
                    f"recomputed={metrics[key]}"
                )

        for key in (
            "accuracy",
            "f1",
            "sensitivity",
            "specificity",
        ):

            if key not in saved_metrics:
                raise RuntimeError(
                    f"Checkpoint truksta {key}"
                )

            metric_difference = abs(
                float(saved_metrics[key])
                - float(metrics[key])
            )

            if metric_difference > 1e-6:
                raise RuntimeError(
                    f"{key} neatitinka: "
                    f"skirtumas={metric_difference}"
                )

        # Nedideli AUC skirtumai leidziami, bet
        # tik jei dvejetaines metrikos sutampa.
        # Tai nera irodymas, kad preprocessing identiskas.

        if difference > 0.001:
            raise RuntimeError(
                "ROC-AUC skirtumas virsija 0.001. "
                "Butina patikrinti vertinimo metodika."
            )

        print(
            "Checkpoint confusion matrix: PATVIRTINTA"
        )

        print(
            "Accuracy/F1/Sensitivity/Specificity: PATVIRTINTA"
        )

        print(
            "ROC-AUC skirtumas priimtas kaip nedidelis, "
            "bet lieka uzfiksuotas."
        )

        out_dir.mkdir(
            parents=True,
            exist_ok=False
        )

        result_df = val_df.copy()

        result_df["gt_fracture"] = y_true

        result_df["fracture_probability"] = (
            probabilities
        )

        result_df["predicted_fracture"] = (
            probabilities >= 0.5
        ).astype(int)

        result_df.to_csv(
            prediction_path,
            index=False
        )

        with metrics_path.open(
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                {
                    "model_name": name,
                    "model_folder": folder,
                    "best_epoch": int(
                        checkpoint["epoch"]
                    ),
                    "image_size": image_size,
                    "checkpoint_roc_auc": expected_auc,
                    "recomputed_roc_auc": metrics["roc_auc"],
                    "roc_auc_difference": difference,
                    **metrics,
                },
                file,
                indent=2
            )

        summary.append({
            "model": name,
            "folder": folder,
            "epoch": int(checkpoint["epoch"]),
            "image_size": image_size,
            **metrics,
        })

        print("\nPROGNOZES ISSAUGOTOS:", prediction_path)

        del model
        del checkpoint

        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary_df = pd.DataFrame(summary)

    summary_path = (
        OUTPUT_ROOT / "all_densenet_valid_metrics.csv"
    )

    if summary_path.exists():
        raise RuntimeError(
            "Bendras rezultatu failas jau egzistuoja."
        )

    summary_df.to_csv(
        summary_path,
        index=False
    )

    print("\n" + "=" * 90)
    print("VISI DENSENET161 MODELIAI PATIKRINTI")
    print("=" * 90)

    print(
        summary_df[
            [
                "model",
                "epoch",
                "image_size",
                "accuracy",
                "f1",
                "sensitivity",
                "specificity",
                "roc_auc",
                "pr_auc",
            ]
        ].to_string(index=False)
    )

    print("\nBendras rezultatu failas:")
    print(summary_path)

    print("\nTEST-212 nepanaudotas.")
    print("Modeliu svoriai nepakeisti.")


if __name__ == "__main__":
    main()
