from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import densenet161


# ============================================================
# PROJECT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.densenet_dataset import (  # noqa: E402
    DATASET_ROOT,
    IMAGE_SIZE,
    ResizeWithPadding,
    get_eval_transform,
)


# ============================================================
# CONFIG
# ============================================================

RUN_NAME = "mura_humerus_baseline_v1"

MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "densenet161"
    / RUN_NAME
    / "best_model.pt"
)

THRESHOLD_JSON = (
    PROJECT_ROOT
    / "results"
    / "classification"
    / RUN_NAME
    / "threshold_selection"
    / "selected_threshold.json"
)

TEST_PREDICTIONS = (
    PROJECT_ROOT
    / "results"
    / "classification"
    / RUN_NAME
    / "internal_test"
    / "test_predictions.csv"
)

RESULT_DIR = (
    PROJECT_ROOT
    / "results"
    / "gradcam"
    / RUN_NAME
    / "internal_test"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "reports"
    / "figures"
    / "gradcam"
    / RUN_NAME
    / "internal_test"
)

DEFAULT_LAYER = "denseblock4"

LAYER_CHOICES = {
    "denseblock2": lambda model: model.features.denseblock2,
    "denseblock3": lambda model: model.features.denseblock3,
    "denseblock4": lambda model: model.features.denseblock4,
    "norm5": lambda model: model.features.norm5,
}

LAYER_COMPARISON_ORDER = [
    "denseblock2",
    "denseblock3",
    "denseblock4",
    "norm5",
]

DPI = 300


# ============================================================
# MODEL
# ============================================================

def build_model() -> nn.Module:
    model = densenet161(weights=None)

    in_features = model.classifier.in_features

    model.classifier = nn.Linear(
        in_features,
        1,
    )

    return model


def load_model(
    device: torch.device,
) -> tuple[nn.Module, dict]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=False,
    )

    model = build_model()

    if (
        isinstance(checkpoint, dict)
        and "model_state_dict" in checkpoint
    ):
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint

    if not isinstance(state_dict, dict):
        raise RuntimeError(
            "Checkpoint neturi tinkamo model_state_dict."
        )

    clean_state_dict = {}

    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]

        clean_state_dict[key] = value

    model.load_state_dict(
        clean_state_dict,
        strict=True,
    )

    model = model.to(device)
    model.eval()

    return model, checkpoint


# ============================================================
# GRAD-CAM
# ============================================================

class GradCAM:
    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
    ):
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.handle = target_layer.register_forward_hook(
            self._forward_hook
        )

    def _forward_hook(
        self,
        module,
        inputs,
        output,
    ):
        self.activations = output

        if output.requires_grad:
            output.register_hook(
                self._save_gradient
            )

    def _save_gradient(
        self,
        grad,
    ):
        self.gradients = grad

    def remove(self):
        self.handle.remove()

    def __call__(
        self,
        image_tensor: torch.Tensor,
        target_class: int = 1,
    ) -> tuple[np.ndarray, float]:
        self.activations = None
        self.gradients = None

        self.model.zero_grad(
            set_to_none=True
        )

        output = self.model(
            image_tensor
        )

        logit = output.reshape(-1)[0]

        # Binary classifier:
        # class 1 (Fracture) score = +logit
        # class 0 (No fracture) score = -logit
        score = (
            logit
            if target_class == 1
            else -logit
        )

        score.backward()

        if self.activations is None:
            raise RuntimeError(
                "Grad-CAM activations nebuvo užfiksuotos."
            )

        if self.gradients is None:
            raise RuntimeError(
                "Grad-CAM gradients nebuvo užfiksuoti."
            )

        activations = self.activations.detach()
        gradients = self.gradients.detach()

        weights = gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        cam = (
            weights * activations
        ).sum(
            dim=1,
            keepdim=True,
        )

        cam = F.relu(cam)

        cam = F.interpolate(
            cam,
            size=(
                IMAGE_SIZE,
                IMAGE_SIZE,
            ),
            mode="bilinear",
            align_corners=False,
        )

        cam = cam[0, 0]

        cam_min = cam.min()
        cam_max = cam.max()

        if float(
            cam_max - cam_min
        ) > 1e-12:
            cam = (
                cam - cam_min
            ) / (
                cam_max - cam_min
            )
        else:
            cam = torch.zeros_like(cam)

        probability = torch.sigmoid(
            logit.detach()
        ).item()

        return (
            cam.cpu().numpy(),
            float(probability),
        )


# ============================================================
# DATA / CASE SELECTION
# ============================================================

def load_threshold() -> float:
    if not THRESHOLD_JSON.exists():
        raise FileNotFoundError(
            THRESHOLD_JSON
        )

    with open(
        THRESHOLD_JSON,
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    if data.get("run_name") != RUN_NAME:
        raise RuntimeError(
            "Threshold priklauso kitam run."
        )

    return float(
        data["selected_threshold"]
    )


def load_predictions() -> pd.DataFrame:
    if not TEST_PREDICTIONS.exists():
        raise FileNotFoundError(
            TEST_PREDICTIONS
        )

    df = pd.read_csv(
        TEST_PREDICTIONS,
        keep_default_na=False,
    )

    required = {
        "patient_id",
        "sha256",
        "source_ref",
        "true_label",
        "probability_fracture",
        "locked_threshold",
        "prediction",
        "correct",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise RuntimeError(
            f"Trūksta stulpelių: {sorted(missing)}"
        )

    return df


def select_representative_cases(
    df: pd.DataFrame,
) -> pd.DataFrame:
    groups = {
        "TP": df[
            (df["true_label"] == 1)
            & (df["prediction"] == 1)
        ].sort_values(
            "probability_fracture",
            ascending=False,
        ),

        "TN": df[
            (df["true_label"] == 0)
            & (df["prediction"] == 0)
        ].sort_values(
            "probability_fracture",
            ascending=True,
        ),

        "FP": df[
            (df["true_label"] == 0)
            & (df["prediction"] == 1)
        ].sort_values(
            "probability_fracture",
            ascending=False,
        ),

        "FN": df[
            (df["true_label"] == 1)
            & (df["prediction"] == 0)
        ].sort_values(
            "probability_fracture",
            ascending=True,
        ),
    }

    rows = []

    for case_type, group in groups.items():
        if group.empty:
            print(
                f"WARNING: nėra {case_type} atvejų."
            )
            continue

        row = group.iloc[0].copy()
        row["case_type"] = case_type

        rows.append(row)

    if not rows:
        raise RuntimeError(
            "Nepavyko parinkti reprezentatyvių atvejų."
        )

    return pd.DataFrame(rows)


# ============================================================
# IMAGE PREPARATION
# ============================================================

def load_image_pair(
    source_ref: str,
) -> tuple[np.ndarray, torch.Tensor, Path]:
    source_ref = (
        str(source_ref)
        .replace("\\", "/")
    )

    image_path = (
        DATASET_ROOT
        / Path(source_ref)
    )

    if not image_path.exists():
        raise FileNotFoundError(
            image_path
        )

    with Image.open(
        image_path
    ) as image:
        image = image.convert("RGB")

        display_image = ResizeWithPadding(
            IMAGE_SIZE
        )(image)

        input_tensor = get_eval_transform()(
            image
        )

    display_array = (
        np.asarray(
            display_image
        ).astype(
            np.float32
        )
        / 255.0
    )

    input_tensor = input_tensor.unsqueeze(0)

    return (
        display_array,
        input_tensor,
        image_path,
    )


def make_heatmap_rgb(
    cam: np.ndarray,
) -> np.ndarray:
    cmap = plt.get_cmap()

    heatmap = cmap(
        np.clip(
            cam,
            0.0,
            1.0,
        )
    )[
        ...,
        :3
    ]

    return heatmap.astype(
        np.float32
    )


def make_overlay(
    image: np.ndarray,
    cam: np.ndarray,
    alpha: float = 0.42,
) -> np.ndarray:
    heatmap = make_heatmap_rgb(cam)

    overlay = (
        (1.0 - alpha)
        * image
        + alpha
        * heatmap
    )

    return np.clip(
        overlay,
        0.0,
        1.0,
    )


# ============================================================
# FIGURES
# ============================================================

def label_text(
    label: int,
) -> str:
    return (
        "Lūžis"
        if int(label) == 1
        else "Lūžio nėra"
    )


def save_case_figure(
    display_image: np.ndarray,
    cam: np.ndarray,
    overlay: np.ndarray,
    case_type: str,
    true_label: int,
    prediction: int,
    probability: float,
    threshold: float,
    patient_id: str,
    target_layer_name: str,
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(12.2, 4.6),
    )

    axes[0].imshow(
        display_image
    )
    axes[0].set_title(
        "Rentgenograma"
    )

    axes[1].imshow(
        cam,
        vmin=0.0,
        vmax=1.0,
    )
    axes[1].set_title(
        "Grad-CAM šilumos žemėlapis"
    )

    axes[2].imshow(
        overlay
    )
    axes[2].set_title(
        "Grad-CAM overlay"
    )

    for ax in axes:
        ax.axis("off")

    fig.suptitle(
        (
            f"{case_type} | {patient_id} | "
            f"tikra klasė: {label_text(true_label)} | "
            f"prognozė: {label_text(prediction)} | "
            f"P(lūžis)={probability:.3f} | "
            f"threshold={threshold:.3f}\n"
            f"Grad-CAM target: Lūžis | sluoksnis: {target_layer_name}"
        ),
        fontsize=10,
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.88)
    )

    fig.savefig(
        output_path,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)


def save_summary_figure(
    case_outputs: list[dict],
    output_path: Path,
    layer_name: str,
) -> None:
    if not case_outputs:
        return

    fig, axes = plt.subplots(
        1,
        len(case_outputs),
        figsize=(
            4.0 * len(case_outputs),
            4.7,
        ),
    )

    if len(case_outputs) == 1:
        axes = [axes]

    for ax, item in zip(
        axes,
        case_outputs,
    ):
        ax.imshow(
            item["overlay"]
        )

        ax.set_title(
            (
                f"{item['case_type']}\n"
                f"P(lūžis)={item['probability']:.3f}\n"
                f"Tikra: {label_text(item['true_label'])}\n"
                f"Prognozė: {label_text(item['prediction'])}"
            ),
            fontsize=9,
        )

        ax.axis("off")

    fig.suptitle(
        (
            "DenseNet161 Grad-CAM reprezentatyvūs vidinio TEST atvejai\n"
            f"Target: Lūžis | sluoksnis: {layer_name}"
        ),
        fontsize=11,
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.90)
    )

    fig.savefig(
        output_path,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)


def generate_layer_comparison_all_cases(
    model: nn.Module,
    device: torch.device,
    selected: pd.DataFrame,
    threshold: float,
) -> None:
    """
    Pagrindinis magistrinio sluoksnių palyginimas:
    eilutės = TP / TN / FP / FN,
    stulpeliai = originalas + denseblock2 + denseblock3 + denseblock4 + norm5.
    """

    case_order = [
        "TP",
        "TN",
        "FP",
        "FN",
    ]

    selected_map = {
        str(row["case_type"]): row
        for _, row in selected.iterrows()
    }

    available_cases = [
        case_type
        for case_type in case_order
        if case_type in selected_map
    ]

    columns = [
        "Originalas",
        *LAYER_COMPARISON_ORDER,
    ]

    fig, axes = plt.subplots(
        len(available_cases),
        len(columns),
        figsize=(
            3.25 * len(columns),
            3.25 * len(available_cases),
        ),
    )

    if len(available_cases) == 1:
        axes = np.expand_dims(
            axes,
            axis=0,
        )

    metadata_rows = []

    for row_index, case_type in enumerate(
        available_cases
    ):
        row = selected_map[
            case_type
        ]

        (
            display_image,
            input_tensor,
            image_path,
        ) = load_image_pair(
            row["source_ref"]
        )

        input_tensor = input_tensor.to(
            device
        )

        axes[
            row_index,
            0,
        ].imshow(
            display_image
        )

        axes[
            row_index,
            0,
        ].set_title(
            (
                f"{case_type}: originalas\n"
                f"P(lūžis)="
                f"{float(row['probability_fracture']):.3f}"
            )
        )

        axes[
            row_index,
            0,
        ].axis("off")

        for column_index, layer_name in enumerate(
            LAYER_COMPARISON_ORDER,
            start=1,
        ):
            target_layer = (
                LAYER_CHOICES[
                    layer_name
                ](
                    model
                )
            )

            gradcam = GradCAM(
                model,
                target_layer,
            )

            cam, probability = gradcam(
                input_tensor,
                target_class=1,
            )

            gradcam.remove()

            overlay = make_overlay(
                display_image,
                cam,
            )

            axes[
                row_index,
                column_index,
            ].imshow(
                overlay
            )

            axes[
                row_index,
                column_index,
            ].set_title(
                layer_name
            )

            axes[
                row_index,
                column_index,
            ].axis("off")

            metadata_rows.append(
                {
                    "case_type":
                        case_type,

                    "patient_id":
                        row["patient_id"],

                    "sha256":
                        row["sha256"],

                    "source_ref":
                        row["source_ref"],

                    "image_path":
                        str(image_path),

                    "true_label":
                        int(
                            row["true_label"]
                        ),

                    "prediction":
                        int(
                            row["prediction"]
                        ),

                    "layer":
                        layer_name,

                    "probability_fracture":
                        probability,

                    "locked_threshold":
                        threshold,

                    "target_class":
                        "Fracture",
                }
            )

    fig.suptitle(
        (
            "DenseNet161 Grad-CAM sluoksnių palyginimas\n"
            "denseblock2 vs denseblock3 vs denseblock4 vs norm5"
        ),
        fontsize=12,
    )

    fig.tight_layout(
        rect=(0, 0, 1, 0.95)
    )

    output_path = (
        FIGURE_DIR
        / "gradcam_layer_comparison_all_cases.png"
    )

    fig.savefig(
        output_path,
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(fig)

    metadata_df = pd.DataFrame(
        metadata_rows
    )

    metadata_csv = (
        RESULT_DIR
        / "gradcam_layer_comparison_all_cases.csv"
    )

    metadata_df.to_csv(
        metadata_csv,
        index=False,
        encoding="utf-8-sig",
    )

    print(output_path)
    print(metadata_csv)


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "DenseNet161 Grad-CAM "
            "reprezentatyviems internal TEST atvejams."
        )
    )

    parser.add_argument(
        "--layer",
        choices=sorted(
            LAYER_CHOICES
        ),
        default=DEFAULT_LAYER,
        help=(
            "Pagrindinis Grad-CAM sluoksnis "
            "TP/TN/FP/FN suvestinei. "
            "Default: denseblock4."
        ),
    )

    parser.add_argument(
        "--skip-layer-comparison",
        action="store_true",
        help=(
            "Negeneruoti keturių sluoksnių "
            "palyginimo."
        ),
    )

    args = parser.parse_args()

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    threshold = load_threshold()

    predictions = load_predictions()

    selected = select_representative_cases(
        predictions
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model, checkpoint = load_model(
        device
    )

    target_layer = (
        LAYER_CHOICES[
            args.layer
        ](
            model
        )
    )

    gradcam = GradCAM(
        model,
        target_layer,
    )

    print()
    print("=" * 110)
    print("DENSENET161 GRAD-CAM")
    print("=" * 110)
    print("Run:", RUN_NAME)
    print("Device:", device)

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(0),
        )

    print(
        "Checkpoint epoch:",
        checkpoint.get(
            "epoch",
            "unknown",
        )
        if isinstance(
            checkpoint,
            dict,
        )
        else "unknown",
    )

    print(
        "Locked threshold:",
        f"{threshold:.6f}",
    )

    print(
        "Primary target layer:",
        args.layer,
    )

    print(
        "Layer comparison:",
        " -> ".join(
            LAYER_COMPARISON_ORDER
        ),
    )

    print(
        "Grad-CAM target class:",
        "Fracture",
    )

    print()
    print(
        "REPRESENTATIVE CASES"
    )
    print("-" * 110)

    output_rows = []
    summary_items = []

    for _, row in selected.iterrows():
        (
            display_image,
            input_tensor,
            image_path,
        ) = load_image_pair(
            row["source_ref"]
        )

        input_tensor = input_tensor.to(
            device
        )

        cam, model_probability = gradcam(
            input_tensor,
            target_class=1,
        )

        overlay = make_overlay(
            display_image,
            cam,
        )

        case_type = str(
            row["case_type"]
        )

        patient_id = str(
            row["patient_id"]
        )

        sha_short = str(
            row["sha256"]
        )[:10]

        figure_name = (
            f"gradcam_{case_type}_"
            f"{patient_id}_"
            f"{sha_short}.png"
        )

        figure_path = (
            FIGURE_DIR
            / figure_name
        )

        save_case_figure(
            display_image=display_image,
            cam=cam,
            overlay=overlay,
            case_type=case_type,
            true_label=int(
                row["true_label"]
            ),
            prediction=int(
                row["prediction"]
            ),
            probability=model_probability,
            threshold=threshold,
            patient_id=patient_id,
            target_layer_name=args.layer,
            output_path=figure_path,
        )

        probability_delta = abs(
            model_probability
            - float(
                row[
                    "probability_fracture"
                ]
            )
        )

        output_rows.append(
            {
                "case_type":
                    case_type,

                "patient_id":
                    patient_id,

                "sha256":
                    row["sha256"],

                "source_ref":
                    row["source_ref"],

                "image_path":
                    str(image_path),

                "true_label":
                    int(
                        row["true_label"]
                    ),

                "prediction":
                    int(
                        row["prediction"]
                    ),

                "stored_probability_fracture":
                    float(
                        row[
                            "probability_fracture"
                        ]
                    ),

                "gradcam_run_probability_fracture":
                    model_probability,

                "probability_absolute_difference":
                    probability_delta,

                "locked_threshold":
                    threshold,

                "target_class":
                    "Fracture",

                "target_layer":
                    args.layer,

                "figure":
                    str(figure_path),
            }
        )

        summary_items.append(
            {
                "case_type":
                    case_type,

                "true_label":
                    int(
                        row["true_label"]
                    ),

                "prediction":
                    int(
                        row["prediction"]
                    ),

                "probability":
                    model_probability,

                "overlay":
                    overlay,
            }
        )

        print(
            f"{case_type:2s} | "
            f"{patient_id:15s} | "
            f"P(lūžis)={model_probability:.4f} | "
            f"figure={figure_name}"
        )

    gradcam.remove()

    output_df = pd.DataFrame(
        output_rows
    )

    output_csv = (
        RESULT_DIR
        / "gradcam_representative_cases.csv"
    )

    output_df.to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig",
    )

    summary_path = (
        FIGURE_DIR
        / "gradcam_representative_cases_summary.png"
    )

    save_summary_figure(
        summary_items,
        summary_path,
        args.layer,
    )

    if not args.skip_layer_comparison:
        generate_layer_comparison_all_cases(
            model=model,
            device=device,
            selected=selected,
            threshold=threshold,
        )

    max_probability_difference = (
        output_df[
            "probability_absolute_difference"
        ].max()
    )

    print()
    print("=" * 110)
    print("GRAD-CAM COMPLETE")
    print("=" * 110)
    print(
        "Cases:",
        len(output_df),
    )
    print(
        "Max probability difference vs stored TEST prediction:",
        f"{max_probability_difference:.10f}",
    )
    print(
        "Results CSV:",
        output_csv,
    )
    print(
        "Figures:",
        FIGURE_DIR,
    )
    print(
        "Primary layer:",
        args.layer,
    )
    print(
        "Compared layers:",
        ", ".join(
            LAYER_COMPARISON_ORDER
        ),
    )


if __name__ == "__main__":
    main()
