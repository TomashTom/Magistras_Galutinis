from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw, ImageOps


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

from src.xai.gradcam_densenet161 import (  # noqa: E402
    GradCAM,
    LAYER_CHOICES,
    load_model,
    make_overlay,
)


# ============================================================
# CONFIG
# ============================================================

RUN_NAME = "mura_humerus_baseline_v1"

SPLIT_DIR = (
    PROJECT_ROOT
    / "data"
    / "splits"
    / "densenet161_new_baseline"
)

SPLIT_FILES = {
    "validation": SPLIT_DIR / "val.csv",
    "internal_test": SPLIT_DIR / "test.csv",
    "secondary": SPLIT_DIR / "secondary_evaluation.csv",
}

EXPECTED_BBOX_COUNTS = {
    "validation": 35,
    "internal_test": 34,
    "secondary": 59,
}

THRESHOLD_JSON = (
    PROJECT_ROOT
    / "results"
    / "classification"
    / RUN_NAME
    / "threshold_selection"
    / "selected_threshold.json"
)

FINAL_HOLDOUT_CSV = (
    PROJECT_ROOT
    / "data"
    / "splits"
    / "locked_test_212"
    / "locked_test_212.csv"
)

BBOX_ROOT = (
    PROJECT_ROOT.parent
    / "data"
    / "master"
    / "annotations"
    / "fracture_bbox"
)

RESULT_ROOT = (
    PROJECT_ROOT
    / "results"
    / "gradcam"
    / RUN_NAME
    / "layer_selection_v2"
)

TABLE_DIR = (
    PROJECT_ROOT
    / "reports"
    / "tables"
    / "gradcam"
    / RUN_NAME
    / "layer_selection_v2"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "reports"
    / "figures"
    / "gradcam"
    / RUN_NAME
    / "layer_selection_v2"
)

LAYERS = [
    "denseblock2",
    "denseblock3",
    "denseblock4",
    "norm5",
]

# Svarbiausias metodologinis pakeitimas:
# sluoksnis pasirenkamas TIK pagal VALIDATION rinkinį.
#
# Pagrindinis kriterijus:
# ar stipriausias Grad-CAM taškas patenka į ranka pažymėtą lūžio bbox.
#
# Jei keli sluoksniai turi vienodą pointing accuracy:
# 1) energy enrichment
# 2) CAM energijos dalis bbox viduje
PRIMARY_SELECTION_METRIC = "pointing_accuracy"
SECONDARY_SELECTION_METRIC = "mean_energy_enrichment"
TERTIARY_SELECTION_METRIC = "mean_cam_energy_inside_bbox"

DPI = 300


# ============================================================
# I/O
# ============================================================

def load_locked_threshold() -> float:
    if not THRESHOLD_JSON.exists():
        raise FileNotFoundError(THRESHOLD_JSON)

    with open(
        THRESHOLD_JSON,
        "r",
        encoding="utf-8",
    ) as f:
        data = json.load(f)

    if data.get("run_name") != RUN_NAME:
        raise RuntimeError(
            "Threshold JSON priklauso kitam run."
        )

    return float(
        data["selected_threshold"]
    )


def load_split(
    split_name: str,
) -> pd.DataFrame:
    path = SPLIT_FILES[
        split_name
    ]

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_csv(
        path,
        keep_default_na=False,
    )

    required = {
        "canonical_source_ref",
        "class_label",
        "patient_id",
        "sha256",
    }

    missing = (
        required
        - set(df.columns)
    )

    if missing:
        raise RuntimeError(
            f"{path.name}: trūksta stulpelių "
            f"{sorted(missing)}"
        )

    if df["sha256"].duplicated().any():
        raise RuntimeError(
            f"{path.name}: yra SHA256 dublikatų."
        )

    return df


def build_bbox_index() -> dict[str, Path]:
    txt_files = sorted(
        BBOX_ROOT.rglob("*.txt")
    )

    index: dict[str, Path] = {}

    for path in txt_files:
        sha = path.stem

        if sha in index:
            raise RuntimeError(
                f"Dubliuotas bbox SHA: {sha}"
            )

        index[
            sha
        ] = path

    return index


def load_final_holdout_shas() -> set[str]:
    if not FINAL_HOLDOUT_CSV.exists():
        raise FileNotFoundError(
            FINAL_HOLDOUT_CSV
        )

    df = pd.read_csv(
        FINAL_HOLDOUT_CSV,
        keep_default_na=False,
    )

    if "sha256" not in df.columns:
        raise RuntimeError(
            "Final holdout CSV neturi sha256 stulpelio."
        )

    return set(
        df[
            "sha256"
        ]
        .astype(str)
    )


def get_bbox_subset(
    split_name: str,
    bbox_index: dict[str, Path],
    final_holdout_shas: set[str],
) -> pd.DataFrame:
    df = load_split(
        split_name
    ).copy()

    df[
        "sha256"
    ] = df[
        "sha256"
    ].astype(str)

    subset = df[
        df[
            "sha256"
        ].isin(
            bbox_index.keys()
        )
    ].copy()

    overlap = set(
        subset[
            "sha256"
        ]
    ) & final_holdout_shas

    if overlap:
        raise RuntimeError(
            f"{split_name}: rastas persidengimas su "
            f"galutiniu Mano_darbas holdout: "
            f"{len(overlap)} SHA."
        )

    invalid_labels = subset[
        subset[
            "class_label"
        ]
        != "Fracture"
    ]

    if not invalid_labels.empty:
        raise RuntimeError(
            f"{split_name}: tarp fracture bbox atvejų "
            f"rasta {len(invalid_labels)} eilučių, "
            f"kurių class_label != Fracture."
        )

    expected = EXPECTED_BBOX_COUNTS[
        split_name
    ]

    if len(subset) != expected:
        raise RuntimeError(
            f"{split_name}: tikėtasi {expected} bbox vaizdų, "
            f"rasta {len(subset)}."
        )

    subset[
        "bbox_label_path"
    ] = subset[
        "sha256"
    ].map(
        lambda sha: str(
            bbox_index[
                sha
            ]
        )
    )

    return subset.reset_index(
        drop=True
    )


# ============================================================
# BBOX GEOMETRY
# ============================================================

def read_yolo_boxes(
    label_path: Path,
) -> list[
    tuple[
        int,
        float,
        float,
        float,
        float,
    ]
]:
    text = label_path.read_text(
        encoding="utf-8",
        errors="ignore",
    ).strip()

    if not text:
        raise RuntimeError(
            f"Tuščias bbox failas: {label_path}"
        )

    boxes = []

    for line_number, line in enumerate(
        text.splitlines(),
        start=1,
    ):
        parts = line.strip().split()

        if len(parts) != 5:
            raise RuntimeError(
                f"{label_path}:{line_number}: "
                f"tikėtasi 5 reikšmių, "
                f"gauta {len(parts)}."
            )

        class_id = int(
            float(
                parts[0]
            )
        )

        xc, yc, bw, bh = map(
            float,
            parts[1:],
        )

        if not all(
            0.0 <= value <= 1.0
            for value in (
                xc,
                yc,
                bw,
                bh,
            )
        ):
            raise RuntimeError(
                f"Netinkamos YOLO bbox reikšmės: "
                f"{label_path}:{line_number}"
            )

        boxes.append(
            (
                class_id,
                xc,
                yc,
                bw,
                bh,
            )
        )

    return boxes


def get_padding_geometry(
    image: Image.Image,
) -> tuple[
    int,
    int,
    int,
    int,
    float,
    float,
]:
    contained = ImageOps.contain(
        image,
        (
            IMAGE_SIZE,
            IMAGE_SIZE,
        ),
        method=Image.Resampling.LANCZOS,
    )

    resized_width = contained.width
    resized_height = contained.height
    offset_x = round(
        (IMAGE_SIZE - resized_width) * 0.5
    )

    offset_y = round(
        (IMAGE_SIZE - resized_height) * 0.5
    )
    # offset_x = (
    #     IMAGE_SIZE
    #     - resized_width
    # ) // 2

    # offset_y = (
    #     IMAGE_SIZE
    #     - resized_height
    # ) // 2
    

    scale_x = (
        resized_width
        / image.width
    )

    scale_y = (
        resized_height
        / image.height
    )

    return (
        resized_width,
        resized_height,
        offset_x,
        offset_y,
        scale_x,
        scale_y,
    )


def yolo_box_to_padded_xyxy(
    box: tuple[
        int,
        float,
        float,
        float,
        float,
    ],
    original_width: int,
    original_height: int,
    offset_x: int,
    offset_y: int,
    scale_x: float,
    scale_y: float,
) -> tuple[
    float,
    float,
    float,
    float,
]:
    _, xc, yc, bw, bh = box

    x1_original = (
        xc - bw / 2.0
    ) * original_width

    y1_original = (
        yc - bh / 2.0
    ) * original_height

    x2_original = (
        xc + bw / 2.0
    ) * original_width

    y2_original = (
        yc + bh / 2.0
    ) * original_height

    x1 = (
        offset_x
        + x1_original * scale_x
    )

    y1 = (
        offset_y
        + y1_original * scale_y
    )

    x2 = (
        offset_x
        + x2_original * scale_x
    )

    y2 = (
        offset_y
        + y2_original * scale_y
    )

    return (
        float(
            np.clip(
                x1,
                0,
                IMAGE_SIZE,
            )
        ),
        float(
            np.clip(
                y1,
                0,
                IMAGE_SIZE,
            )
        ),
        float(
            np.clip(
                x2,
                0,
                IMAGE_SIZE,
            )
        ),
        float(
            np.clip(
                y2,
                0,
                IMAGE_SIZE,
            )
        ),
    )


def boxes_to_mask(
    boxes_xyxy: list[
        tuple[
            float,
            float,
            float,
            float,
        ]
    ],
) -> np.ndarray:
    mask = np.zeros(
        (
            IMAGE_SIZE,
            IMAGE_SIZE,
        ),
        dtype=bool,
    )

    for x1, y1, x2, y2 in boxes_xyxy:
        ix1 = max(
            0,
            int(
                np.floor(
                    x1
                )
            ),
        )

        iy1 = max(
            0,
            int(
                np.floor(
                    y1
                )
            ),
        )

        ix2 = min(
            IMAGE_SIZE,
            int(
                np.ceil(
                    x2
                )
            ),
        )

        iy2 = min(
            IMAGE_SIZE,
            int(
                np.ceil(
                    y2
                )
            ),
        )

        if (
            ix2 <= ix1
            or iy2 <= iy1
        ):
            continue

        mask[
            iy1:iy2,
            ix1:ix2,
        ] = True

    if not mask.any():
        raise RuntimeError(
            "Po bbox transformacijos gauta tuščia GT kaukė."
        )

    return mask


# ============================================================
# IMAGE PREPARATION
# ============================================================

def load_case(
    row: pd.Series,
    label_path: Path,
) -> dict:
    source_ref = (
        str(
            row[
                "canonical_source_ref"
            ]
        )
        .replace(
            "\\",
            "/",
        )
    )

    image_path = (
        DATASET_ROOT
        / Path(
            source_ref
        )
    )

    if not image_path.exists():
        raise FileNotFoundError(
            image_path
        )

    yolo_boxes = read_yolo_boxes(
        label_path
    )

    with Image.open(
        image_path
    ) as image:
        image = image.convert(
            "RGB"
        )

        original_width = image.width
        original_height = image.height

        (
            _,
            _,
            offset_x,
            offset_y,
            scale_x,
            scale_y,
        ) = get_padding_geometry(
            image
        )

        display_image = ResizeWithPadding(
            IMAGE_SIZE
        )(
            image
        )

        input_tensor = get_eval_transform()(
            image
        )

    boxes_xyxy = [
        yolo_box_to_padded_xyxy(
            box=box,
            original_width=original_width,
            original_height=original_height,
            offset_x=offset_x,
            offset_y=offset_y,
            scale_x=scale_x,
            scale_y=scale_y,
        )
        for box in yolo_boxes
    ]

    gt_mask = boxes_to_mask(
        boxes_xyxy
    )

    display_array = (
        np.asarray(
            display_image
        )
        .astype(
            np.float32
        )
        / 255.0
    )

    return {
        "image_path":
            image_path,

        "display_image":
            display_array,

        "input_tensor":
            input_tensor.unsqueeze(
                0
            ),

        "boxes_xyxy":
            boxes_xyxy,

        "gt_mask":
            gt_mask,

        "bbox_count":
            len(
                boxes_xyxy
            ),

        "bbox_area_fraction":
            float(
                gt_mask.mean()
            ),
    }


# ============================================================
# METRICS
# ============================================================

def calculate_localization_metrics(
    cam: np.ndarray,
    gt_mask: np.ndarray,
) -> dict:
    cam = np.asarray(
        cam,
        dtype=np.float64,
    )

    if cam.shape != gt_mask.shape:
        raise RuntimeError(
            f"CAM shape {cam.shape} != "
            f"GT mask {gt_mask.shape}"
        )

    total_energy = float(
        cam.sum()
    )

    bbox_area_fraction = float(
        gt_mask.mean()
    )

    inside_values = cam[
        gt_mask
    ]

    outside_values = cam[
        ~gt_mask
    ]

    if total_energy > 1e-12:
        energy_inside = float(
            inside_values.sum()
            / total_energy
        )
    else:
        energy_inside = 0.0

    if bbox_area_fraction > 1e-12:
        energy_enrichment = float(
            energy_inside
            / bbox_area_fraction
        )
    else:
        energy_enrichment = np.nan

    mean_inside = float(
        inside_values.mean()
    )

    mean_outside = float(
        outside_values.mean()
    )

    if mean_outside > 1e-12:
        inside_outside_ratio = float(
            mean_inside
            / mean_outside
        )
    elif mean_inside > 0:
        inside_outside_ratio = np.inf
    else:
        inside_outside_ratio = 0.0

    max_flat_index = int(
        np.argmax(
            cam
        )
    )

    max_y, max_x = np.unravel_index(
        max_flat_index,
        cam.shape,
    )

    pointing_hit = bool(
        gt_mask[
            max_y,
            max_x,
        ]
    )

    return {
        "pointing_hit":
            pointing_hit,

        "bbox_area_fraction":
            bbox_area_fraction,

        "cam_energy_inside_bbox":
            energy_inside,

        "energy_enrichment":
            energy_enrichment,

        "mean_cam_inside_bbox":
            mean_inside,

        "mean_cam_outside_bbox":
            mean_outside,

        "inside_outside_ratio":
            inside_outside_ratio,

        "cam_peak_x":
            int(
                max_x
            ),

        "cam_peak_y":
            int(
                max_y
            ),
    }


def summarize_layer_results(
    per_case_df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    for layer in LAYERS:
        subset = per_case_df[
            per_case_df[
                "layer"
            ]
            == layer
        ].copy()

        detected = subset[
            subset[
                "classification_prediction"
            ]
            == 1
        ]

        rows.append(
            {
                "layer":
                    layer,

                "n":
                    int(
                        len(
                            subset
                        )
                    ),

                "classifier_detected_fracture":
                    int(
                        (
                            subset[
                                "classification_prediction"
                            ]
                            == 1
                        ).sum()
                    ),

                "classifier_detection_rate":
                    float(
                        (
                            subset[
                                "classification_prediction"
                            ]
                            == 1
                        ).mean()
                    ),

                "pointing_hits":
                    int(
                        subset[
                            "pointing_hit"
                        ].sum()
                    ),

                "pointing_accuracy":
                    float(
                        subset[
                            "pointing_hit"
                        ].mean()
                    ),

                "pointing_accuracy_detected_only":
                    (
                        float(
                            detected[
                                "pointing_hit"
                            ].mean()
                        )
                        if len(
                            detected
                        )
                        > 0
                        else np.nan
                    ),

                "end_to_end_successes":
                    int(
                        (
                            (
                                subset[
                                    "classification_prediction"
                                ]
                                == 1
                            )
                            & (
                                subset[
                                    "pointing_hit"
                                ]
                            )
                        ).sum()
                    ),

                "end_to_end_success_rate":
                    float(
                        (
                            (
                                subset[
                                    "classification_prediction"
                                ]
                                == 1
                            )
                            & (
                                subset[
                                    "pointing_hit"
                                ]
                            )
                        ).mean()
                    ),

                "mean_cam_energy_inside_bbox":
                    float(
                        subset[
                            "cam_energy_inside_bbox"
                        ].mean()
                    ),

                "mean_energy_enrichment":
                    float(
                        subset[
                            "energy_enrichment"
                        ]
                        .replace(
                            [
                                np.inf,
                                -np.inf,
                            ],
                            np.nan,
                        )
                        .mean()
                    ),

                "mean_inside_outside_ratio":
                    float(
                        subset[
                            "inside_outside_ratio"
                        ]
                        .replace(
                            [
                                np.inf,
                                -np.inf,
                            ],
                            np.nan,
                        )
                        .mean()
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


def summarize_selected_layer_set(
    split_name: str,
    per_case_df: pd.DataFrame,
) -> dict:
    detected = per_case_df[
        per_case_df[
            "classification_prediction"
        ]
        == 1
    ]

    return {
        "evaluation_set":
            split_name,

        "n":
            int(
                len(
                    per_case_df
                )
            ),

        "classifier_detected_fracture":
            int(
                (
                    per_case_df[
                        "classification_prediction"
                    ]
                    == 1
                ).sum()
            ),

        "classifier_detection_rate":
            float(
                (
                    per_case_df[
                        "classification_prediction"
                    ]
                    == 1
                ).mean()
            ),

        "pointing_hits":
            int(
                per_case_df[
                    "pointing_hit"
                ].sum()
            ),

        "pointing_accuracy":
            float(
                per_case_df[
                    "pointing_hit"
                ].mean()
            ),

        "pointing_hits_detected_only":
            int(
                detected[
                    "pointing_hit"
                ].sum()
            ),

        "pointing_accuracy_detected_only":
            (
                float(
                    detected[
                        "pointing_hit"
                    ].mean()
                )
                if len(
                    detected
                )
                > 0
                else np.nan
            ),

        "end_to_end_successes":
            int(
                (
                    (
                        per_case_df[
                            "classification_prediction"
                        ]
                        == 1
                    )
                    & (
                        per_case_df[
                            "pointing_hit"
                        ]
                    )
                ).sum()
            ),

        "end_to_end_success_rate":
            float(
                (
                    (
                        per_case_df[
                            "classification_prediction"
                        ]
                        == 1
                    )
                    & (
                        per_case_df[
                            "pointing_hit"
                        ]
                    )
                ).mean()
            ),

        "mean_cam_energy_inside_bbox":
            float(
                per_case_df[
                    "cam_energy_inside_bbox"
                ].mean()
            ),

        "mean_energy_enrichment":
            float(
                per_case_df[
                    "energy_enrichment"
                ]
                .replace(
                    [
                        np.inf,
                        -np.inf,
                    ],
                    np.nan,
                )
                .mean()
            ),

        "mean_inside_outside_ratio":
            float(
                per_case_df[
                    "inside_outside_ratio"
                ]
                .replace(
                    [
                        np.inf,
                        -np.inf,
                    ],
                    np.nan,
                )
                .mean()
            ),
    }


# ============================================================
# EVALUATION
# ============================================================

def predict_fracture_probability(
    model: torch.nn.Module,
    input_tensor: torch.Tensor,
) -> float:
    with torch.no_grad():
        output = model(
            input_tensor
        )

        logit = output.reshape(
            -1
        )[0]

        probability = torch.sigmoid(
            logit
        ).item()

    return float(
        probability
    )


def evaluate_all_layers_on_validation(
    model: torch.nn.Module,
    device: torch.device,
    subset: pd.DataFrame,
    threshold: float,
) -> tuple[
    pd.DataFrame,
    dict[
        tuple[
            str,
            str,
        ],
        np.ndarray,
    ],
    dict[
        str,
        dict,
    ],
]:
    rows = []
    cam_cache = {}
    case_cache = {}

    print()
    print(
        "VALIDATION: sluoksnių pasirinkimas"
    )
    print(
        "-" * 118
    )

    for number, (_, row) in enumerate(
        subset.iterrows(),
        start=1,
    ):
        sha = str(
            row[
                "sha256"
            ]
        )

        label_path = Path(
            row[
                "bbox_label_path"
            ]
        )

        case = load_case(
            row,
            label_path,
        )

        case_cache[
            sha
        ] = case

        input_tensor = (
            case[
                "input_tensor"
            ]
            .to(
                device
            )
        )

        probability = (
            predict_fracture_probability(
                model,
                input_tensor,
            )
        )

        prediction = int(
            probability
            >= threshold
        )

        print(
            f"[{number:02d}/{len(subset):02d}] "
            f"{row['patient_id']} | "
            f"P(lūžis)={probability:.4f} | "
            f"{'lūžis aptiktas' if prediction == 1 else 'lūžis neaptiktas'}"
        )

        for layer in LAYERS:
            gradcam = GradCAM(
                model,
                LAYER_CHOICES[
                    layer
                ](
                    model
                ),
            )

            cam, gradcam_probability = gradcam(
                input_tensor,
                target_class=1,
            )

            gradcam.remove()

            if abs(
                gradcam_probability
                - probability
            ) > 0.005:
                raise RuntimeError(
                    f"{sha} / {layer}: "
                    f"Grad-CAM forward probability "
                    f"nesutampa su baziniu forward."
                )

            metrics = (
                calculate_localization_metrics(
                    cam,
                    case[
                        "gt_mask"
                    ],
                )
            )

            cam_cache[
                (
                    sha,
                    layer,
                )
            ] = cam

            rows.append(
                {
                    "evaluation_set":
                        "validation",

                    "patient_id":
                        row[
                            "patient_id"
                        ],

                    "sha256":
                        sha,

                    "source_ref":
                        row[
                            "canonical_source_ref"
                        ],

                    "bbox_label_path":
                        str(
                            label_path
                        ),

                    "bbox_count":
                        case[
                            "bbox_count"
                        ],

                    "true_label":
                        1,

                    "probability_fracture":
                        probability,

                    "classification_prediction":
                        prediction,

                    "classification_result":
                        (
                            "Teisingai aptiktas lūžis"
                            if prediction == 1
                            else "Lūžis neaptiktas"
                        ),

                    "locked_threshold":
                        threshold,

                    "layer":
                        layer,

                    **metrics,
                }
            )

    return (
        pd.DataFrame(
            rows
        ),
        cam_cache,
        case_cache,
    )


def evaluate_selected_layer(
    split_name: str,
    selected_layer: str,
    model: torch.nn.Module,
    device: torch.device,
    subset: pd.DataFrame,
    threshold: float,
) -> tuple[
    pd.DataFrame,
    dict[
        str,
        np.ndarray,
    ],
    dict[
        str,
        dict,
    ],
]:
    rows = []
    cam_cache = {}
    case_cache = {}

    print()
    print(
        f"{split_name.upper()}: "
        f"nepriklausomas pasirinkto sluoksnio "
        f"{selected_layer} vertinimas"
    )
    print(
        "-" * 118
    )

    for number, (_, row) in enumerate(
        subset.iterrows(),
        start=1,
    ):
        sha = str(
            row[
                "sha256"
            ]
        )

        label_path = Path(
            row[
                "bbox_label_path"
            ]
        )

        case = load_case(
            row,
            label_path,
        )

        case_cache[
            sha
        ] = case

        input_tensor = (
            case[
                "input_tensor"
            ]
            .to(
                device
            )
        )

        probability = (
            predict_fracture_probability(
                model,
                input_tensor,
            )
        )

        prediction = int(
            probability
            >= threshold
        )

        gradcam = GradCAM(
            model,
            LAYER_CHOICES[
                selected_layer
            ](
                model
            ),
        )

        cam, gradcam_probability = gradcam(
            input_tensor,
            target_class=1,
        )

        gradcam.remove()

        if abs(
            gradcam_probability
            - probability
        ) > 0.005:
            raise RuntimeError(
                f"{sha}: Grad-CAM probability "
                f"nesutampa su modelio probability."
            )

        metrics = (
            calculate_localization_metrics(
                cam,
                case[
                    "gt_mask"
                ],
            )
        )

        cam_cache[
            sha
        ] = cam

        rows.append(
            {
                "evaluation_set":
                    split_name,

                "patient_id":
                    row[
                        "patient_id"
                    ],

                "sha256":
                    sha,

                "source_ref":
                    row[
                        "canonical_source_ref"
                    ],

                "bbox_label_path":
                    str(
                        label_path
                    ),

                "bbox_count":
                    case[
                        "bbox_count"
                    ],

                "true_label":
                    1,

                "probability_fracture":
                    probability,

                "classification_prediction":
                    prediction,

                "classification_result":
                    (
                        "Teisingai aptiktas lūžis"
                        if prediction == 1
                        else "Lūžis neaptiktas"
                    ),

                "locked_threshold":
                    threshold,

                "layer":
                    selected_layer,

                **metrics,
            }
        )

        print(
            f"[{number:02d}/{len(subset):02d}] "
            f"{row['patient_id']} | "
            f"P(lūžis)={probability:.4f} | "
            f"{'lūžis aptiktas' if prediction == 1 else 'lūžis neaptiktas'} | "
            f"{'Grad-CAM maksimumas bbox viduje' if metrics['pointing_hit'] else 'Grad-CAM maksimumas už bbox'}"
        )

    return (
        pd.DataFrame(
            rows
        ),
        cam_cache,
        case_cache,
    )


# ============================================================
# LAYER SELECTION
# ============================================================

def select_layer(
    validation_summary: pd.DataFrame,
) -> pd.Series:
    ranked = (
        validation_summary
        .sort_values(
            [
                PRIMARY_SELECTION_METRIC,
                SECONDARY_SELECTION_METRIC,
                TERTIARY_SELECTION_METRIC,
            ],
            ascending=[
                False,
                False,
                False,
            ],
        )
        .reset_index(
            drop=True
        )
    )

    return ranked.iloc[
        0
    ]


# ============================================================
# FIGURES
# ============================================================

def draw_bbox(
    image_array: np.ndarray,
    boxes_xyxy: list[
        tuple[
            float,
            float,
            float,
            float,
        ]
    ],
) -> np.ndarray:
    image_uint8 = (
        np.clip(
            image_array,
            0.0,
            1.0,
        )
        * 255.0
    ).astype(
        np.uint8
    )

    image = Image.fromarray(
        image_uint8
    )

    draw = ImageDraw.Draw(
        image
    )

    for x1, y1, x2, y2 in boxes_xyxy:
        draw.rectangle(
            [
                x1,
                y1,
                x2,
                y2,
            ],
            outline="white",
            width=3,
        )

    return (
        np.asarray(
            image
        )
        .astype(
            np.float32
        )
        / 255.0
    )


def save_validation_selection_figures(
    summary_df: pd.DataFrame,
) -> None:
    # 1. Pagrindinis kriterijus
    plt.figure(
        figsize=(
            7.5,
            5.0,
        )
    )

    bars = plt.bar(
        summary_df[
            "layer"
        ],
        summary_df[
            "pointing_accuracy"
        ],
    )

    plt.ylim(
        0.0,
        1.05,
    )

    plt.xlabel(
        "Grad-CAM sluoksnis"
    )

    plt.ylabel(
        "Grad-CAM maksimumo patekimo į bbox dalis"
    )

    plt.title(
        "Grad-CAM sluoksnio pasirinkimas VALIDATION rinkinyje (n=26)"
    )

    plt.grid(
        axis="y",
        alpha=0.25,
    )

    for bar, value in zip(
        bars,
        summary_df[
            "pointing_accuracy"
        ],
    ):
        plt.text(
            bar.get_x()
            + bar.get_width()
            / 2,
            bar.get_height()
            + 0.02,
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / "validation_gradcam_pointing_accuracy_by_layer.png",
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close()

    # 2. Energijos praturtinimas
    plt.figure(
        figsize=(
            7.5,
            5.0,
        )
    )

    bars = plt.bar(
        summary_df[
            "layer"
        ],
        summary_df[
            "mean_energy_enrichment"
        ],
    )

    plt.axhline(
        1.0,
        linestyle="--",
        linewidth=1.2,
        label=(
            "1,0 = aktyvacija nėra labiau "
            "koncentruota nei pagal bbox plotą"
        ),
    )

    plt.xlabel(
        "Grad-CAM sluoksnis"
    )

    plt.ylabel(
        "Vidutinis Grad-CAM energijos praturtinimas"
    )

    plt.title(
        "Grad-CAM aktyvacijos koncentracija tikroje lūžio srityje"
    )

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.25,
    )

    for bar, value in zip(
        bars,
        summary_df[
            "mean_energy_enrichment"
        ],
    ):
        plt.text(
            bar.get_x()
            + bar.get_width()
            / 2,
            bar.get_height(),
            f"{value:.2f}×",
            ha="center",
            va="bottom",
        )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / "validation_gradcam_energy_enrichment_by_layer.png",
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close()


def save_independent_evaluation_figure(
    summary_df: pd.DataFrame,
    selected_layer: str,
) -> None:
    labels = [
        "Internal TEST",
        "Secondary",
    ]

    pointing = [
        float(
            summary_df.loc[
                summary_df[
                    "evaluation_set"
                ]
                == "internal_test",
                "pointing_accuracy",
            ].iloc[0]
        ),
        float(
            summary_df.loc[
                summary_df[
                    "evaluation_set"
                ]
                == "secondary",
                "pointing_accuracy",
            ].iloc[0]
        ),
    ]

    end_to_end = [
        float(
            summary_df.loc[
                summary_df[
                    "evaluation_set"
                ]
                == "internal_test",
                "end_to_end_success_rate",
            ].iloc[0]
        ),
        float(
            summary_df.loc[
                summary_df[
                    "evaluation_set"
                ]
                == "secondary",
                "end_to_end_success_rate",
            ].iloc[0]
        ),
    ]

    x = np.arange(
        len(
            labels
        )
    )

    width = 0.36

    plt.figure(
        figsize=(
            8.0,
            5.2,
        )
    )

    bars1 = plt.bar(
        x - width / 2,
        pointing,
        width,
        label=(
            "Grad-CAM maksimumas "
            "tikroje lūžio srityje"
        ),
    )

    bars2 = plt.bar(
        x + width / 2,
        end_to_end,
        width,
        label=(
            "Klasifikacija + lokalizacija "
            "teisinga"
        ),
    )

    plt.xticks(
        x,
        labels,
    )

    plt.ylim(
        0.0,
        1.05,
    )

    plt.ylabel(
        "Dalis"
    )

    plt.title(
        f"Pasirinkto Grad-CAM sluoksnio "
        f"nepriklausomas vertinimas: {selected_layer}"
    )

    plt.legend()

    plt.grid(
        axis="y",
        alpha=0.25,
    )

    for bars in (
        bars1,
        bars2,
    ):
        for bar in bars:
            value = bar.get_height()

            plt.text(
                bar.get_x()
                + bar.get_width()
                / 2,
                value
                + 0.02,
                f"{value:.3f}",
                ha="center",
                va="bottom",
            )

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR
        / "selected_gradcam_layer_independent_evaluation.png",
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close()


def save_representative_selected_layer_examples(
    split_name: str,
    selected_layer: str,
    per_case_df: pd.DataFrame,
    cam_cache: dict[
        str,
        np.ndarray,
    ],
    case_cache: dict[
        str,
        dict,
    ],
) -> None:
    hits = (
        per_case_df[
            per_case_df[
                "pointing_hit"
            ]
        ]
        .sort_values(
            "cam_energy_inside_bbox",
            ascending=False,
        )
    )

    misses = (
        per_case_df[
            ~per_case_df[
                "pointing_hit"
            ]
        ]
        .sort_values(
            "cam_energy_inside_bbox",
            ascending=False,
        )
    )

    rows = []

    if not hits.empty:
        rows.append(
            hits.iloc[
                0
            ]
        )

    if len(
        hits
    ) > 1:
        rows.append(
            hits.iloc[
                -1
            ]
        )

    if not misses.empty:
        rows.append(
            misses.iloc[
                0
            ]
        )

    if len(
        misses
    ) > 1:
        rows.append(
            misses.iloc[
                -1
            ]
        )

    if not rows:
        return

    fig, axes = plt.subplots(
        len(
            rows
        ),
        2,
        figsize=(
            7.4,
            3.6
            * len(
                rows
            ),
        ),
    )

    if len(
        rows
    ) == 1:
        axes = np.expand_dims(
            axes,
            axis=0,
        )

    for row_index, metric_row in enumerate(
        rows
    ):
        sha = str(
            metric_row[
                "sha256"
            ]
        )

        case = case_cache[
            sha
        ]

        cam = cam_cache[
            sha
        ]

        original_bbox = draw_bbox(
            case[
                "display_image"
            ],
            case[
                "boxes_xyxy"
            ],
        )

        overlay = make_overlay(
            case[
                "display_image"
            ],
            cam,
        )

        overlay_bbox = draw_bbox(
            overlay,
            case[
                "boxes_xyxy"
            ],
        )

        axes[
            row_index,
            0,
        ].imshow(
            original_bbox
        )

        axes[
            row_index,
            0,
        ].set_title(
            "Rentgenograma + tikra lūžio sritis"
        )

        axes[
            row_index,
            0,
        ].axis(
            "off"
        )

        localization_text = (
            "Grad-CAM maksimumas tikroje lūžio srityje"
            if bool(
                metric_row[
                    "pointing_hit"
                ]
            )
            else "Grad-CAM maksimumas už tikros lūžio srities"
        )

        classification_text = str(
            metric_row[
                "classification_result"
            ]
        )

        axes[
            row_index,
            1,
        ].imshow(
            overlay_bbox
        )

        axes[
            row_index,
            1,
        ].set_title(
            (
                f"{selected_layer}\n"
                f"{classification_text}\n"
                f"{localization_text}\n"
                f"P(lūžis)="
                f"{float(metric_row['probability_fracture']):.3f}"
            ),
            fontsize=9,
        )

        axes[
            row_index,
            1,
        ].axis(
            "off"
        )

    title_set = (
        "Internal TEST"
        if split_name
        == "internal_test"
        else "Secondary"
    )

    fig.suptitle(
        (
            f"{title_set}: pasirinkto Grad-CAM sluoksnio pavyzdžiai\n"
            f"Balta dėžutė – ranka pažymėta lūžio sritis"
        ),
        fontsize=12,
    )

    fig.tight_layout(
        rect=(
            0,
            0,
            1,
            0.95,
        )
    )

    fig.savefig(
        FIGURE_DIR
        / (
            f"{split_name}_"
            f"{selected_layer}_"
            f"representative_examples.png"
        ),
        dpi=DPI,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# ============================================================
# PRINTING
# ============================================================

def print_validation_summary(
    summary_df: pd.DataFrame,
) -> None:
    display = summary_df[
        [
            "layer",
            "n",
            "pointing_hits",
            "pointing_accuracy",
            "mean_cam_energy_inside_bbox",
            "mean_energy_enrichment",
            "mean_inside_outside_ratio",
        ]
    ].copy()

    for column in [
        "pointing_accuracy",
        "mean_cam_energy_inside_bbox",
        "mean_energy_enrichment",
        "mean_inside_outside_ratio",
    ]:
        display[
            column
        ] = display[
            column
        ].map(
            lambda x: (
                f"{x:.4f}"
                if pd.notna(
                    x
                )
                else "NaN"
            )
        )

    print(
        display.to_string(
            index=False
        )
    )


def print_independent_summary(
    summary_df: pd.DataFrame,
) -> None:
    display = summary_df[
        [
            "evaluation_set",
            "n",
            "classifier_detected_fracture",
            "classifier_detection_rate",
            "pointing_hits",
            "pointing_accuracy",
            "pointing_accuracy_detected_only",
            "end_to_end_successes",
            "end_to_end_success_rate",
            "mean_cam_energy_inside_bbox",
            "mean_energy_enrichment",
        ]
    ].copy()

    for column in [
        "classifier_detection_rate",
        "pointing_accuracy",
        "pointing_accuracy_detected_only",
        "end_to_end_success_rate",
        "mean_cam_energy_inside_bbox",
        "mean_energy_enrichment",
    ]:
        display[
            column
        ] = display[
            column
        ].map(
            lambda x: (
                f"{x:.4f}"
                if pd.notna(
                    x
                )
                else "NaN"
            )
        )

    print(
        display.to_string(
            index=False
        )
    )


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    RESULT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    TABLE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    threshold = load_locked_threshold()

    bbox_index = build_bbox_index()

    final_holdout_shas = (
        load_final_holdout_shas()
    )

    validation_bbox = get_bbox_subset(
        "validation",
        bbox_index,
        final_holdout_shas,
    )

    test_bbox = get_bbox_subset(
        "internal_test",
        bbox_index,
        final_holdout_shas,
    )

    secondary_bbox = get_bbox_subset(
        "secondary",
        bbox_index,
        final_holdout_shas,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    model, checkpoint = load_model(
        device
    )

    print()
    print(
        "=" * 118
    )
    print(
        "GRAD-CAM SLUOKSNIO PARINKIMAS IR NEPRIKLAUSOMAS LOKALIZACIJOS VERTINIMAS"
    )
    print(
        "=" * 118
    )
    print(
        "Run:",
        RUN_NAME,
    )
    print(
        "Device:",
        device,
    )

    if device.type == "cuda":
        print(
            "GPU:",
            torch.cuda.get_device_name(
                0
            ),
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
    print()
    print(
        "Manual bbox visame MASTER:",
        len(
            bbox_index
        ),
    )
    print(
        "VALIDATION bbox sluoksnio parinkimui:",
        len(
            validation_bbox
        ),
    )
    print(
        "Internal TEST bbox nepriklausomam patikrinimui:",
        len(
            test_bbox
        ),
    )
    print(
        "SECONDARY bbox papildomam patikrinimui:",
        len(
            secondary_bbox
        ),
    )
    print(
        "Galutinis Mano_darbas holdout šiame etape:",
        "NELIEČIAMAS",
    )
    print()
    print(
        "Sluoksnio pasirinkimo kriterijai:"
    )
    print(
        "1. Pointing accuracy"
    )
    print(
        "2. Mean energy enrichment"
    )
    print(
        "3. Mean CAM energy inside bbox"
    )

    # --------------------------------------------------------
    # 1. VALIDATION – visų 4 sluoksnių palyginimas
    # --------------------------------------------------------

    (
        validation_per_case,
        validation_cam_cache,
        validation_case_cache,
    ) = evaluate_all_layers_on_validation(
        model=model,
        device=device,
        subset=validation_bbox,
        threshold=threshold,
    )

    validation_per_case_path = (
        RESULT_ROOT
        / "validation_all_layers_per_case.csv"
    )

    validation_per_case.to_csv(
        validation_per_case_path,
        index=False,
        encoding="utf-8-sig",
    )

    validation_summary = (
        summarize_layer_results(
            validation_per_case
        )
    )

    validation_summary_path = (
        TABLE_DIR
        / "gradcam_layer_selection_validation.csv"
    )

    validation_summary.to_csv(
        validation_summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    selected_row = select_layer(
        validation_summary
    )

    selected_layer = str(
        selected_row[
            "layer"
        ]
    )

    # --------------------------------------------------------
    # 2. INTERNAL TEST – tik pasirinktas sluoksnis
    # --------------------------------------------------------

    (
        test_per_case,
        test_cam_cache,
        test_case_cache,
    ) = evaluate_selected_layer(
        split_name="internal_test",
        selected_layer=selected_layer,
        model=model,
        device=device,
        subset=test_bbox,
        threshold=threshold,
    )

    test_per_case_path = (
        RESULT_ROOT
        / "internal_test_selected_layer_per_case.csv"
    )

    test_per_case.to_csv(
        test_per_case_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 3. SECONDARY – tik pasirinktas sluoksnis
    # --------------------------------------------------------

    (
        secondary_per_case,
        secondary_cam_cache,
        secondary_case_cache,
    ) = evaluate_selected_layer(
        split_name="secondary",
        selected_layer=selected_layer,
        model=model,
        device=device,
        subset=secondary_bbox,
        threshold=threshold,
    )

    secondary_per_case_path = (
        RESULT_ROOT
        / "secondary_selected_layer_per_case.csv"
    )

    secondary_per_case.to_csv(
        secondary_per_case_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 4. Nepriklausomo vertinimo santrauka
    # --------------------------------------------------------

    independent_summary = pd.DataFrame(
        [
            summarize_selected_layer_set(
                "internal_test",
                test_per_case,
            ),
            summarize_selected_layer_set(
                "secondary",
                secondary_per_case,
            ),
        ]
    )

    independent_summary.insert(
        1,
        "selected_layer",
        selected_layer,
    )

    independent_summary_path = (
        TABLE_DIR
        / "gradcam_selected_layer_independent_evaluation.csv"
    )

    independent_summary.to_csv(
        independent_summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # 5. Selection JSON
    # --------------------------------------------------------

    selection = {
        "run_name":
            RUN_NAME,

        "selection_set":
            "validation",

        "selection_set_bbox_images":
            int(
                len(
                    validation_bbox
                )
            ),

        "internal_test_bbox_images":
            int(
                len(
                    test_bbox
                )
            ),

        "secondary_bbox_images":
            int(
                len(
                    secondary_bbox
                )
            ),

        "compared_layers":
            LAYERS,

        "primary_selection_metric":
            PRIMARY_SELECTION_METRIC,

        "secondary_selection_metric":
            SECONDARY_SELECTION_METRIC,

        "tertiary_selection_metric":
            TERTIARY_SELECTION_METRIC,

        "selected_layer":
            selected_layer,

        "validation_pointing_hits":
            int(
                selected_row[
                    "pointing_hits"
                ]
            ),

        "validation_pointing_accuracy":
            float(
                selected_row[
                    "pointing_accuracy"
                ]
            ),

        "validation_mean_energy_enrichment":
            float(
                selected_row[
                    "mean_energy_enrichment"
                ]
            ),

        "validation_mean_cam_energy_inside_bbox":
            float(
                selected_row[
                    "mean_cam_energy_inside_bbox"
                ]
            ),

        "locked_classification_threshold":
            threshold,

        "final_holdout_used":
            False,

        "method_note":
            (
                "Grad-CAM layer selected only on validation bbox cases. "
                "Internal TEST and SECONDARY are used only after layer selection."
            ),
    }

    selection_path = (
        RESULT_ROOT
        / "selected_gradcam_layer.json"
    )

    with open(
        selection_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            selection,
            f,
            indent=4,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # 6. Figures
    # --------------------------------------------------------

    save_validation_selection_figures(
        validation_summary
    )

    save_independent_evaluation_figure(
        independent_summary,
        selected_layer,
    )

    save_representative_selected_layer_examples(
        split_name="internal_test",
        selected_layer=selected_layer,
        per_case_df=test_per_case,
        cam_cache=test_cam_cache,
        case_cache=test_case_cache,
    )

    save_representative_selected_layer_examples(
        split_name="secondary",
        selected_layer=selected_layer,
        per_case_df=secondary_per_case,
        cam_cache=secondary_cam_cache,
        case_cache=secondary_case_cache,
    )

    # --------------------------------------------------------
    # 7. Terminal summary
    # --------------------------------------------------------

    print()
    print(
        "=" * 118
    )
    print(
        "VALIDATION – SLUOKSNIŲ PALYGINIMO REZULTATAI"
    )
    print(
        "=" * 118
    )

    print_validation_summary(
        validation_summary
    )

    print()
    print(
        "=" * 118
    )
    print(
        "PASIRINKTAS GRAD-CAM SLUOKSNIS"
    )
    print(
        "=" * 118
    )
    print(
        "Layer:",
        selected_layer,
    )
    print(
        "Validation pointing hits:",
        (
            f"{int(selected_row['pointing_hits'])}"
            f"/{int(selected_row['n'])}"
        ),
    )
    print(
        "Validation pointing accuracy:",
        f"{float(selected_row['pointing_accuracy']):.4f}",
    )
    print(
        "Validation mean energy enrichment:",
        f"{float(selected_row['mean_energy_enrichment']):.4f}",
    )

    print()
    print(
        "=" * 118
    )
    print(
        "NEPRIKLAUSOMAS PASIRINKTO SLUOKSNIO VERTINIMAS"
    )
    print(
        "=" * 118
    )

    print_independent_summary(
        independent_summary
    )

    print()
    print(
        "=" * 118
    )
    print(
        "FILES"
    )
    print(
        "=" * 118
    )
    print(
        "Validation per-case:",
        validation_per_case_path,
    )
    print(
        "Validation layer table:",
        validation_summary_path,
    )
    print(
        "Selection JSON:",
        selection_path,
    )
    print(
        "Internal TEST per-case:",
        test_per_case_path,
    )
    print(
        "SECONDARY per-case:",
        secondary_per_case_path,
    )
    print(
        "Independent summary:",
        independent_summary_path,
    )
    print(
        "Figures:",
        FIGURE_DIR,
    )

    print()
    print(
        "=" * 118
    )
    print(
        "GRAD-CAM LAYER SELECTION V2 COMPLETE"
    )
    print(
        "=" * 118
    )


if __name__ == "__main__":
    main()
