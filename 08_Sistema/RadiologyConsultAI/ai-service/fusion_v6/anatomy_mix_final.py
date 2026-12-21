from __future__ import annotations

import hashlib
import itertools
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image, ImageOps
from ultralytics import YOLO


EXP = Path(__file__).resolve().parent

FINAL_DIR = (
    EXP
    / "results/anatomy_mix_v1/final_component"
)

CONFIG_PATH = FINAL_DIR / "anatomy_mix_config.json"

A5 = "A5_V5_Original"
A6 = "A6_V5_Refined"
A7 = "A7_V5_Refined_V2"

MODEL_IDS = (A5, A6, A7)

ZONES = ("Distal", "Proximal", "Shaft")

CLASS_NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft",
}

METHODS = {
    "MIX_E": {
        "gate": "primary",
        "reliability": True,
        "confidence": False,
        "agreement": 0.0,
        "threshold": 0.50,
    },
    "MIX_B": {
        "gate": "solo",
        "reliability": True,
        "confidence": True,
        "agreement": 0.0,
        "threshold": 0.50,
    },
    "MIX_C": {
        "gate": "primary",
        "reliability": True,
        "confidence": True,
        "agreement": 0.0,
        "threshold": 0.50,
    },
    "MIX_A": {
        "gate": "none",
        "reliability": True,
        "confidence": True,
        "agreement": 0.25,
        "threshold": 0.45,
    },
    "EQUAL_WEIGHTS": {
        "gate": "primary",
        "reliability": False,
        "confidence": False,
        "agreement": 0.0,
        "threshold": 0.50,
    },
}

EPS = 1e-8


def sha256_file(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def read_image(image):

    if isinstance(image, (str, Path)):

        with Image.open(image) as source:

            rgb = ImageOps.exif_transpose(
                source
            ).convert("RGB")

        return np.asarray(rgb).copy()

    if isinstance(image, Image.Image):

        return np.asarray(
            ImageOps.exif_transpose(
                image
            ).convert("RGB")
        ).copy()

    array = np.asarray(image)

    if array.ndim == 2:

        array = np.repeat(
            array[:, :, None],
            3,
            axis=2
        )

    if array.ndim != 3 or array.shape[2] != 3:

        raise ValueError(
            "Expected RGB image or grayscale image."
        )

    if array.dtype != np.uint8:

        raise ValueError(
            "Image array must use uint8."
        )

    return np.ascontiguousarray(array)


def mask_iou(a, b):

    union = int((a | b).sum())

    if not union:

        return 0.0

    return float((a & b).sum() / union)


def zone_overlap(masks):

    count = masks.astype(np.uint8).sum(axis=0)

    union = int((count > 0).sum())

    overlap = int((count > 1).sum())

    return (
        float(overlap / union)
        if union else 0.0
    )


def build_zone_data(predictions, cls):

    masks = np.stack([
        predictions[model]["masks"][cls]
        for model in MODEL_IDS
    ]).astype(bool)

    confidence = np.asarray([
        predictions[model]["class_confidence"][cls]
        for model in MODEL_IDS
    ], dtype=np.float32)

    active = masks.reshape(
        len(MODEL_IDS), -1
    ).any(axis=1)

    indices = np.flatnonzero(active)

    matrix = np.zeros(
        (len(MODEL_IDS), len(MODEL_IDS)),
        dtype=np.float32
    )

    for i in indices:

        matrix[i, i] = 1.0

    pairs = []

    for i, j in itertools.combinations(indices, 2):

        score = mask_iou(
            masks[i],
            masks[j]
        )

        matrix[i, j] = score
        matrix[j, i] = score

        pairs.append(score)

    mean_agreement = np.zeros(
        len(MODEL_IDS),
        dtype=np.float32
    )

    if len(indices) == 1:

        mean_agreement[indices[0]] = 1.0

    elif len(indices) > 1:

        for i in indices:

            others = [
                j for j in indices
                if j != i
            ]

            mean_agreement[i] = (
                matrix[i, others].mean()
            )

    return {
        "masks": masks,
        "confidence": confidence,
        "active": active,
        "agreement_matrix": matrix,
        "mean_agreement": mean_agreement,
        "pairwise_agreement": (
            float(np.mean(pairs))
            if pairs else None
        ),
    }


def accept_zone(data, gate, rescue_confidence):

    active = data["active"]

    confidence = data["confidence"]

    indices = np.flatnonzero(active)

    count = len(indices)

    if count == 0:

        return False, "no_prediction"

    if gate == "none":

        return True, "gate_disabled"

    if gate == "primary":

        primary_index = MODEL_IDS.index(A7)

        if active[primary_index]:

            return True, "primary_detected"

    if count >= 2:

        return True, "multiple_models"

    score = float(
        confidence[indices[0]]
    )

    if score >= rescue_confidence:

        return True, "singleton_accepted"

    return False, "singleton_rejected"


def fuse_cached(
    predictions,
    reliability,
    method="MIX_E",
    rescue_confidence=0.35,
):

    method = method.upper()

    if method not in METHODS:

        raise ValueError(
            f"Unsupported method: {method}"
        )

    settings = METHODS[method]

    for model in MODEL_IDS:

        if model not in predictions:

            raise RuntimeError(
                f"Missing prediction: {model}"
            )

    sample = predictions[A7]["masks"]

    if sample.ndim != 3 or sample.shape[0] != 3:

        raise RuntimeError(
            "Expected masks of shape (3, H, W)."
        )

    for model in MODEL_IDS:

        if predictions[model]["masks"].shape != sample.shape:

            raise RuntimeError(
                "Prediction geometry mismatch."
            )

    result = np.zeros_like(
        sample,
        dtype=bool
    )

    vote_maps = np.zeros(
        sample.shape,
        dtype=np.float32
    )

    diagnostics = {}

    for cls, zone in enumerate(ZONES):

        data = build_zone_data(
            predictions,
            cls
        )

        active = data["active"]

        confidence = data["confidence"]

        accepted, reason = accept_zone(
            data,
            settings["gate"],
            rescue_confidence,
        )

        weights = np.ones(
            len(MODEL_IDS),
            dtype=np.float32
        )

        if settings["reliability"]:

            for i, model in enumerate(MODEL_IDS):

                weights[i] *= reliability[
                    model
                ][f"{zone}_iou"]

        if settings["confidence"]:

            weights *= confidence

        agreement_strength = settings["agreement"]

        weights *= (
            (1.0-agreement_strength)
            + agreement_strength
            * data["mean_agreement"]
        )

        weights[~active] = 0

        total = float(weights.sum())

        if accepted and total > EPS:

            votes = np.zeros(
                sample.shape[1:],
                dtype=np.float32
            )

            for mask, weight in zip(
                data["masks"],
                weights
            ):

                votes += mask * weight

            votes /= total

            vote_maps[cls] = votes

            result[cls] = (
                votes >= settings["threshold"]
            )

        diagnostics[zone] = {
            "accepted_by_gate": bool(accepted),
            "gate_reason": reason,
            "zone_present": bool(
                result[cls].any()
            ),
            "active_models": int(active.sum()),
            "support_fraction": float(
                active.mean()
            ),
            "primary_present": bool(
                active[MODEL_IDS.index(A7)]
            ),
            "pairwise_agreement":
                data["pairwise_agreement"],
            "model_confidence": {
                model: float(confidence[i])
                for i, model in enumerate(MODEL_IDS)
            },
            "model_present": {
                model: bool(active[i])
                for i, model in enumerate(MODEL_IDS)
            },
            "effective_weights": {
                model: (
                    float(weights[i]/total)
                    if total > EPS else 0.0
                )
                for i, model in enumerate(MODEL_IDS)
            },
            "mask_area_pixels": int(
                result[cls].sum()
            ),
        }

    union_mask = result.any(axis=0)

    return {
        "method": method,
        "masks": result,
        "union_mask": union_mask,
        "vote_maps": vote_maps,
        "zone_diagnostics": diagnostics,
        "anatomy_available": bool(
            union_mask.any()
        ),
        "zone_overlap": zone_overlap(result),
        "image_shape": list(sample.shape[1:]),
    }


class AnatomyMIX:

    def __init__(
        self,
        config_path=CONFIG_PATH,
        device=0,
        verify_hashes=True,
    ):

        self.config_path = Path(config_path)

        self.config = json.loads(
            self.config_path.read_text(
                encoding="utf-8"
            )
        )

        if self.config["status"] != "FROZEN":

            raise RuntimeError(
                "Anatomy MIX configuration is not frozen."
            )

        if self.config["methods"] != METHODS:

            raise RuntimeError(
                "Frozen method definitions changed."
            )

        if tuple(
            self.config["model_ids"]
        ) != MODEL_IDS:

            raise RuntimeError(
                "Model inventory changed."
            )

        if verify_hashes:

            if sha256_file(__file__) != (
                self.config["component_sha256"]
            ):

                raise RuntimeError(
                    "Final component source changed."
                )

        self.device = device

        self.reliability = (
            self.config["reliability_weights"]
        )

        self.models = {}

        for model_id in MODEL_IDS:

            info = self.config["models"][model_id]

            weights = (
                EXP / info["relative_weights_path"]
            ).resolve()

            if not weights.is_file():

                raise FileNotFoundError(weights)

            if verify_hashes:

                if sha256_file(weights) != info["sha256"]:

                    raise RuntimeError(
                        f"Model weights changed: {model_id}"
                    )

            model = YOLO(str(weights))

            names = {
                int(k): str(v)
                for k, v in model.names.items()
            }

            if names != CLASS_NAMES:

                raise RuntimeError(
                    f"Unexpected model classes: {names}"
                )

            self.models[model_id] = model

    def synchronize(self):

        if torch.cuda.is_available() and (
            self.device != "cpu"
        ):

            torch.cuda.synchronize()

    def predict_individual(self, image):

        rgb = read_image(image)

        height, width = rgb.shape[:2]

        settings = self.config["inference"]

        predictions = {}

        for model_id, model in self.models.items():

            self.synchronize()

            start = time.perf_counter()

            result = model.predict(
                source=cv2.cvtColor(
                    rgb,
                    cv2.COLOR_RGB2BGR
                ),
                imgsz=settings["imgsz"],
                conf=settings["confidence"],
                iou=settings["nms_iou"],
                retina_masks=True,
                augment=False,
                device=self.device,
                verbose=False,
                save=False,
            )[0]

            self.synchronize()

            elapsed_ms = (
                time.perf_counter()-start
            )*1000

            masks = np.zeros(
                (3, height, width),
                dtype=bool
            )

            confidence = np.zeros(
                3,
                dtype=np.float32
            )

            instances = np.zeros(
                3,
                dtype=np.int32
            )

            if result.masks is not None:

                predicted = (
                    result.masks.data
                    .detach()
                    .cpu()
                    .numpy()
                )

                classes = (
                    result.boxes.cls
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(int)
                )

                scores = (
                    result.boxes.conf
                    .detach()
                    .cpu()
                    .numpy()
                )

                if not (
                    len(predicted)
                    == len(classes)
                    == len(scores)
                ):

                    raise RuntimeError(
                        "Mask and box counts differ."
                    )

                for mask, cls, score in zip(
                    predicted,
                    classes,
                    scores
                ):

                    if cls not in CLASS_NAMES:

                        raise RuntimeError(
                            f"Unexpected class: {cls}"
                        )

                    if mask.shape != (
                        height, width
                    ):

                        raise RuntimeError(
                            "Unexpected mask geometry."
                        )

                    masks[cls] |= mask > 0.5

                    confidence[cls] = max(
                        confidence[cls],
                        float(score)
                    )

                    instances[cls] += 1

            predictions[model_id] = {
                "masks": masks,
                "class_confidence": confidence,
                "instances": instances,
                "elapsed_ms": elapsed_ms,
            }

        return predictions

    def fuse(
        self,
        predictions,
        method=None,
    ):

        selected = (
            method
            or self.config["primary_method"]
        )

        start = time.perf_counter()

        result = fuse_cached(
            predictions,
            self.reliability,
            selected,
            self.config["rescue_confidence"],
        )

        result["fusion_ms"] = (
            time.perf_counter()-start
        )*1000

        return result

    def predict(
        self,
        image,
        method=None,
        return_individual=False,
    ):

        start = time.perf_counter()

        predictions = self.predict_individual(
            image
        )

        result = self.fuse(
            predictions,
            method
        )

        result["inference_ms"] = sum(
            float(row["elapsed_ms"])
            for row in predictions.values()
        )

        result["total_ms"] = (
            time.perf_counter()-start
        )*1000

        if return_individual:

            result["individual_predictions"] = (
                predictions
            )

        return result


if __name__ == "__main__":

    print("Anatomy MIX final component")
    print("Configuration:", CONFIG_PATH)
    print("Supported methods:", list(METHODS))

