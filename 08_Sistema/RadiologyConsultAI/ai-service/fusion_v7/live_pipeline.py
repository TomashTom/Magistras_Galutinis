import threading
from contextlib import contextmanager
import time

import numpy as np
import pandas as pd
import torch

from pathlib import Path
from PIL import Image, ImageOps
from scipy.ndimage import distance_transform_edt

from fusion_v6_adapter import FusionV6Pipeline

from fusion_v6_final import (
    resolve_local,
    unpack_detection,
    detector_consensus,
    cam_detector_agreement,
    ZONES
)

from classifier_mix_final import ClassifierMIX
from anatomy_mix_final import AnatomyMIX
from detector_mix_deployment import DetectorMIX
from gradcam_mix_deployment import GradCAMMIX

from .decision import FrozenV7K5
from .feature_builder import build_features


CLS = [
    "V5_ConvNeXtTiny",
    "V5_EfficientNetV2S"
]

IND = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A"
]

MIX = [
    "MIX_FULL_HYBRID",
    "MIX_FULL_PRE",
    "MIX_FULL_RAW",
    "MIX_FULL_NO_ANATOMY",
    "MIX_FAST"
]

THRESHOLD = 0.30



@contextmanager
def classifier_precision():

    precision = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32

    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield

    finally:
        torch.set_float32_matmul_precision(precision)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


def oriented_input(path):
    with Image.open(path) as image:
        if image.getexif().get(274, 1) != 1:
            return ImageOps.exif_transpose(image).convert("RGB")
    return str(path)


def to_array(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, torch.Tensor):
        return json_safe(value.detach().cpu().numpy())
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return json_safe(value.item())
    return value


def extract_detections(payload):

    if "fused_predictions" in payload:
        payload = payload["fused_predictions"]

    boxes = np.asarray(
        json_safe(payload["boxes"]), dtype=float
    ).reshape(-1, 4)

    scores = np.asarray(
        json_safe(payload["scores"]), dtype=float
    ).reshape(-1)

    assert len(boxes) == len(scores)
    assert np.isfinite(boxes).all()
    assert np.isfinite(scores).all()
    assert ((boxes >= -1e-6) & (boxes <= 1 + 1e-6)).all()
    assert ((scores >= -1e-6) & (scores <= 1 + 1e-6)).all()
    assert (boxes[:, 2] > boxes[:, 0]).all()
    assert (boxes[:, 3] > boxes[:, 1]).all()

    return {
        "boxes": boxes.tolist(),
        "scores": scores.tolist(),
        "detection_count": len(boxes),
        "coordinate_frame": "NORMALIZED_XYXY"
    }


def extract_heatmap(payload):

    for key in ["heatmap", "final_heatmap", "fused_heatmap", "map", "cam"]:

        value = payload.get(key)

        if value is None:
            continue

        heat = to_array(value).astype(np.float32).squeeze()

        if heat.ndim != 2:
            continue

        assert np.isfinite(heat).all()
        assert heat.min() >= -1e-5
        assert heat.max() <= 1 + 1e-5

        return heat

    raise RuntimeError("CAM_A heatmap missing")


class FusionV7Pipeline:

    def __init__(self):

        assert torch.cuda.is_available(), "CUDA required"

        self.device = "cuda:0"
        self._lock = threading.Lock()
        self.decision = FrozenV7K5()

        # Verify the original frozen V6 deployment.
        self.base = FusionV6Pipeline()
        self.engine = self.base.engine

        cfg = self.engine.config["components"]["configurations"]

        expected = {
            "DETECTOR": "2baa965a7e7332602b21d0e4b62dbe0cc6c73d5276d9226ba98ebab34f91e03c",
            "ANATOMY": "86e90e503068c3e7f7e6e1f5b193e711a017bce37f2e9c30163f34fa0dff8a37",
            "GRADCAM": "ec8d77a881633ccca22b77ef47d11a7f0077b12b20049e3642faf06a4da0ed11"
        }

        for key, digest in expected.items():
            assert cfg[key]["sha256"] == digest, key

        try:

            print("Loading MIX_G classifiers...", flush=True)

            with classifier_precision():
                self.engine.classifier = ClassifierMIX(
                    method="MIX_G",
                    device=self.device,
                    verify_hashes=True
                )

            print(
                "Non-classifier GPU precision:",
                "matmul_tf32 =", torch.backends.cuda.matmul.allow_tf32,
                "| cudnn_tf32 =", torch.backends.cudnn.allow_tf32,
                flush=True
            )

            g = self.engine.classifier.methods["MIX_G"]

            assert g["models"] == CLS
            assert g["kind"] == "PAIR"
            assert g["calibration"] == "RAW"
            assert float(g["threshold"]) == 0.68

            print("Loading MIX_E anatomy...", flush=True)

            self.engine.anatomy = AnatomyMIX(
                config_path=resolve_local(
                    cfg["ANATOMY"]["path"],
                    cfg["ANATOMY"]["sha256"]
                ),
                device=0,
                verify_hashes=True
            )

            print("Loading detector models...", flush=True)

            self.engine.detector = DetectorMIX(
                method="MIX_FULL_HYBRID",
                config_path=resolve_local(
                    cfg["DETECTOR"]["path"],
                    cfg["DETECTOR"]["sha256"]
                ),
                device=self.device,
                verify_hashes=True
            )

            assert set(MIX) <= set(self.engine.detector.methods)

            print("Loading CAM_A...", flush=True)

            self.engine.gradcam = GradCAMMIX(
                config_path=resolve_local(
                    cfg["GRADCAM"]["path"],
                    cfg["GRADCAM"]["sha256"]
                ),
                device=self.device,
                verify_hashes=True
            )

        except Exception:
            self.engine.close()
            raise

        print("V7 components ready.", flush=True)


    def analyze(
        self,
        image_path,
        return_arrays=True,
        return_features=False
    ):

        with self._lock:
            return self._predict(
                image_path,
                return_arrays,
                return_features
            )


    def _predict(self, image_path, return_arrays, return_features):

        start = time.perf_counter()
        timings = {}

        path = Path(image_path)
        assert path.is_file(), path

        image = oriented_input(path)

        with Image.open(path) as original:
            width, height = ImageOps.exif_transpose(original).size

        t = time.perf_counter()

        with classifier_precision():
            with torch.inference_mode():
                classification = self.engine.classifier.predict(
                    image, method="MIX_G"
                )

        torch.cuda.synchronize()

        timings["classifier_ms"] = (time.perf_counter() - t) * 1000

        c1, c2 = [
            float(classification["individual_probabilities"][m])
            for m in CLS
        ]

        assert abs(
            (c1 + c2) / 2 - classification["fracture_probability"]
        ) < 1e-6

        t = time.perf_counter()

        anatomy_raw = self.engine.anatomy.predict(
            str(path),
            method="MIX_E",
            return_individual=False
        )

        torch.cuda.synchronize()

        timings["anatomy_ms"] = (time.perf_counter() - t) * 1000

        masks = np.asarray(anatomy_raw["masks"], dtype=bool)
        union = np.asarray(anatomy_raw["union_mask"], dtype=bool)
        votes = np.asarray(anatomy_raw["vote_maps"], dtype=np.float32)

        assert masks.shape == (3, height, width)
        assert union.shape == (height, width)
        assert votes.shape == masks.shape
        assert np.array_equal(union, masks.any(axis=0))
        assert np.isfinite(votes).all()

        anatomy = {
            "method": "MIX_E",
            "masks": masks,
            "union_mask": union,
            "vote_maps": votes,
            "zone_diagnostics": anatomy_raw.get("zone_diagnostics", {}),
            "zone_overlap": anatomy_raw.get("zone_overlap", {}),
            "anatomy_available": bool(union.any()),
            "image_shape": (height, width)
        }

        t = time.perf_counter()

        raw = self.engine.detector.predict_individual(image)

        if isinstance(raw, tuple):
            raw = raw[0]

        if "individual_predictions" in raw:
            raw = raw["individual_predictions"]
        elif "predictions" in raw:
            raw = raw["predictions"]

        assert set(IND) <= set(raw)

        individual = {
            model: extract_detections(raw[model])
            for model in IND
        }

        fused = {}

        for method in MIX:

            prediction = self.engine.detector.fuse_cached(
                raw,
                anatomy["image_shape"],
                method=method,
                anatomy_result=anatomy,
                return_individual=False,
                return_cluster_members=True
            )

            fused[method] = extract_detections(prediction)

        torch.cuda.synchronize()

        timings["detector_ms"] = (time.perf_counter() - t) * 1000

        detector = {
            "image_shape": (height, width),
            "individual": individual,
            "fused": fused
        }

        t = time.perf_counter()

        with torch.enable_grad():

            cam = self.engine.gradcam.predict_all_methods(
                image,
                methods=["CAM_A"],
                anatomy_result=anatomy,
                use_anatomy=True,
                return_individual=False
            )

        torch.cuda.synchronize()

        timings["gradcam_ms"] = (time.perf_counter() - t) * 1000

        payload = cam["methods"]["CAM_A"]
        points = json_safe(payload.get("points", []))
        heat = extract_heatmap(payload)

        t = time.perf_counter()

        features = build_features(
            c1, c2, detector, masks, union, points, heat
        )

        assert len(features) == 85

        scores, decisions = self.decision.predict_frame(
            pd.DataFrame([features])
        )

        score = float(scores[0])
        detected = bool(decisions[0])

        assert detected == (score >= THRESHOLD)

        # Original V6 Z08 localization, unchanged.
        boxes, box_scores = unpack_detection(
            fused["MIX_FULL_HYBRID"]
        )

        box = boxes[0] if len(boxes) else None

        distances = [
            distance_transform_edt(~mask) if mask.any() else None
            for mask in masks
        ]

        zone_functions = self.engine.zone_functions

        zone_features = zone_functions["zone_features"](
            box, masks, distances, union,
            {"CAM_A": points},
            {"CAM_A": heat}
        )

        zone, confidence, margin, zone_scores = (
            zone_functions["predict_zone"](
                zone_features, "Z08_FULL_EQUAL"
            )
        )

        result = {
            "version": "7.0",
            "pipeline": "FUSION_V7_K5",
            "diagnostic_method": "V7_K5_ABCD_HGB",
            "fractureDetected": detected,
            "fracture_probability": score,
            "diagnostic_score": score,
            "score_is_calibrated": False,
            "classification_threshold": THRESHOLD,
            "classification_margin": score - THRESHOLD,
            "classifier_method": "MIX_G",
            "classifier_control_score": (c1 + c2) / 2,
            "classifier_control_threshold": 0.68,
            "detector_method": "MIX_FULL_HYBRID",
            "localization_available": box is not None,
            "bbox": box.tolist() if box is not None else None,
            "bbox_coordinate_frame": "NORMALIZED_XYXY",
            "detection_confidence": (
                float(box_scores[0]) if len(box_scores) else None
            ),
            "detector_candidate_count": len(boxes),
            "anatomy_method": "MIX_E",
            "anatomy_available": bool(union.any()),
            "gradcam_method": "CAM_A",
            "gradcam_available": bool(points),
            "gradcam_points": points,
            "zone_method": "Z08_FULL_EQUAL",
            "detected_zone": zone if detected else None,
            "zone_evidence": zone,
            "zone_confidence": confidence,
            "zone_margin": margin,
            "zone_scores": {
                name: float(value)
                for name, value in zip(ZONES, zone_scores)
            },
            "model_disagreement": float(
                classification["model_disagreement"]
            ),
            "individual_classifier_probabilities": (
                classification["individual_probabilities"]
            ),
            "detector_consensus": detector_consensus(
                box, individual
            ),
            "gradcam_detector_agreement": cam_detector_agreement(
                points, box, heat
            ),
            "localization_evidence_status": (
                "FUSION_POSITIVE_EVIDENCE" if detected
                else "UNCONFIRMED_LOCALIZATION_EVIDENCE"
            ),
            "automatic_diagnostic_override": False,
            "classifier_hard_gate_applied": False,
            "feature_count": 84,
            "research_only": True,
            "clinical_validation_completed": False
        }

        timings["fusion_ms"] = (time.perf_counter() - t) * 1000
        timings["total_ms"] = (time.perf_counter() - start) * 1000

        result["fusion_ms"] = timings["fusion_ms"]
        result["timing"] = timings

        if return_arrays:
            result["arrays"] = {
                "anatomy_masks": masks,
                "anatomy_union": union,
                "gradcam_heatmap": heat
            }

        if return_features:
            result["features"] = features

        return result


    def close(self):
        with self._lock:
            self.engine.close()
