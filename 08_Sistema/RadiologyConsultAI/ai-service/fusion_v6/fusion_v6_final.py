import ast
import gc
import json
import hashlib
import time
from pathlib import Path
from deployment_paths import resolve_local

import numpy as np
import pandas as pd
import torch

from PIL import Image
from scipy.ndimage import distance_transform_edt

EXP = Path(__file__).resolve().parent

FINAL = EXP / "results/fusion_v6/final_component"

CONFIG_PATH = FINAL / "fusion_v6_config.json"

ZONES = ["Distal", "Proximal", "Shaft"]

INDIVIDUAL = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A"
]


# ==================================================
# Utilities.
# ==================================================

def read_json(path):

    return json.loads(
        resolve_local(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def verify_entry(item):

    path = resolve_local(item["path"], item["sha256"])

    if sha256_file(path) != item["sha256"]:

        raise RuntimeError(
            f"Integrity verification failed: {path}"
        )

    return path


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (tuple, list)):

        return [
            json_safe(v) for v in value
        ]

    if isinstance(value, np.ndarray):

        return json_safe(value.tolist())

    if isinstance(value, np.generic):

        return json_safe(value.item())

    if isinstance(value, torch.Tensor):

        return json_safe(
            value.detach().cpu().numpy()
        )

    if isinstance(value, Path):

        return str(value)

    if isinstance(value, float):

        return (
            value if np.isfinite(value)
            else None
        )

    return value


# ==================================================
# Reuse original zone implementation.
#
# Extract only mathematical functions.
# Historical main programs are not executed.
# ==================================================

def load_zone_functions(config):

    feature_path = (
        EXP / "build_final_zone_fusion_features.py"
    )

    evaluation_path = (
        EXP / "evaluate_final_fusion_v6_zones.py"
    )

    feature_functions = {

        "point_in_mask",
        "bbox_pixels",
        "geometry_features",
        "map_features",
        "zone_features"
    }

    decision_functions = {

        "normalize",
        "score_columns",
        "evidence_vector",
        "predict_zone"
    }

    # The standard pipeline requires only CAM_A.

    namespace = {

        "np": np,

        "Image": Image,

        "ZONES": ZONES,

        "UNCERTAIN": "Uncertain",

        "CAM_METHODS": ["CAM_A"],

        "MAP_METHODS": ["CAM_A"],

        "METHODS": {

            "Z08_FULL_EQUAL":

                config["zone_fusion"]["definition"]
        }
    }

    for path, required in [

        (feature_path, feature_functions),

        (evaluation_path, decision_functions)

    ]:

        source = path.read_text(
            encoding="utf-8-sig"
        )

        tree = ast.parse(source)

        nodes = [

            node

            for node in tree.body

            if isinstance(node, ast.FunctionDef)

            and node.name in required
        ]

        actual = {
            node.name for node in nodes
        }

        if actual != required:

            raise RuntimeError(

                f"Missing zone functions: "

                f"{required-actual}"
            )

        exec(

            compile(

                ast.Module(
                    body=nodes,
                    type_ignores=[]
                ),

                str(path),

                "exec"
            ),

            namespace
        )

    return namespace


# ==================================================
# Detector helper functions.
# ==================================================

def bbox_iou_against(box, boxes):

    boxes = np.asarray(
        boxes,
        dtype=np.float64
    ).reshape(-1,4)

    if not len(boxes):

        return np.empty(
            0, dtype=np.float64
        )

    box = np.asarray(
        box,
        dtype=np.float64
    )

    left = np.maximum(
        box[:2],
        boxes[:, :2]
    )

    right = np.minimum(
        box[2:],
        boxes[:, 2:]
    )

    intersection = np.maximum(

        right-left, 0.0

    ).prod(axis=1)

    area_a = np.prod(
        box[2:]-box[:2]
    )

    area_b = (

        boxes[:,2:]
        - boxes[:,:2]

    ).prod(axis=1)

    union = area_a+area_b-intersection

    return np.divide(

        intersection,

        union,

        out=np.zeros_like(intersection),

        where=union > 0
    )


def unpack_detection(payload):

    boxes = np.asarray(

        payload.get("boxes", []),

        dtype=np.float64

    ).reshape(-1,4)

    scores = np.asarray(

        payload.get("scores", []),

        dtype=np.float64

    ).reshape(-1)

    assert len(boxes) == len(scores)

    assert np.isfinite(boxes).all()
    assert np.isfinite(scores).all()

    if len(boxes):

        assert (boxes >= -1e-6).all()

        assert (boxes <= 1+1e-6).all()

        assert (
            boxes[:,2] > boxes[:,0]
        ).all()

        assert (
            boxes[:,3] > boxes[:,1]
        ).all()

    order = np.argsort(

        -scores,

        kind="stable"
    )

    return boxes[order], scores[order]


def detector_consensus(box, individual):

    if box is None:

        return {

            "available": False,

            "support50_count": 0,

            "support50_fraction": None,

            "mean_best_iou": None,

            "per_model": {}
        }

    per_model = {}

    for name in INDIVIDUAL:

        if name not in individual:

            raise RuntimeError(
                f"Missing detector output: {name}"
            )

        boxes, _ = unpack_detection(
            individual[name]
        )

        overlap = bbox_iou_against(
            box, boxes
        )

        per_model[name] = (

            float(overlap.max())

            if len(overlap)
            else 0.0
        )

    values = np.asarray(
        list(per_model.values())
    )

    return {

        "available": True,

        "support50_count":
            int((values >= 0.50).sum()),

        "support50_fraction":
            float((values >= 0.50).mean()),

        "mean_best_iou":
            float(values.mean()),

        "per_model": per_model
    }


# ==================================================
# CAM / detector agreement.
# ==================================================

def cam_detector_agreement(points, box, heatmap):

    if box is None:

        return {

            "available": False,

            "top1_inside": None,

            "top3_support": None,

            "top5_support": None,

            "energy_inside_bbox": None
        }

    hits = []

    for point in points:

        x = float(point["x"])
        y = float(point["y"])

        hits.append(

            box[0] <= x <= box[2]

            and box[1] <= y <= box[3]
        )

    energy = None

    if heatmap is not None:

        cam = np.maximum(

            np.asarray(heatmap, dtype=float),

            0.0
        )

        h,w = cam.shape

        x1 = max(
            0, int(np.floor(box[0]*w))
        )

        y1 = max(
            0, int(np.floor(box[1]*h))
        )

        x2 = min(
            w, int(np.ceil(box[2]*w))
        )

        y2 = min(
            h, int(np.ceil(box[3]*h))
        )

        total = float(cam.sum())

        energy = (

            float(
                cam[y1:y2,x1:x2].sum()
            ) / total

            if total > 0
            else None
        )

    return {

        "available": bool(hits),

        "top1_inside":
            bool(hits[0]) if hits else None,

        "top3_support":
            float(np.mean(hits[:3]))
            if hits else None,

        "top5_support":
            float(np.mean(hits[:5]))
            if hits else None,

        "energy_inside_bbox": energy
    }


# ==================================================
# Main component.
# ==================================================

class FusionV6:

    def __init__(

        self,

        config_path=CONFIG_PATH,

        device="cuda:0",

        verify_hashes=True,

        load_models=False
    ):

        self.config_path = resolve_local(
            config_path
        )

        self.config = read_json(
            self.config_path
        )

        self.device = str(device)

        self.verify_hashes = verify_hashes

        assert self.config["version"] == "6.0"

        assert self.config["status"] in [

            "PREPARED_NOT_FROZEN",

            "FROZEN"
        ]

        if verify_hashes:

            self.verify_integrity()

        self.zone_functions = (
            load_zone_functions(self.config)
        )

        self.classifier = None

        self.anatomy = None

        self.detector = None

        self.gradcam = None

        if load_models:

            self.load_models()


    def verify_integrity(self):

        components = self.config["components"]

        for name,item in (

            components["frozen_locks"].items()

        ):

            lock = read_json(
                verify_entry(item)
            )

            assert lock["status"] == "FROZEN"

        for item in (

            components["configurations"].values()

        ):

            verify_entry(item)

        return True


    def load_models(self):

        from classifier_mix_final import ClassifierMIX
        from anatomy_mix_final import AnatomyMIX
        from detector_mix_deployment import DetectorMIX
        from gradcam_mix_deployment import GradCAMMIX

        cfg = self.config

        configs = cfg[
            "components"
        ]["configurations"]

        self.close()

        self.classifier = ClassifierMIX(

            method=cfg["diagnosis"]["primary_method"],

            device=self.device,

            verify_hashes=self.verify_hashes
        )

        anatomy_device = (

            int(self.device.split(":")[-1])

            if self.device.startswith("cuda")

            and ":" in self.device

            else self.device
        )

        self.anatomy = AnatomyMIX(

            config_path=resolve_local(
                configs["ANATOMY"]["path"],
                configs["ANATOMY"]["sha256"]
            ),

            device=anatomy_device,

            verify_hashes=self.verify_hashes
        )

        self.detector = DetectorMIX(

            method=cfg["localization"]["primary_method"],

            config_path=resolve_local(
                configs["DETECTOR"]["path"],
                configs["DETECTOR"]["sha256"]
            ),

            device=self.device,

            verify_hashes=self.verify_hashes
        )

        self.gradcam = GradCAMMIX(

            config_path=resolve_local(
                configs["GRADCAM"]["path"],
                configs["GRADCAM"]["sha256"]
            ),

            device=self.device,

            verify_hashes=self.verify_hashes
        )


    # ==============================================
    # Common fusion logic.
    #
    # No GT annotations are accepted.
    # ==============================================

    def fuse_cached(

        self,

        classifier_result,

        anatomy_result,

        detector_result,

        gradcam_result,

        return_arrays=False
    ):

        start = time.perf_counter()

        cfg = self.config

        expected_method = cfg[
            "diagnosis"
        ]["primary_method"]

        assert classifier_result["method"] == (
            expected_method
        )

        probability = float(

            classifier_result[
                "fracture_probability"
            ]
        )

        threshold = float(

            cfg["diagnosis"]["threshold"]
        )

        detected = bool(
            probability >= threshold
        )

        assert detected == bool(

            classifier_result[
                "fracture_detected"
            ]
        )

        # Anatomy masks.

        masks = np.asarray(

            anatomy_result["masks"],

            dtype=bool
        )

        union = np.asarray(

            anatomy_result["union_mask"],

            dtype=bool
        )

        assert masks.ndim == 3

        assert masks.shape[0] == 3

        assert np.array_equal(

            masks.any(axis=0),

            union
        )

        anatomy_available = bool(union.any())

        # Primary detector output.

        if "fused_predictions" in detector_result:

            payload = detector_result[
                "fused_predictions"
            ]

        else:

            payload = detector_result["fused"][

                cfg["localization"][
                    "primary_method"
                ]
            ]

        individual = detector_result.get(
            "individual", {}
        )

        boxes, scores = unpack_detection(
            payload
        )

        box = boxes[0] if len(boxes) else None

        score = (

            float(scores[0])

            if len(scores)

            else None
        )

        # Primary Grad-CAM output.

        if "methods" in gradcam_result:

            cam_result = gradcam_result[
                "methods"
            ]["CAM_A"]

        else:

            cam_result = gradcam_result

        points = cam_result.get("points", [])

        heatmap = cam_result.get("heatmap")

        points = list(points or [])

        # Original Z08 feature calculation.

        distances = [

            distance_transform_edt(~mask)

            if mask.any()
            else None

            for mask in masks
        ]

        feature_values = (

            self.zone_functions["zone_features"](

                box,

                masks,

                distances,

                union,

                {"CAM_A": points},

                {"CAM_A": heatmap}
            )
        )

        zone, confidence, margin, zone_scores = (

            self.zone_functions["predict_zone"](

                feature_values,

                "Z08_FULL_EQUAL"
            )
        )

        consensus = detector_consensus(

            box, individual
        )

        cam_agreement = cam_detector_agreement(

            points, box, heatmap
        )

        # Do not interpret candidate existence as
        # an independent positive diagnosis.

        evidence_status = (

            "CLASSIFIER_POSITIVE_EVIDENCE"

            if detected

            else "UNCONFIRMED_LOCALIZATION_EVIDENCE"
        )

        result = {

            "version": "6.0",

            "pipeline": "FUSION_V6_STANDARD",

            "fractureDetected": detected,

            "fracture_probability": probability,

            "classification_threshold": threshold,

            "classification_margin":
                probability-threshold,

            "classifier_method": expected_method,

            "detector_method":

                cfg["localization"]["primary_method"],

            "localization_available":
                box is not None,

            "bbox":

                box.tolist()

                if box is not None
                else None,

            "bbox_coordinate_frame":
                "NORMALIZED_XYXY",

            "detection_confidence": score,

            "detector_candidate_count": len(boxes),

            "anatomy_method": "MIX_E",

            "anatomy_available": anatomy_available,

            "gradcam_method": "CAM_A",

            "gradcam_available": bool(points),

            "gradcam_points": points,

            "zone_method": "Z08_FULL_EQUAL",

            "detected_zone":

                zone if detected else None,

            "zone_evidence": zone,

            "zone_confidence": confidence,

            "zone_margin": margin,

            "zone_scores": {

                name: float(value)

                for name,value in zip(

                    ZONES,zone_scores
                )
            },

            "model_disagreement":

                float(

                    classifier_result[
                        "model_disagreement"
                    ]
                ),

            "individual_classifier_probabilities":

                classifier_result.get(

                    "individual_probabilities",

                    {}
                ),

            "detector_consensus": consensus,

            "gradcam_detector_agreement":
                cam_agreement,

            "localization_evidence_status":
                evidence_status,

            "automatic_diagnostic_override":
                False,

            "classifier_hard_gate_applied":
                False,

            "clinical_validation_completed":
                False
        }

        if return_arrays:

            result["arrays"] = {

                "anatomy_masks": masks,

                "anatomy_union": union,

                "gradcam_heatmap": heatmap
            }

        result["fusion_ms"] = (

            time.perf_counter()-start

        )*1000

        return result


    # ==============================================
    # Live inference.
    # ==============================================

    def predict(self, image, return_arrays=False):

        if any(

            model is None

            for model in [

                self.classifier,

                self.anatomy,

                self.detector,

                self.gradcam
            ]
        ):

            self.load_models()

        start = time.perf_counter()

        timings = {}

        cfg = self.config

        def synchronize():

            if self.device.startswith("cuda"):

                torch.cuda.synchronize(
                    torch.device(self.device)
                )

        # Classifier.

        synchronize()

        t0 = time.perf_counter()

        with torch.inference_mode():

            classification = self.classifier.predict(

                image,

                method=cfg["diagnosis"]["primary_method"]
            )

        synchronize()

        timings["classifier_ms"] = (

            time.perf_counter()-t0

        )*1000

        # Anatomy, independent of diagnosis.

        t0 = time.perf_counter()

        with torch.inference_mode():

            anatomy = self.anatomy.predict(

                image,

                method="MIX_E",

                return_individual=False
            )

        synchronize()

        timings["anatomy_ms"] = (

            time.perf_counter()-t0

        )*1000

        # Detector inference and fusion.

        t0 = time.perf_counter()

        with torch.inference_mode():

            individual = (

                self.detector.predict_individual(
                    image
                )
            )

            detection = self.detector.fuse_cached(

                individual,

                image_shape=anatomy["image_shape"],

                method="MIX_FULL_HYBRID",

                anatomy_result=anatomy,

                return_individual=True,

                return_cluster_members=False
            )

        detection["individual"] = individual

        synchronize()

        timings["detector_ms"] = (

            time.perf_counter()-t0

        )*1000

        # Grad-CAM requires gradient calculation.

        t0 = time.perf_counter()

        with torch.enable_grad():

            cam = self.gradcam.predict_all_methods(

                image,

                methods=["CAM_A"],

                anatomy_result=anatomy,

                use_anatomy=True,

                return_individual=False
            )

        synchronize()

        timings["gradcam_ms"] = (

            time.perf_counter()-t0

        )*1000

        # Common fusion function.

        result = self.fuse_cached(

            classifier_result=classification,

            anatomy_result=anatomy,

            detector_result=detection,

            gradcam_result=cam,

            return_arrays=return_arrays
        )

        timings["fusion_ms"] = result[
            "fusion_ms"
        ]

        timings["total_ms"] = (

            time.perf_counter()-start

        )*1000

        result["timing"] = timings

        return result


    def close(self):

        for name in [

            "classifier",

            "anatomy",

            "detector",

            "gradcam"
        ]:

            model = getattr(
                self,name,None
            )

            if model is not None:

                close = getattr(
                    model,"close",None
                )

                if callable(close):

                    close()

                setattr(self,name,None)

                del model

        gc.collect()

        if torch.cuda.is_available():

            torch.cuda.empty_cache()


if __name__ == "__main__":

    component = FusionV6(

        verify_hashes=True,

        load_models=False
    )

    print("="*75)
    print("FULL FUSION V6 - COMPONENT CHECK")
    print("="*75)

    print("Configuration: PASS")
    print("Frozen dependencies: PASS")
    print("Original Z08 functions: PASS")
    print("Cached inference interface: AVAILABLE")
    print("Live inference interface: AVAILABLE")
    print("GPU models loaded: NO")
    print("Protected TEST used: NO")
    print("Status: IMPLEMENTED_NOT_VERIFIED")

    component.close()

