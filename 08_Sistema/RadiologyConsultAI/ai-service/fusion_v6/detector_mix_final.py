
import gc
import json
import time
import hashlib

from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scipy.special import expit, logit

from PIL import Image, ImageOps

import torch
import torchvision

from torchvision.transforms import functional as TF

from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn
)

from ultralytics import YOLO

EXP = Path(__file__).resolve().parent

FINAL_DIR = (
    EXP / "results/detector_mix_v1"
    / "final_component"
)

CONFIG_PATH = (
    FINAL_DIR / "detector_mix_config.json"
)

CONF_FLOOR = 0.001

YOLO_NMS_IOU = 0.70

YOLO_MAX_DET = 300

DEVICE = torch.device("cuda:0")

EPS = 1e-6


def synchronize():

    if torch.cuda.is_available():

        torch.cuda.synchronize(DEVICE)


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()

def state_dict_sha256(state):

    h = hashlib.sha256()

    for name in sorted(state):

        tensor = (
            state[name]
            .detach()
            .cpu()
            .contiguous()
        )

        h.update(name.encode("utf-8"))
        h.update(str(tensor.dtype).encode("utf-8"))
        h.update(str(tuple(tensor.shape)).encode("utf-8"))

        h.update(
            tensor.reshape(-1)
            .view(torch.uint8)
            .numpy()
            .tobytes()
        )

    return h.hexdigest()

def faster_config(model_id):

    modern = (
        model_id.startswith("FasterRCNN_V4_")
        or model_id.startswith("FasterRCNN_V5_")
    )

    ab = model_id.startswith(
        "IND_DETECTION_"
    )

    side = (
        800
        if modern and model_id.endswith("_B")
        else 640
    )

    return {
        "side": side,
        "modern": modern,
        "ab": ab,

        "pre_resize": modern,
        "exif_transpose": modern,

        "internal_score_threshold":
            0.001 if modern or ab else 0.05,

        "internal_nms_threshold":
            0.70 if ab else 0.50,

        "detections_per_image": 100
    }

def load_faster(row):

    config = faster_config(
        row.model_id
    )

    checkpoint = torch.load(
        row.weights_path,
        map_location="cpu",
        weights_only=False
    )

    state_key = row.checkpoint_state_key

    if state_key in checkpoint:

        state = checkpoint[state_key]

    elif "model_state_dict" in checkpoint:

        state = checkpoint[
            "model_state_dict"
        ]

    elif "state_dict" in checkpoint:

        state = checkpoint[
            "state_dict"
        ]

    else:

        state = checkpoint

    if isinstance(state, torch.nn.Module):

        state = state.state_dict()

    state = {
        k.removeprefix("module."): v
        for k, v in state.items()
    }

    model = fasterrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,

        num_classes=2,

        min_size=config["side"],
        max_size=config["side"],

        box_score_thresh=config[
            "internal_score_threshold"
        ],

        box_nms_thresh=config[
            "internal_nms_threshold"
        ],

        box_detections_per_img=config[
            "detections_per_image"
        ]
    )

    model.load_state_dict(
        state,
        strict=True
    )

    model = model.to(DEVICE)
    model.eval()
    model.float()

    del checkpoint, state

    return model, config

def predict_faster(model, image, config):

    original_width, original_height = image.size

    if config["exif_transpose"]:

        image = ImageOps.exif_transpose(image)

    if config["pre_resize"]:

        scale = min(
            1.0,
            config["side"] / max(image.size)
        )

        new_size = (
            max(1, round(image.width * scale)),
            max(1, round(image.height * scale))
        )

        if image.size != new_size:

            image = image.resize(new_size)

    input_width, input_height = image.size

    tensor = TF.to_tensor(
        image
    ).to(
        DEVICE,
        dtype=torch.float32
    )

    synchronize()

    started = time.perf_counter()

    prediction = model([tensor])[0]

    synchronize()

    elapsed = (
        time.perf_counter() - started
    ) * 1000

    boxes = (
        prediction["boxes"]
        .detach().cpu().numpy()
    )

    scores = (
        prediction["scores"]
        .detach().cpu().numpy()
    )

    labels = (
        prediction["labels"]
        .detach().cpu().numpy()
    )

    selected = (
        (labels == 1)
        & (scores >= CONF_FLOOR)
    )

    boxes = boxes[selected].copy()
    scores = scores[selected]

    if len(boxes):

        boxes[:, [0, 2]] *= (
            original_width / input_width
        )

        boxes[:, [1, 3]] *= (
            original_height / input_height
        )

    return boxes, scores, elapsed

def predict_yolo(model, image, imgsz):

    rgb = np.asarray(image)

    bgr = np.ascontiguousarray(
        rgb[:, :, ::-1]
    )

    synchronize()

    started = time.perf_counter()

    result = model.predict(
        source=bgr,

        imgsz=imgsz,

        conf=CONF_FLOOR,

        iou=YOLO_NMS_IOU,

        max_det=YOLO_MAX_DET,

        device=0,

        quantize=32,

        augment=False,

        agnostic_nms=False,

        verbose=False,

        save=False
    )[0]

    synchronize()

    elapsed = (
        time.perf_counter() - started
    ) * 1000

    if (
        result.boxes is None
        or len(result.boxes) == 0
    ):

        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            elapsed
        )

    boxes = (
        result.boxes.xyxy
        .detach().cpu().numpy()
    )

    scores = (
        result.boxes.conf
        .detach().cpu().numpy()
    )

    classes = (
        result.boxes.cls
        .detach().cpu().numpy()
    )

    assert np.all(classes == 0)

    return boxes, scores, elapsed

def sanitize_predictions(
    boxes,
    scores,
    width,
    height
):

    boxes = np.asarray(
        boxes,
        dtype=np.float64
    ).reshape(-1, 4)

    scores = np.asarray(
        scores,
        dtype=np.float64
    ).reshape(-1)

    assert len(boxes) == len(scores)

    assert np.isfinite(boxes).all()
    assert np.isfinite(scores).all()

    assert (
        (scores >= 0)
        & (scores <= 1)
    ).all()

    if not len(boxes):

        return boxes, scores

    boxes[:, [0, 2]] = np.clip(
        boxes[:, [0, 2]],
        0,
        width
    )

    boxes[:, [1, 3]] = np.clip(
        boxes[:, [1, 3]],
        0,
        height
    )

    valid = (
        (boxes[:, 2] > boxes[:, 0])
        & (boxes[:, 3] > boxes[:, 1])
        & (scores >= CONF_FLOOR)
    )

    boxes = boxes[valid]
    scores = scores[valid]

    order = np.argsort(
        -scores,
        kind="stable"
    )

    return boxes[order], scores[order]



def read_json(path):

    return json.loads(
        Path(path).read_text(
            encoding="utf-8-sig"
        )
    )


def read_runtime_image(image):

    if isinstance(image, (str, Path)):

        with Image.open(image) as im:

            if im.getexif().get(274, 1) != 1:

                raise ValueError(
                    "Non-standard EXIF orientation. "
                    "Canonicalize the image before inference."
                )

            return im.convert("RGB")

    if isinstance(image, Image.Image):

        if image.getexif().get(274, 1) != 1:

            raise ValueError(
                "Non-standard EXIF orientation."
            )

        return image.convert("RGB")

    if isinstance(image, np.ndarray):

        assert image.dtype == np.uint8

        if image.ndim == 2:

            return Image.fromarray(
                image
            ).convert("RGB")

        assert image.ndim == 3
        assert image.shape[2] == 3

        return Image.fromarray(image)

    raise TypeError(
        f"Unsupported image type: {type(image)}"
    )


def iou_matrix(a, b):

    a = np.asarray(
        a,
        dtype=np.float64
    ).reshape(-1, 4)

    b = np.asarray(
        b,
        dtype=np.float64
    ).reshape(-1, 4)

    if not len(a) or not len(b):

        return np.zeros(
            (len(a), len(b)),
            dtype=np.float64
        )

    left = np.maximum(
        a[:, None, :2],
        b[None, :, :2]
    )

    right = np.minimum(
        a[:, None, 2:],
        b[None, :, 2:]
    )

    wh = np.maximum(
        right - left,
        0
    )

    intersection = (
        wh[..., 0]
        * wh[..., 1]
    )

    area_a = (
        (a[:, 2] - a[:, 0])
        * (a[:, 3] - a[:, 1])
    )

    area_b = (
        (b[:, 2] - b[:, 0])
        * (b[:, 3] - b[:, 1])
    )

    union = (
        area_a[:, None]
        + area_b[None, :]
        - intersection
    )

    return np.divide(
        intersection,
        union,
        out=np.zeros_like(intersection),
        where=union > 0
    )


def predict_binary(config, scores):

    scores = np.asarray(
        scores,
        dtype=np.float64
    )

    mode = config["type"]

    if mode == "CONSTANT":

        return np.full_like(
            scores,
            config["value"]
        )

    p = np.clip(
        scores,
        config.get("clip_epsilon", EPS),
        1 - config.get("clip_epsilon", EPS)
    )

    if mode == "BETA":

        x = np.column_stack([
            np.log(p),
            -np.log1p(-p)
        ])

    elif mode == "PLATT":

        x = logit(p).reshape(-1, 1)

    else:

        raise ValueError(mode)

    return expit(

        x @ np.asarray(config["coef"])

        + config["intercept"]
    )


def predict_expected(config, scores):

    return np.interp(

        np.asarray(
            scores,
            dtype=np.float64
        ),

        config["x_thresholds"],

        config["y_thresholds"]
    )


def normalize_predictions(
    boxes,
    scores,
    width,
    height
):

    boxes, scores = sanitize_predictions(

        boxes,

        scores,

        width,

        height
    )

    boxes = boxes.copy()

    if len(boxes):

        boxes[:, [0, 2]] /= width

        boxes[:, [1, 3]] /= height

    return boxes, scores


def validate_normalized(
    boxes,
    scores
):

    boxes = np.asarray(
        boxes,
        dtype=np.float64
    ).reshape(-1, 4)

    scores = np.asarray(
        scores,
        dtype=np.float64
    ).reshape(-1)

    assert len(boxes) == len(scores)

    assert np.isfinite(boxes).all()
    assert np.isfinite(scores).all()

    assert (
        (boxes >= 0)
        & (boxes <= 1)
    ).all()

    assert (
        (scores >= 0)
        & (scores <= 1)
    ).all()

    assert (
        boxes[:, 2] > boxes[:, 0]
    ).all()

    assert (
        boxes[:, 3] > boxes[:, 1]
    ).all()

    order = np.argsort(
        -scores,
        kind="stable"
    )

    return boxes[order], scores[order]


def prepare_anatomy(
    anatomy_result,
    width,
    height
):

    if anatomy_result is None:

        return None

    union = np.asarray(
        anatomy_result["union_mask"],
        dtype=bool
    )

    assert union.shape == (
        height,
        width
    )

    area = int(union.sum())

    if not area:

        return None

    integral = np.pad(

        union.astype(np.int64)
        .cumsum(axis=0)
        .cumsum(axis=1),

        ((1, 0), (1, 0))
    )

    return {

        "width": width,

        "height": height,

        "union_area": area,

        "integral": integral
    }


def anatomy_iou(box, anatomy):

    if anatomy is None:

        return None

    w = anatomy["width"]
    h = anatomy["height"]

    x1 = int(
        np.clip(
            np.floor(box[0] * w),
            0,
            w - 1
        )
    )

    y1 = int(
        np.clip(
            np.floor(box[1] * h),
            0,
            h - 1
        )
    )

    x2 = int(
        np.clip(
            np.ceil(box[2] * w),
            x1 + 1,
            w
        )
    )

    y2 = int(
        np.clip(
            np.ceil(box[3] * h),
            y1 + 1,
            h
        )
    )

    integral = anatomy["integral"]

    intersection = int(

        integral[y2, x2]

        - integral[y1, x2]

        - integral[y2, x1]

        + integral[y1, x1]
    )

    box_area = (
        (x2 - x1)
        * (y2 - y1)
    )

    union = (

        box_area

        + anatomy["union_area"]

        - intersection
    )

    return (
        intersection / union
        if union > 0
        else 0.0
    )


def anatomy_adjust(score, feature, alpha):

    if feature is None:

        return float(score)

    return float(

        expit(

            logit(
                np.clip(
                    score,
                    EPS,
                    1 - EPS
                )
            )

            + alpha * (
                2 * feature - 1
            )
        )
    )


class DetectorMIX:

    def __init__(
        self,
        method=None,
        device="cuda:0",
        verify_hashes=True,
        config_path=CONFIG_PATH
    ):

        if str(device) not in {
            "cuda:0", "cuda", "0"
        }:

            raise ValueError(
                "This validated runtime requires cuda:0."
            )

        if not torch.cuda.is_available():

            raise RuntimeError(
                "CUDA is not available."
            )

        self.device = torch.device("cuda:0")

        self.config_path = Path(
            config_path
        ).resolve()

        self.config = read_json(
            self.config_path
        )

        self.verify_hashes = verify_hashes

        self.methods = self.config["methods"]

        self.model_configs = self.config["models"]

        self.calibrators = read_json(

            self.config["calibrator_file"]
        )

        self.models = {}

        self.faster_configs = {}

        self.anatomy_model = None

        self.method = (

            method

            or self.config["default_method"]
        )

        assert self.method in self.methods

        if verify_hashes:

            self.verify_integrity()

        self.load_method(self.method)


    def verify_integrity(self):

        config = self.config

        assert sha256_file(
            config["calibrator_file"]
        ) == config["calibrator_sha256"]

        assert sha256_file(
            config["anatomy_lock_path"]
        ) == config["anatomy_lock_sha256"]

        anatomy_config = (
            Path(config["anatomy_lock_path"]).parent
            / "anatomy_mix_config.json"
        )

        assert sha256_file(
            anatomy_config
        ) == config["anatomy_config_sha256"]

        for model_id, cfg in (
            self.model_configs.items()
        ):

            path = Path(
                cfg["weights_path"]
            )

            assert path.is_file()

            assert sha256_file(path) == (
                cfg["checkpoint_sha256"]
            )

        frozen = (
            self.config_path.parent
            / "_FROZEN.json"
        )

        if frozen.is_file():

            lock = read_json(frozen)

            assert lock["status"] == "FROZEN"

            assert sha256_file(
                self.config_path
            ) == lock["configuration_sha256"]

            assert sha256_file(
                Path(__file__).resolve()
            ) == lock["runtime_sha256"]

        return True


    def load_models(self, members):

        for model_id in members:

            if model_id in self.models:

                continue

            cfg = self.model_configs[model_id]

            if self.verify_hashes:

                assert sha256_file(
                    cfg["weights_path"]
                ) == cfg["checkpoint_sha256"]

            if cfg["architecture_family"] == (
                "FASTER_RCNN"
            ):

                row = SimpleNamespace(
                    **cfg
                )

                model, faster_cfg = (
                    load_faster(row)
                )

                original = cfg[
                    "original_inference_config"
                ]

                for key, value in faster_cfg.items():

                    assert original[key] == value

                self.models[model_id] = model

                self.faster_configs[
                    model_id
                ] = faster_cfg

            else:

                model = YOLO(
                    cfg["weights_path"]
                )

                model.to(self.device)

                self.models[model_id] = model


    def load_method(
        self,
        method,
        unload_unused=True
    ):

        assert method in self.methods

        members = self.methods[
            method
        ]["members"]

        if unload_unused:

            for model_id in list(self.models):

                if model_id not in members:

                    del self.models[model_id]

                    self.faster_configs.pop(
                        model_id,
                        None
                    )

            gc.collect()

            torch.cuda.empty_cache()

        self.load_models(members)

        self.method = method


    def get_anatomy(self, image):

        if self.anatomy_model is None:

            from anatomy_mix_final import (
                AnatomyMIX
            )

            self.anatomy_model = AnatomyMIX(

                device=0,

                verify_hashes=self.verify_hashes
            )

        return self.anatomy_model.predict(

            image,

            method=self.config["anatomy_method"],

            return_individual=False
        )


    @torch.inference_mode()
    def predict_individual(
        self,
        image,
        members=None
    ):

        image = read_runtime_image(image)

        width, height = image.size

        if members is None:

            members = self.methods[
                self.method
            ]["members"]

        self.load_models(members)

        output = {}

        for model_id in members:

            cfg = self.model_configs[
                model_id
            ]

            model = self.models[model_id]

            if cfg["architecture_family"] == (
                "FASTER_RCNN"
            ):

                boxes, scores, elapsed = (
                    predict_faster(

                        model,

                        image,

                        self.faster_configs[
                            model_id
                        ]
                    )
                )

            else:

                boxes, scores, elapsed = (
                    predict_yolo(

                        model,

                        image,

                        int(cfg["imgsz"])
                    )
                )

            boxes, scores = (
                normalize_predictions(

                    boxes,

                    scores,

                    width,

                    height
                )
            )

            output[model_id] = {

                "model_id": model_id,

                "boxes": boxes,

                "scores": scores,

                "coordinate_frame":
                    "NORMALIZED_XYXY",

                "image_shape":
                    (height, width),

                "inference_ms":
                    float(elapsed)
            }

        return output


    def calibrate_predictions(
        self,
        predictions,
        calibrators=None
    ):

        calibrators = (

            self.calibrators

            if calibrators is None

            else calibrators
        )

        result = {}

        for model_id, item in (
            predictions.items()
        ):

            boxes, raw = (
                validate_normalized(

                    item["boxes"],

                    item["scores"]
                )
            )

            cfg = calibrators[model_id]

            beta = predict_binary(
                cfg["BETA50"],
                raw
            )

            platt = predict_binary(
                cfg["PLATT75"],
                raw
            )

            expected = predict_expected(
                cfg["EXPECTED_IOU"],
                raw
            )

            result[model_id] = {

                **item,

                "boxes": boxes,

                "scores": raw,

                "raw_confidence": raw,

                "beta50": beta,

                "platt75": platt,

                "expected_iou": expected,

                "raw_beta_50":
                    0.5 * raw + 0.5 * beta
            }

        return result


    def prepare_candidates(
        self,
        individual,
        method,
        anatomy
    ):

        cfg = self.methods[method]

        members = cfg["members"]

        weight = 1 / len(members)

        candidates = []

        for model_index, model_id in (
            enumerate(members)
        ):

            row = individual[model_id]

            admitted = np.flatnonzero(

                row["raw_confidence"]

                >= cfg["input_threshold"]

            )[:cfg["top_k_per_model"]]

            for index in admitted:

                box = row["boxes"][index]

                raw = float(
                    row["raw_confidence"][index]
                )

                beta = float(
                    row["beta50"][index]
                )

                expected = float(
                    row["expected_iou"][index]
                )

                base = (

                    raw

                    if cfg["score_mode"] == "RAW"

                    else 0.5 * raw + 0.5 * beta
                )

                a = anatomy_iou(
                    box,
                    anatomy
                )

                rank_score = base

                if cfg["pre_anatomy"]:

                    feature = (

                        min(2 * a, 1.0)

                        if a is not None

                        else None
                    )

                    rank_score = anatomy_adjust(

                        base,

                        feature,

                        cfg["pre_anatomy_alpha"]
                    )

                candidates.append({

                    "model_id": model_id,

                    "model_index": model_index,

                    "individual_rank":
                        int(index + 1),

                    "box": box.copy(),

                    "raw_confidence": raw,

                    "beta50": beta,

                    "platt75":
                        float(row["platt75"][index]),

                    "expected_iou": expected,

                    "base_score": base,

                    "rank_score": rank_score,

                    "model_weight": weight,

                    "coordinate_weight":
                        max(EPS, expected * weight),

                    "anatomy_iou": a
                })

        return candidates


    def fuse_candidates(
        self,
        candidates,
        method,
        anatomy
    ):

        cfg = self.methods[method]

        order = np.argsort(

            -np.asarray([
                c["rank_score"]
                for c in candidates
            ]),

            kind="stable"
        )

        clusters = []

        for index in order:

            c = candidates[index]

            box = c["box"]

            weight = c["coordinate_weight"]

            possible = [

                j

                for j, cluster in enumerate(
                    clusters
                )

                if c["model_id"] not in (
                    cluster["models"]
                )
            ]

            chosen = None

            if possible:

                current = np.asarray([

                    clusters[j]["box"]

                    for j in possible
                ])

                overlaps = iou_matrix(

                    box.reshape(1, 4),

                    current
                )[0]

                best = int(
                    np.argmax(overlaps)
                )

                if overlaps[best] >= (
                    cfg["fusion_iou"]
                ):

                    chosen = possible[best]

            if chosen is None:

                clusters.append({

                    "box": box.copy(),

                    "coordinate_sum":
                        box * weight,

                    "coordinate_weight":
                        weight,

                    "models": {
                        c["model_id"]
                    },

                    "members": [c]
                })

            else:

                cluster = clusters[chosen]

                cluster["coordinate_sum"] += (
                    box * weight
                )

                cluster["coordinate_weight"] += (
                    weight
                )

                cluster["box"] = (

                    cluster["coordinate_sum"]

                    / cluster["coordinate_weight"]
                )

                cluster["models"].add(
                    c["model_id"]
                )

                cluster["members"].append(c)

        fused = []

        for cluster_id, cluster in (
            enumerate(clusters)
        ):

            items = cluster["members"]

            box = cluster["box"]

            n = len(items)

            base = np.asarray([
                c["base_score"]
                for c in items
            ])

            support = (
                n / len(cfg["members"])
            )

            consensus = (
                support**cfg["consensus_power"]
            )

            score = float(
                base.mean() * consensus
            )

            pre_post_score = score

            a = anatomy_iou(
                box,
                anatomy
            )

            if cfg["post_anatomy"]:

                score = anatomy_adjust(

                    score,

                    a,

                    cfg["post_anatomy_alpha"]
                )

            member_boxes = np.asarray([
                c["box"]
                for c in items
            ])

            if n > 1:

                pairwise = iou_matrix(

                    member_boxes,

                    member_boxes
                )

                pairwise_iou = float(

                    pairwise[
                        np.triu_indices(n, k=1)
                    ].mean()
                )

            else:

                pairwise_iou = 0.0

            widths = (
                member_boxes[:, 2]
                - member_boxes[:, 0]
            )

            heights = (
                member_boxes[:, 3]
                - member_boxes[:, 1]
            )

            centers = (

                member_boxes[:, :2]

                + member_boxes[:, 2:]

            ) / 2

            raw_scores = np.asarray([

                c["raw_confidence"]

                for c in items
            ])

            fused.append({

                "cluster_id": cluster_id,

                "box": box.copy(),

                "score": float(score),

                "score_before_post_anatomy":
                    float(pre_post_score),

                "model_count": n,

                "model_support": support,

                "consensus": consensus,

                "anatomy_iou": a,

                "supporting_models": [
                    c["model_id"]
                    for c in items
                ],

                "mean_raw_confidence":
                    float(raw_scores.mean()),

                "mean_beta50":
                    float(np.mean([
                        c["beta50"]
                        for c in items
                    ])),

                "mean_platt75":
                    float(np.mean([
                        c["platt75"]
                        for c in items
                    ])),

                "mean_expected_iou":
                    float(np.mean([
                        c["expected_iou"]
                        for c in items
                    ])),

                "uncertainty_features": {

                    "pairwise_iou":
                        pairwise_iou,

                    "pairwise_iou_available":
                        n >= 2,

                    "fused_agreement":

                        float(iou_matrix(

                            member_boxes,

                            box.reshape(1, 4)

                        ).mean()),

                    "center_dispersion":

                        float(np.linalg.norm(
                            centers.std(axis=0)
                        )),

                    "width_dispersion":

                        float(

                            widths.std()

                            / max(widths.mean(), EPS)
                        ),

                    "height_dispersion":

                        float(

                            heights.std()

                            / max(heights.mean(), EPS)
                        ),

                    "raw_confidence_std":
                        float(raw_scores.std())
                },

                "cluster_members": items
            })

        fused.sort(
            key=lambda row: -row["score"]
        )

        return {

            "boxes": np.asarray([

                c["box"]

                for c in fused

            ], dtype=np.float64).reshape(-1, 4),

            "scores": np.asarray([

                c["score"]

                for c in fused

            ], dtype=np.float64),

            "clusters": fused,

            "coordinate_frame":
                "NORMALIZED_XYXY"
        }


    def fuse_cached(
        self,
        predictions,
        image_shape,
        method=None,
        anatomy_result=None,
        calibrators=None,
        return_individual=True,
        return_cluster_members=True
    ):

        started = time.perf_counter()

        method = method or self.method

        cfg = self.methods[method]

        height, width = map(
            int,
            image_shape
        )

        members = cfg["members"]

        individual = (
            self.calibrate_predictions(

                {
                    m: predictions[m]
                    for m in members
                },

                calibrators
            )
        )

        anatomy = None

        if (
            cfg["pre_anatomy"]
            or cfg["post_anatomy"]
        ):

            anatomy = prepare_anatomy(

                anatomy_result,

                width,

                height
            )

        candidates = self.prepare_candidates(

            individual,

            method,

            anatomy
        )

        fused = self.fuse_candidates(

            candidates,

            method,

            anatomy
        )

        if not return_cluster_members:

            for row in fused["clusters"]:

                row.pop(
                    "cluster_members",
                    None
                )

        scores = fused["scores"]

        result = {

            "method": method,

            "image_shape":
                (height, width),

            "coordinate_frame":
                "NORMALIZED_XYXY",

            "fused_predictions": fused,

            "max_detection_score":

                float(scores.max())

                if len(scores)

                else 0.0,

            "detection_count":
                len(scores),

            "anatomy_available":
                anatomy is not None,

            "anatomy_diagnostics":

                None

                if anatomy_result is None

                else {

                    "anatomy_available":

                        bool(
                            anatomy_result.get(
                                "anatomy_available",
                                False
                            )
                        ),

                    "zone_diagnostics":

                        anatomy_result.get(
                            "zone_diagnostics"
                        ),

                    "zone_overlap":

                        anatomy_result.get(
                            "zone_overlap"
                        )
                },

            "fusion_ms":

                (time.perf_counter() - started)
                * 1000
        }

        if return_individual:

            result[
                "individual_predictions"
            ] = individual

        return result


    @staticmethod
    def build_candidate_pool(
        result,
        fused_top_k=10,
        individual_top_k=5
    ):

        pool = []

        fused = result["fused_predictions"]

        for rank, row in enumerate(

            fused["clusters"][:fused_top_k],

            1
        ):

            pool.append({

                "candidate_source": "FUSED",

                "source_model":
                    result["method"],

                "rank": rank,

                "box": row["box"].copy(),

                "score": row["score"],

                "model_support":
                    row["model_support"],

                "expected_iou":
                    row["mean_expected_iou"],

                "cluster_id":
                    row["cluster_id"]
            })

        individual = result[
            "individual_predictions"
        ]

        for model_id, item in (
            individual.items()
        ):

            for index in range(

                min(
                    individual_top_k,
                    len(item["boxes"])
                )
            ):

                pool.append({

                    "candidate_source":
                        "INDIVIDUAL",

                    "source_model": model_id,

                    "rank": index + 1,

                    "box":
                        item["boxes"][index].copy(),

                    "score":
                        float(item["scores"][index]),

                    "beta50":
                        float(item["beta50"][index]),

                    "platt75":
                        float(item["platt75"][index]),

                    "expected_iou":

                        float(
                            item["expected_iou"][index]
                        )
                })

        return pool


    def predict(
        self,
        image,
        method=None,
        anatomy_result=None,
        return_individual=True,
        return_cluster_members=True
    ):

        started = time.perf_counter()

        method = method or self.method

        cfg = self.methods[method]

        image = read_runtime_image(image)

        width, height = image.size

        if method != self.method:

            self.load_method(method)

        needs_anatomy = (

            cfg["pre_anatomy"]

            or cfg["post_anatomy"]
        )

        anatomy_ms = 0.0

        anatomy_reused = (
            anatomy_result is not None
        )

        if needs_anatomy and (
            anatomy_result is None
        ):

            anatomy_start = time.perf_counter()

            anatomy_result = (
                self.get_anatomy(image)
            )

            anatomy_ms = (

                time.perf_counter()

                - anatomy_start

            ) * 1000

        individual = self.predict_individual(

            image,

            cfg["members"]
        )

        result = self.fuse_cached(

            individual,

            (height, width),

            method=method,

            anatomy_result=anatomy_result,

            return_individual=return_individual,

            return_cluster_members=(
                return_cluster_members
            )
        )

        result["timing"] = {

            "individual_inference_ms": {

                m: row["inference_ms"]

                for m, row in individual.items()
            },

            "detector_inference_ms":

                sum(
                    row["inference_ms"]

                    for row in individual.values()
                ),

            "anatomy_ms": anatomy_ms,

            "anatomy_reused": anatomy_reused,

            "fusion_ms": result["fusion_ms"],

            "total_ms":

                (time.perf_counter() - started)
                * 1000
        }

        return result


    def predict_all_methods(
        self,
        image,
        anatomy_result=None,
        return_individual=True,
        return_cluster_members=True
    ):

        started = time.perf_counter()

        image = read_runtime_image(image)

        width, height = image.size

        all_members = list(
            self.model_configs
        )

        if anatomy_result is None:

            anatomy_result = (
                self.get_anatomy(image)
            )

        individual = self.predict_individual(

            image,

            all_members
        )

        results = {}

        for method in self.methods:

            results[method] = self.fuse_cached(

                individual,

                (height, width),

                method=method,

                anatomy_result=anatomy_result,

                return_individual=return_individual,

                return_cluster_members=(
                    return_cluster_members
                )
            )

        return {

            "methods": results,

            "image_shape":
                (height, width),

            "individual_inference_ms":

                sum(
                    row["inference_ms"]

                    for row in individual.values()
                ),

            "total_ms":

                (time.perf_counter() - started)
                * 1000
        }


    def close(self):

        self.models.clear()

        self.faster_configs.clear()

        self.anatomy_model = None

        gc.collect()

        torch.cuda.empty_cache()

