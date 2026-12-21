from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms
from torchvision.models import densenet161
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms import functional as TF
from ultralytics import YOLO

from config import (
    DENSENET_MODEL_PATH,
    DENSENET_THRESHOLD,
    DENSENET_IMAGE_SIZE,
    GRADCAM_LAYER,

    FASTER_RCNN_MODEL_PATH,
    FASTER_RCNN_THRESHOLD,
    FASTER_RCNN_IMAGE_SIZE,

    ANATOMY_MODEL_PATH,
    ANATOMY_CONFIDENCE,
    ANATOMY_IMAGE_SIZE,
    ANATOMY_CLASS_NAMES,

    FUSION_SHAFT_MARGIN,
)


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


# ============================================================
# RESIZE SU PADDING
# ============================================================

class ResizeWithPadding:
    def __init__(self, size: int):
        self.size = size

    def __call__(self, image: Image.Image) -> Image.Image:
        return ImageOps.pad(
            image,
            (self.size, self.size),
            method=Image.Resampling.LANCZOS,
            color=(0, 0, 0),
            centering=(0.5, 0.5),
        )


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
        gradient,
    ):
        self.gradients = gradient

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

        # Binary klasifikatorius:
        # 1 = fracture
        # 0 = no fracture
        score = (
            logit
            if target_class == 1
            else -logit
        )

        score.backward()

        if self.activations is None:
            raise RuntimeError(
                "Grad-CAM aktyvacijos neužfiksuotos."
            )

        if self.gradients is None:
            raise RuntimeError(
                "Grad-CAM gradientai neužfiksuoti."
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

        cam = F.relu(
            cam
        )

        cam = F.interpolate(
            cam,
            size=(
                DENSENET_IMAGE_SIZE,
                DENSENET_IMAGE_SIZE,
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
            cam = torch.zeros_like(
                cam
            )

        probability = torch.sigmoid(
            logit.detach()
        ).item()

        return (
            cam.cpu().numpy(),
            float(probability),
        )


# ============================================================
# PAGRINDINIS DI PIPELINE
# ============================================================

class HumerusAIPipeline:
    def __init__(self):

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

        # Užkrauname visus naudojamus modelius vieną kartą
        self.densenet = self._load_densenet()

        self.faster_rcnn = self._load_faster_rcnn()

        self.anatomy_model = self._load_anatomy_model()

        # DenseNet preprocessing
        self.transform = transforms.Compose(
            [
                ResizeWithPadding(
                    DENSENET_IMAGE_SIZE
                ),

                transforms.ToTensor(),

                transforms.Normalize(
                    mean=IMAGENET_MEAN,
                    std=IMAGENET_STD,
                ),
            ]
        )

        # Grad-CAM naudojamas su tuo pačiu DenseNet161
        self.gradcam = GradCAM(
            self.densenet,
            self._get_gradcam_layer(),
        )

    # ========================================================
    # DENSENET161
    # ========================================================

    def _build_densenet(
        self,
    ) -> nn.Module:

        model = densenet161(
            weights=None
        )

        in_features = (
            model.classifier.in_features
        )

        model.classifier = nn.Linear(
            in_features,
            1,
        )

        return model

    def _load_densenet(
        self,
    ) -> nn.Module:

        if not DENSENET_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"DenseNet modelis nerastas: "
                f"{DENSENET_MODEL_PATH}"
            )

        checkpoint = torch.load(
            DENSENET_MODEL_PATH,
            map_location=self.device,
            weights_only=False,
        )

        model = self._build_densenet()

        if (
            isinstance(checkpoint, dict)
            and "model_state_dict" in checkpoint
        ):
            state_dict = checkpoint[
                "model_state_dict"
            ]

        else:
            state_dict = checkpoint

        if not isinstance(
            state_dict,
            dict,
        ):
            raise RuntimeError(
                "Neatpažintas DenseNet checkpoint formatas."
            )

        clean_state_dict = {}

        for key, value in state_dict.items():

            if key.startswith(
                "module."
            ):
                key = key[
                    len("module.") :
                ]

            clean_state_dict[
                key
            ] = value

        model.load_state_dict(
            clean_state_dict,
            strict=True,
        )

        model = model.to(
            self.device
        )

        model.eval()

        return model

    # ========================================================
    # FASTER R-CNN
    # ========================================================

    def _build_faster_rcnn(
        self,
    ):

        weights = (
            FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        )

        model = (
            torchvision
            .models
            .detection
            .fasterrcnn_resnet50_fpn(
                weights=weights,
                min_size=FASTER_RCNN_IMAGE_SIZE,
                max_size=FASTER_RCNN_IMAGE_SIZE,
                box_detections_per_img=100,
            )
        )

        in_features = (
            model
            .roi_heads
            .box_predictor
            .cls_score
            .in_features
        )

        # 0 = background
        # 1 = fracture
        model.roi_heads.box_predictor = (
            FastRCNNPredictor(
                in_features,
                2,
            )
        )

        return model

    def _load_faster_rcnn(
        self,
    ):

        if not FASTER_RCNN_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Faster R-CNN modelis nerastas: "
                f"{FASTER_RCNN_MODEL_PATH}"
            )

        checkpoint = torch.load(
            FASTER_RCNN_MODEL_PATH,
            map_location=self.device,
            weights_only=False,
        )

        if (
            not isinstance(
                checkpoint,
                dict,
            )
            or "model_state_dict"
            not in checkpoint
        ):
            raise RuntimeError(
                "Faster R-CNN checkpoint neturi model_state_dict."
            )

        model = self._build_faster_rcnn()

        model.load_state_dict(
            checkpoint[
                "model_state_dict"
            ],
            strict=True,
        )

        model = model.to(
            self.device
        )

        model.eval()

        return model

    # ========================================================
    # ANATOMY YOLOV8-SEG V2
    # ========================================================

    def _load_anatomy_model(
        self,
    ):

        if not ANATOMY_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Anatomijos modelis nerastas: "
                f"{ANATOMY_MODEL_PATH}"
            )

        # Ultralytics pats užkrauna mūsų best.pt
        model = YOLO(
            str(
                ANATOMY_MODEL_PATH
            )
        )

        return model

    # ========================================================
    # GRAD-CAM LAYER
    # ========================================================

    def _get_gradcam_layer(
        self,
    ):

        if GRADCAM_LAYER == "denseblock4":
            return (
                self.densenet
                .features
                .denseblock4
            )

        if GRADCAM_LAYER == "denseblock3":
            return (
                self.densenet
                .features
                .denseblock3
            )

        if GRADCAM_LAYER == "denseblock2":
            return (
                self.densenet
                .features
                .denseblock2
            )

        if GRADCAM_LAYER == "norm5":
            return (
                self.densenet
                .features
                .norm5
            )

        raise ValueError(
            f"Nežinomas Grad-CAM sluoksnis: "
            f"{GRADCAM_LAYER}"
        )

    # ========================================================
    # DENSENET VAIZDO PARUOŠIMAS
    # ========================================================

    def _prepare_image(
        self,
        image_path: str,
    ) -> tuple[
        np.ndarray,
        torch.Tensor,
    ]:

        with Image.open(
            image_path
        ) as image:

            image = image.convert(
                "RGB"
            )

            display_image = (
                ResizeWithPadding(
                    DENSENET_IMAGE_SIZE
                )(
                    image
                )
            )

            tensor = (
                self.transform(
                    image
                )
                .unsqueeze(0)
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

        tensor = tensor.to(
            self.device
        )

        return (
            display_array,
            tensor,
        )

    # ========================================================
    # DENSENET KLASIFIKACIJA
    # ========================================================

    def classify(
        self,
        image_path: str,
    ) -> dict:

        _, tensor = (
            self._prepare_image(
                image_path
            )
        )

        with torch.no_grad():

            logit = self.densenet(
                tensor
            ).reshape(-1)[0]

            probability = (
                torch.sigmoid(
                    logit
                )
                .item()
            )

        fracture_detected = (
            probability
            >= DENSENET_THRESHOLD
        )

        return {
            "fracture_detected":
                fracture_detected,

            "fracture_probability":
                probability,

            "classification_threshold":
                DENSENET_THRESHOLD,
        }

    # ========================================================
    # GRAD-CAM VIZUALIZACIJA
    # ========================================================

    def generate_gradcam(
        self,
        image_path: str,
        output_path: str,
    ) -> str:

        display_image, tensor = (
            self._prepare_image(
                image_path
            )
        )

        cam, probability = (
            self.gradcam(
                tensor,
                target_class=1,
            )
        )

        heatmap = (
            plt.get_cmap(
                "jet"
            )(
                np.clip(
                    cam,
                    0.0,
                    1.0,
                )
            )[..., :3]
        )

        overlay = (
            0.58
            * display_image
            + 0.42
            * heatmap
        )

        overlay = np.clip(
            overlay,
            0.0,
            1.0,
        )

        output = Path(
            output_path
        )

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(11, 4),
        )

        axes[0].imshow(
            display_image
        )

        axes[0].set_title(
            "Rentgenograma"
        )

        axes[1].imshow(
            cam,
            cmap="jet",
            vmin=0.0,
            vmax=1.0,
        )

        axes[1].set_title(
            "Grad-CAM"
        )

        axes[2].imshow(
            overlay
        )

        axes[2].set_title(
            "Modelio dėmesio sritis"
        )

        for axis in axes:
            axis.axis(
                "off"
            )

        fig.suptitle(
            (
                f"DenseNet161 | "
                f"P(lūžis)={probability:.3f} | "
                f"sluoksnis={GRADCAM_LAYER}"
            ),
            fontsize=10,
        )

        fig.tight_layout()

        fig.savefig(
            output,
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(
            fig
        )

        return str(
            output
        )

    # ========================================================
    # FASTER R-CNN DETEKCIJA
    # ========================================================

    def detect_fracture(
        self,
        image_path: str,
    ) -> dict:

        with Image.open(
            image_path
        ) as image:

            image = image.convert(
                "RGB"
            )

            original_image = (
                image.copy()
            )

            image_tensor = (
                TF.to_tensor(
                    image
                )
                .to(
                    self.device
                )
            )

        with torch.no_grad():

            prediction = (
                self.faster_rcnn(
                    [image_tensor]
                )[0]
            )

        boxes = (
            prediction[
                "boxes"
            ]
            .detach()
            .cpu()
            .numpy()
        )

        scores = (
            prediction[
                "scores"
            ]
            .detach()
            .cpu()
            .numpy()
        )

        labels = (
            prediction[
                "labels"
            ]
            .detach()
            .cpu()
            .numpy()
        )

        keep = (
            (
                scores
                >= FASTER_RCNN_THRESHOLD
            )
            & (
                labels == 1
            )
        )

        boxes = boxes[
            keep
        ]

        scores = scores[
            keep
        ]

        best_score = (
            float(
                scores.max()
            )
            if len(scores) > 0
            else None
        )

        return {
            "boxes":
                boxes.tolist(),

            "scores":
                scores.tolist(),

            "best_score":
                best_score,

            "image":
                original_image,
        }

    # ========================================================
    # FASTER R-CNN VIZUALIZACIJA
    # ========================================================

    def generate_bounding_box(
        self,
        image_path: str,
        output_path: str,
    ) -> dict:

        detection = (
            self.detect_fracture(
                image_path
            )
        )

        image = (
            detection[
                "image"
            ]
            .copy()
        )

        draw = ImageDraw.Draw(
            image
        )

        boxes = detection[
            "boxes"
        ]

        scores = detection[
            "scores"
        ]

        for box, score in zip(
            boxes,
            scores,
        ):

            x1, y1, x2, y2 = (
                box
            )

            draw.rectangle(
                [
                    x1,
                    y1,
                    x2,
                    y2,
                ],
                outline="red",
                width=4,
            )

            text = (
                f"Fracture {score:.2f}"
            )

            draw.text(
                (
                    x1 + 4,
                    max(
                        0,
                        y1 - 16,
                    ),
                ),
                text,
                fill="red",
            )

        output = Path(
            output_path
        )

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        image.save(
            output
        )

        return {
            "output_path":
                str(output),

            "boxes":
                boxes,

            "scores":
                scores,

            "best_score":
                detection[
                    "best_score"
                ],
        }
        # ========================================================
    # ANATOMY YOLOV8-SEG PREDICTION
    # ========================================================

    def predict_anatomy(
        self,
        image_path: str,
    ) -> dict:

        result = self.anatomy_model.predict(
            source=image_path,
            imgsz=ANATOMY_IMAGE_SIZE,
            conf=ANATOMY_CONFIDENCE,
            device=0
            if torch.cuda.is_available()
            else "cpu",
            verbose=False,
            retina_masks=True,
        )[0]

        polygons_by_zone = {
            "Proximal": [],
            "Shaft": [],
            "Distal": [],
        }

        confidences_by_zone = {
            "Proximal": [],
            "Shaft": [],
            "Distal": [],
        }

        if (
            result.masks is None
            or result.boxes is None
            or len(result.boxes) == 0
        ):
            return {
                "polygons_by_zone": polygons_by_zone,
                "confidences_by_zone": confidences_by_zone,
                "zones_detected": [],
            }

        classes = (
            result.boxes.cls
            .detach()
            .cpu()
            .numpy()
            .astype(int)
        )

        confidences = (
            result.boxes.conf
            .detach()
            .cpu()
            .numpy()
        )

        polygons = result.masks.xy

        for class_id, confidence, polygon in zip(
            classes,
            confidences,
            polygons,
        ):
            if class_id not in ANATOMY_CLASS_NAMES:
                continue

            zone = ANATOMY_CLASS_NAMES[
                class_id
            ]

            polygons_by_zone[
                zone
            ].append(
                np.asarray(
                    polygon,
                    dtype=float,
                )
            )

            confidences_by_zone[
                zone
            ].append(
                float(confidence)
            )

        zones_detected = [
            zone
            for zone, polygons
            in polygons_by_zone.items()
            if len(polygons) > 0
        ]

        return {
            "polygons_by_zone":
                polygons_by_zone,

            "confidences_by_zone":
                confidences_by_zone,

            "zones_detected":
                zones_detected,
        }


    # ========================================================
    # ANATOMY VIZUALIZACIJA
    # ========================================================

    def generate_anatomy_visualization(
        self,
        image_path: str,
        output_path: str,
    ) -> dict:

        anatomy = self.predict_anatomy(
            image_path
        )

        with Image.open(
            image_path
        ) as image:

            image = image.convert(
                "RGB"
            )

            base = image.copy()

        overlay = Image.new(
            "RGBA",
            base.size,
            (0, 0, 0, 0),
        )

        draw = ImageDraw.Draw(
            overlay,
            "RGBA",
        )

        # Spalvas naudojame tik tam,
        # kad gydytojui būtų lengva atskirti zonas.
        zone_colors = {
            "Proximal": (
                0,
                170,
                255,
                85,
            ),

            "Shaft": (
                255,
                190,
                0,
                85,
            ),

            "Distal": (
                80,
                200,
                120,
                85,
            ),
        }

        outline_colors = {
            "Proximal": (
                0,
                140,
                255,
                255,
            ),

            "Shaft": (
                255,
                170,
                0,
                255,
            ),

            "Distal": (
                40,
                180,
                90,
                255,
            ),
        }

        polygons_by_zone = anatomy[
            "polygons_by_zone"
        ]

        confidences_by_zone = anatomy[
            "confidences_by_zone"
        ]

        for zone, polygons in (
            polygons_by_zone.items()
        ):

            for index, polygon in enumerate(
                polygons
            ):

                if (
                    polygon.ndim != 2
                    or polygon.shape[0] < 3
                ):
                    continue

                points = [
                    (
                        float(x),
                        float(y),
                    )
                    for x, y in polygon
                ]

                draw.polygon(
                    points,
                    fill=zone_colors[
                        zone
                    ],
                    outline=outline_colors[
                        zone
                    ],
                )

                confidence = None

                if (
                    index
                    < len(
                        confidences_by_zone[
                            zone
                        ]
                    )
                ):
                    confidence = (
                        confidences_by_zone[
                            zone
                        ][index]
                    )

                if confidence is not None:
                    label = (
                        f"{zone} "
                        f"{confidence:.2f}"
                    )
                else:
                    label = zone

                x_values = [
                    point[0]
                    for point in points
                ]

                y_values = [
                    point[1]
                    for point in points
                ]

                label_x = min(
                    x_values
                )

                label_y = max(
                    0,
                    min(y_values) - 16,
                )

                draw.text(
                    (
                        label_x,
                        label_y,
                    ),
                    label,
                    fill=outline_colors[
                        zone
                    ],
                )

        combined = Image.alpha_composite(
            base.convert("RGBA"),
            overlay,
        ).convert("RGB")

        output = Path(
            output_path
        )

        output.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        combined.save(
            output
        )

        return {
            "output_path":
                str(output),

            "zones_detected":
                anatomy[
                    "zones_detected"
                ],

            "polygons_by_zone":
                anatomy[
                    "polygons_by_zone"
                ],

            "confidences_by_zone":
                anatomy[
                    "confidences_by_zone"
                ],
        }

    # ========================================================
    # FUSION PAGALBINĖS KAUKĖS
    # ========================================================

    def _polygons_to_mask(
        self,
        width: int,
        height: int,
        polygons: list[np.ndarray],
    ) -> np.ndarray:

        canvas = Image.new(
            "L",
            (width, height),
            0,
        )

        draw = ImageDraw.Draw(
            canvas
        )

        for polygon in polygons:

            polygon = np.asarray(
                polygon,
                dtype=float,
            )

            if (
                polygon.ndim != 2
                or polygon.shape[0] < 3
            ):
                continue

            points = [
                (
                    float(x),
                    float(y),
                )
                for x, y in polygon
            ]

            draw.polygon(
                points,
                fill=1,
            )

        return np.asarray(
            canvas,
            dtype=np.uint8,
        ).astype(bool)

    def _boxes_to_mask(
        self,
        width: int,
        height: int,
        boxes: list,
    ) -> np.ndarray:

        mask = np.zeros(
            (height, width),
            dtype=bool,
        )

        for box in boxes:

            x1, y1, x2, y2 = box

            xa = max(
                0,
                min(
                    width - 1,
                    int(np.floor(x1)),
                ),
            )

            ya = max(
                0,
                min(
                    height - 1,
                    int(np.floor(y1)),
                ),
            )

            xb = max(
                0,
                min(
                    width,
                    int(np.ceil(x2)),
                ),
            )

            yb = max(
                0,
                min(
                    height,
                    int(np.ceil(y2)),
                ),
            )

            if xb <= xa or yb <= ya:
                continue

            mask[
                ya:yb,
                xa:xb,
            ] = True

        return mask

    # ========================================================
    # FUSION V2
    # ========================================================

    def fuse_zone(
        self,
        image_path: str,
        fracture_boxes: list,
        polygons_by_zone: dict,
    ) -> dict:

        with Image.open(
            image_path
        ) as image:

            width, height = image.size

        # Jei Faster R-CNN nerado bbox,
        # lūžio anatominės zonos nustatyti negalime.
        if len(fracture_boxes) == 0:

            return {
                "zone": None,
                "fusion_score": None,
                "scores": {
                    "Proximal": 0.0,
                    "Shaft": 0.0,
                    "Distal": 0.0,
                },
            }

        fracture_mask = self._boxes_to_mask(
            width,
            height,
            fracture_boxes,
        )

        fracture_area = int(
            fracture_mask.sum()
        )

        if fracture_area == 0:

            return {
                "zone": None,
                "fusion_score": None,
                "scores": {
                    "Proximal": 0.0,
                    "Shaft": 0.0,
                    "Distal": 0.0,
                },
            }

        zone_masks = {}

        for zone in (
            "Proximal",
            "Shaft",
            "Distal",
        ):

            zone_masks[zone] = (
                self._polygons_to_mask(
                    width,
                    height,
                    polygons_by_zone.get(
                        zone,
                        [],
                    ),
                )
            )

        # score(zone) =
        # area(fracture bbox union ∩ anatomy zone mask)
        # / area(fracture bbox union)
        scores = {}

        for zone in (
            "Proximal",
            "Shaft",
            "Distal",
        ):

            intersection = int(
                np.logical_and(
                    fracture_mask,
                    zone_masks[zone],
                ).sum()
            )

            scores[zone] = (
                float(intersection)
                / float(fracture_area)
            )

        proximal_score = scores[
            "Proximal"
        ]

        shaft_score = scores[
            "Shaft"
        ]

        distal_score = scores[
            "Distal"
        ]

        # Jei bbox nekerta nė vienos anatominės kaukės.
        if max(
            proximal_score,
            shaft_score,
            distal_score,
        ) <= 0.0:

            return {
                "zone": None,
                "fusion_score": 0.0,
                "scores": scores,
            }

        # Fusion V2:
        # Shaft pasirenkamas tik tada, kai jo persidengimas
        # aiškiai viršija geriausią Proximal / Distal
        # alternatyvą per užfiksuotą margin.
        #
        # Jei tik Shaft turi teigiamą persidengimą,
        # Shaft pasirenkamas tiesiogiai.

        non_shaft_best = max(
            proximal_score,
            distal_score,
        )

        if (
            shaft_score > 0.0
            and non_shaft_best == 0.0
        ):
            zone = "Shaft"

        elif (
            shaft_score
            > non_shaft_best
            + FUSION_SHAFT_MARGIN
        ):
            zone = "Shaft"

        else:
            zone = (
                "Proximal"
                if proximal_score
                >= distal_score
                else "Distal"
            )

        fusion_score = scores[
            zone
        ]

        return {
            "zone": zone,
            "fusion_score":
                float(fusion_score),

            "scores": {
                "Proximal":
                    float(proximal_score),

                "Shaft":
                    float(shaft_score),

                "Distal":
                    float(distal_score),
            },
        }

    # ========================================================
    # GALUTINĖ DI VIZUALIZACIJA GYDYTOJUI
    # ========================================================

    def generate_combined_result(
        self,
        image_path: str,
        output_path: str,
        fracture_boxes: list,
        fracture_scores: list,
        polygons_by_zone: dict,
        fusion_result: dict,
    ) -> dict:

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        zone = fusion_result.get("zone")
        fusion_score = fusion_result.get("fusion_score")
        zone_scores = fusion_result.get("scores", {})

        fig, ax = plt.subplots(figsize=(8, 10))
        ax.imshow(image)

        zone_colors = {
            "Proximal": "#00A6FF",
            "Shaft": "#FFB000",
            "Distal": "#2CBF6E",
        }

        for anatomy_zone in ("Proximal", "Shaft", "Distal"):
            for polygon in polygons_by_zone.get(anatomy_zone, []):
                polygon = np.asarray(polygon, dtype=float)

                if polygon.ndim != 2 or polygon.shape[0] < 3:
                    continue

                is_selected = anatomy_zone == zone

                ax.fill(
                    polygon[:, 0],
                    polygon[:, 1],
                    color=zone_colors[anatomy_zone],
                    alpha=0.28 if is_selected else 0.06,
                )

                ax.plot(
                    np.r_[polygon[:, 0], polygon[0, 0]],
                    np.r_[polygon[:, 1], polygon[0, 1]],
                    color=zone_colors[anatomy_zone],
                    linewidth=3.0 if is_selected else 1.2,
                )

        for index, box in enumerate(fracture_boxes):
            x1, y1, x2, y2 = [float(v) for v in box]

            score = (
                fracture_scores[index]
                if index < len(fracture_scores)
                else None
            )

            rectangle = plt.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                fill=False,
                edgecolor="#E53935",
                linewidth=3,
            )

            ax.add_patch(rectangle)

            label = "Galima lūžio vieta"

            if score is not None:
                label += f" | {score * 100:.1f}%"

            ax.text(
                x1,
                max(0, y1 - 10),
                label,
                color="white",
                fontsize=10,
                fontweight="bold",
                bbox={
                    "facecolor": "#E53935",
                    "alpha": 0.90,
                    "pad": 4,
                    "edgecolor": "none",
                },
            )

        if zone is None:
            title = "DI lokalizacijos rezultatas: anatominė zona nenustatyta"
        else:
            title = f"Preliminari lūžio zona: {zone}"

            if fusion_score is not None:
                title += f" | persidengimas {fusion_score * 100:.1f}%"

        ax.set_title(
            title,
            fontsize=14,
            fontweight="bold",
            pad=14,
        )

        score_lines = []

        for anatomy_zone in ("Proximal", "Shaft", "Distal"):
            score_value = zone_scores.get(anatomy_zone, 0.0)
            score_lines.append(
                f"{anatomy_zone}: {score_value * 100:.1f}%"
            )

        ax.text(
            0.5,
            -0.035,
            "BBox persidengimas su anatominėmis zonomis: "
            + " | ".join(score_lines),
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
        )

        ax.axis("off")
        fig.tight_layout()

        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)

        fig.savefig(
            output,
            dpi=180,
            bbox_inches="tight",
        )

        plt.close(fig)

        return {
            "output_path": str(output),
            "zone": zone,
            "fusion_score": fusion_score,
            "scores": zone_scores,
        }

