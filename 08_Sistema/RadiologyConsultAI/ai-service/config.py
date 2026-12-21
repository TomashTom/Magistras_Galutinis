from pathlib import Path


# Magistras_v2 šakninis katalogas
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ------------------------------------------------------------
# DenseNet161
# ------------------------------------------------------------

DENSENET_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "densenet161"
    / "mura_humerus_baseline_v1"
    / "best_model.pt"
)

DENSENET_THRESHOLD = 0.316162109375

DENSENET_IMAGE_SIZE = 320

GRADCAM_LAYER = "denseblock4"


# ------------------------------------------------------------
# Faster R-CNN
# ------------------------------------------------------------

FASTER_RCNN_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "faster_rcnn"
    / "fracture_faster_rcnn_resnet50_fpn_v1"
    / "best.pt"
)

FASTER_RCNN_THRESHOLD = 0.36

FASTER_RCNN_IMAGE_SIZE = 640


# ------------------------------------------------------------
# Anatomy YOLOv8-seg V2
# ------------------------------------------------------------

ANATOMY_MODEL_PATH = (
    PROJECT_ROOT
    / "models"
    / "anatomy_yolo"
    / "anatomy_yolov8s_seg_v2"
    / "weights"
    / "best.pt"
)

ANATOMY_CONFIDENCE = 0.25

ANATOMY_IMAGE_SIZE = 640


# Anatomy modelio klasių reikšmės
ANATOMY_CLASS_NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft",
}


# ------------------------------------------------------------
# Fusion
# ------------------------------------------------------------

FUSION_SHAFT_MARGIN = 0.27


# ------------------------------------------------------------
# Rezultatų katalogas
# ------------------------------------------------------------

OUTPUT_ROOT = (
    Path(__file__).resolve().parent
    / "outputs"
)

OUTPUT_ROOT.mkdir(
    parents=True,
    exist_ok=True
)