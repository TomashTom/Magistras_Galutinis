from __future__ import annotations

import shutil
import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, UploadFile
from fastapi.staticfiles import StaticFiles

from config import OUTPUT_ROOT
from pipeline import HumerusAIPipeline


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="RadiologyConsultAI AI Service"
)


app.mount(
    "/outputs",
    StaticFiles(directory=str(OUTPUT_ROOT)),
    name="outputs",
)


# ============================================================
# AI PIPELINE
# ============================================================

pipeline = HumerusAIPipeline()


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():
    return {
        "status": "ok",
        "device": str(pipeline.device),
    }


# ============================================================
# ANALYZE
# ============================================================

@app.post("/api/analyze")
async def analyze(
    file: UploadFile = File(...)
):
    # --------------------------------------------------------
    # FILE VALIDATION
    # --------------------------------------------------------

    suffix = Path(
        file.filename or "image.png"
    ).suffix.lower()

    if suffix not in {
        ".png",
        ".jpg",
        ".jpeg",
    }:
        return {
            "error": "Nepalaikomas vaizdo formatas."
        }


    # --------------------------------------------------------
    # ANALYSIS ID / OUTPUT DIRECTORY
    # --------------------------------------------------------

    analysis_id = uuid.uuid4().hex

    analysis_output_dir = (
        OUTPUT_ROOT
        / analysis_id
    )

    analysis_output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )


    # --------------------------------------------------------
    # OUTPUT FILES
    # --------------------------------------------------------

    gradcam_output_path = (
        analysis_output_dir
        / "gradcam.png"
    )

    bbox_output_path = (
        analysis_output_dir
        / "fracture_bbox.png"
    )

    anatomy_output_path = (
        analysis_output_dir
        / "anatomy_zones.png"
    )

    combined_output_path = (
        analysis_output_dir
        / "combined_result.png"
    )


    # --------------------------------------------------------
    # OUTPUT URLS
    # --------------------------------------------------------

    gradcam_url = (
        f"http://127.0.0.1:8000/"
        f"outputs/{analysis_id}/gradcam.png"
    )

    bbox_url = (
        f"http://127.0.0.1:8000/"
        f"outputs/{analysis_id}/fracture_bbox.png"
    )

    anatomy_url = (
        f"http://127.0.0.1:8000/"
        f"outputs/{analysis_id}/anatomy_zones.png"
    )

    combined_url = (
        f"http://127.0.0.1:8000/"
        f"outputs/{analysis_id}/combined_result.png"
    )


    # --------------------------------------------------------
    # TEMPORARY INPUT FILE
    # --------------------------------------------------------

    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=suffix,
    ) as temp_file:

        shutil.copyfileobj(
            file.file,
            temp_file,
        )

        temp_path = Path(
            temp_file.name
        )


    try:

        # ====================================================
        # 1. DENSENET161
        # ====================================================

        classification = pipeline.classify(
            str(temp_path)
        )

        classification_fracture_detected = (
            classification[
                "fracture_detected"
            ]
        )


        # ====================================================
        # 2. GRAD-CAM
        # ====================================================

        pipeline.generate_gradcam(
            str(temp_path),
            str(gradcam_output_path),
        )


        # ====================================================
        # DEFAULT VALUES
        # ====================================================

        detection_confidence = None

        detected_zone = None

        fusion_score = None


        returned_bbox_url = None

        returned_anatomy_url = None

        returned_combined_url = None


        fracture_boxes = []

        fracture_scores = []


        anatomy_polygons = {
            "Proximal": [],
            "Shaft": [],
            "Distal": [],
        }


        # ====================================================
        # 3. FASTER R-CNN
        #
        # SVARBU:
        # dabar vykdomas VISADA,
        # nepriklausomai nuo DenseNet rezultato.
        # ====================================================

        detection = pipeline.generate_bounding_box(
            str(temp_path),
            str(bbox_output_path),
        )

        fracture_boxes = detection[
            "boxes"
        ]

        fracture_scores = detection[
            "scores"
        ]

        detection_confidence = detection[
            "best_score"
        ]


        detector_fracture_detected = (
            len(fracture_boxes) > 0
        )


        if detector_fracture_detected:
            returned_bbox_url = bbox_url


        # ====================================================
        # 4. ANATOMY YOLOV8-SEG V2
        #
        # Taip pat vykdomas VISADA.
        # ====================================================

        anatomy = (
            pipeline.generate_anatomy_visualization(
                str(temp_path),
                str(anatomy_output_path),
            )
        )

        anatomy_polygons = anatomy[
            "polygons_by_zone"
        ]


        if len(
            anatomy["zones_detected"]
        ) > 0:

            returned_anatomy_url = (
                anatomy_url
            )


        # ====================================================
        # 5. FUSION V2
        #
        # Fusion gali būti skaičiuojamas visada.
        # Jei bbox nėra, pipeline grąžins
        # zone=None / fusion_score=None.
        # ====================================================

        fusion = pipeline.fuse_zone(
            str(temp_path),
            fracture_boxes,
            anatomy_polygons,
        )

        detected_zone = fusion[
            "zone"
        ]

        fusion_score = fusion[
            "fusion_score"
        ]


        # ====================================================
        # 6. COMBINED VISUALIZATION
        #
        # Galutinis vaizdas generuojamas tada,
        # kai Faster R-CNN aptiko bent vieną bbox.
        # ====================================================

        if detector_fracture_detected:

            pipeline.generate_combined_result(
                str(temp_path),
                str(combined_output_path),
                fracture_boxes,
                fracture_scores,
                anatomy_polygons,
                fusion,
            )

            returned_combined_url = (
                combined_url
            )


        # ====================================================
        # MODEL DISAGREEMENT
        # ====================================================

        model_disagreement = (
            classification_fracture_detected
            != detector_fracture_detected
        )


        # ====================================================
        # RESPONSE
        # ====================================================

        return {

            # ------------------------------------------------
            # DenseNet rezultatas
            # ------------------------------------------------

            "fractureDetected":
                classification[
                    "fracture_detected"
                ],

            "fractureProbability":
                classification[
                    "fracture_probability"
                ],

            "classificationThreshold":
                classification[
                    "classification_threshold"
                ],


            # ------------------------------------------------
            # Papildoma informacija apie atskirus modelius
            # ------------------------------------------------

            "classificationFractureDetected":
                classification_fracture_detected,

            "detectorFractureDetected":
                detector_fracture_detected,

            "modelDisagreement":
                model_disagreement,


            # ------------------------------------------------
            # Localization / Fusion
            # ------------------------------------------------

            "detectedZone":
                detected_zone,

            "detectionConfidence":
                detection_confidence,

            "fusionScore":
                fusion_score,


            # ------------------------------------------------
            # Model version
            # ------------------------------------------------

            "modelVersion":
                (
                    "DenseNet161-mura_humerus_baseline_v1"
                    " + FasterRCNN-ResNet50-FPN-v1"
                    " + AnatomyYOLOv8-seg-V2"
                    " + FusionV2"
                ),


            # ------------------------------------------------
            # Visualizations
            # ------------------------------------------------

            "gradCamPath":
                gradcam_url,

            "boundingBoxPath":
                returned_bbox_url,

            "anatomyMaskPath":
                returned_anatomy_url,

            "combinedResultPath":
                returned_combined_url,
        }


    finally:

        temp_path.unlink(
            missing_ok=True
        )