import logging
import shutil
import tempfile
import uuid

from pathlib import Path
from contextlib import asynccontextmanager

from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.encoders import jsonable_encoder

from fusion_v6_adapter import FusionV6Pipeline
from fusion_v6_visualization import generate_visualizations


# ============================================================
# CONFIGURATION
# ============================================================

SERVICE_ROOT = Path(__file__).resolve().parent

OUTPUT_ROOT = SERVICE_ROOT / "outputs_v6"

OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

BASE_URL = "http://127.0.0.1:8000"

logger = logging.getLogger("fusion_v6")

pipeline = None


# ============================================================
# APPLICATION LIFECYCLE
# ============================================================

@asynccontextmanager
async def lifespan(app):

    global pipeline

    pipeline = FusionV6Pipeline()

    try:

        print("Loading Full Fusion V6 models...")

        pipeline.engine.load_models()

        print("Full Fusion V6 ready.")

        yield

    finally:

        pipeline.close()


app = FastAPI(
    title="RadiologyConsultAI - Full Fusion V6",
    version="6.0",
    lifespan=lifespan
)

app.mount(
    "/outputs",
    StaticFiles(directory=str(OUTPUT_ROOT)),
    name="outputs"
)


# ============================================================
# HEALTH
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "device": pipeline.device,
        "version": "6.0",
        "pipeline": "FUSION_V6_STANDARD",
        "classifier": "MIX_B",
        "detector": "MIX_FULL_HYBRID",
        "anatomy": "MIX_E",
        "gradcam": "CAM_A",
        "zoneFusion": "Z08_FULL_EQUAL",
        "integrityVerification": pipeline.engine.verify_hashes,
        "clinicalValidationCompleted": False
    }


# ============================================================
# ANALYSIS
# ============================================================

@app.post("/api/analyze")
def analyze(file: UploadFile = File(...)):

    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in {".png", ".jpg", ".jpeg"}:

        raise HTTPException(
            status_code=400,
            detail="Nepalaikomas vaizdo formatas."
        )

    analysis_id = uuid.uuid4().hex

    output_dir = OUTPUT_ROOT / analysis_id

    temp_path = None

    try:

        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=suffix
        ) as temp:

            shutil.copyfileobj(file.file, temp)

            temp_path = Path(temp.name)

        try:

            with Image.open(temp_path) as image:
                image.verify()

        except (UnidentifiedImageError, OSError):

            raise HTTPException(
                status_code=400,
                detail="Netinkamas vaizdo failas."
            )

        # ----------------------------------------------------
        # FULL FUSION V6
        # ----------------------------------------------------

        result = pipeline.analyze(temp_path)

        # ----------------------------------------------------
        # VISUALIZATIONS
        # ----------------------------------------------------

        paths = generate_visualizations(
            temp_path,
            result,
            output_dir
        )

        def artifact_url(key):

            path = paths.get(key)

            if path is None:
                return None

            return (
                f"{BASE_URL}/outputs/"
                f"{analysis_id}/{path.name}"
            )

        # ----------------------------------------------------
        # RESPONSE
        # ----------------------------------------------------

        response = {

            "analysisId": analysis_id,

            # Classification

            "fractureDetected":
                result["fractureDetected"],

            "fractureProbability":
                result["fracture_probability"],

            "classificationThreshold":
                result["classification_threshold"],

            "classificationMargin":
                result["classification_margin"],

            "classificationFractureDetected":
                result["fractureDetected"],

            # Localization

            "detectorFractureDetected": None,

            "localizationAvailable":
                result["localization_available"],

            "localizationEvidenceStatus":
                result["localization_evidence_status"],

            "detectionConfidence":
                result["detection_confidence"],

            "detectorCandidateCount":
                result["detector_candidate_count"],

            "boundingBox":
                result["bbox"],

            "boundingBoxCoordinateFrame":
                result["bbox_coordinate_frame"],

            # Anatomical zone

            "detectedZone":
                result["detected_zone"],

            "zoneEvidence":
                result["zone_evidence"],

            "zoneConfidence":
                result["zone_confidence"],

            "zoneMargin":
                result["zone_margin"],

            "zoneScores":
                result["zone_scores"],

            "fusionScore":
                result["zone_confidence"]
                if result["fractureDetected"]
                else None,

            # Model disagreement

            "modelDisagreement": None,

            "modelDisagreementScore":
                result["model_disagreement"],

            "individualClassifierProbabilities":
                result["individual_classifier_probabilities"],

            "detectorConsensus":
                result["detector_consensus"],

            "gradCamDetectorAgreement":
                result["gradcam_detector_agreement"],

            # Component availability

            "anatomyAvailable":
                result["anatomy_available"],

            "gradCamAvailable":
                result["gradcam_available"],

            "gradCamPoints":
                result["gradcam_points"],

            # Methods

            "modelVersion":
                "Full Fusion V6.0",

            "classifierMethod":
                result["classifier_method"],

            "detectorMethod":
                result["detector_method"],

            "anatomyMethod":
                result["anatomy_method"],

            "gradCamMethod":
                result["gradcam_method"],

            "zoneMethod":
                result["zone_method"],

            # Timing

            "timing":
                result["timing"],

            # Safety and limitations

            "automaticDiagnosticOverride":
                result["automatic_diagnostic_override"],

            "clinicalValidationCompleted":
                result["clinical_validation_completed"],

            # Visualization paths

            "gradCamPath":
                artifact_url("gradCamPath"),

            "boundingBoxPath":
                artifact_url("boundingBoxPath"),

            "anatomyMaskPath":
                artifact_url("anatomyMaskPath"),

            "combinedResultPath":
                artifact_url("combinedResultPath")
        }

        return jsonable_encoder(response)

    except HTTPException:

        shutil.rmtree(output_dir, ignore_errors=True)

        raise

    except Exception:

        shutil.rmtree(output_dir, ignore_errors=True)

        logger.exception("Fusion V6 analysis failed")

        raise HTTPException(
            status_code=500,
            detail="Fusion V6 analysis failed."
        )

    finally:

        if temp_path is not None:

            temp_path.unlink(missing_ok=True)

        file.file.close()

