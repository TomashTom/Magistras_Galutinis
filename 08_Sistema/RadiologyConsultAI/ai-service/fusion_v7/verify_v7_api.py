import sys
import json

from pathlib import Path
from urllib.parse import urlparse
from io import BytesIO

import pandas as pd
from PIL import Image
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main_v7 import app

v7 = Path(sys.argv[1]).resolve()

manifest = pd.read_csv(
    v7 / "results/test1016_inference/inference_manifest_1016.csv"
)

predictions = pd.read_csv(
    v7 / "results/test1016_frozen_predictions/test1016_frozen_predictions.csv"
)

predictions = predictions[
    predictions.candidate.eq("V7_K5_ABCD_HGB")
]

data = manifest.merge(
    predictions,
    on=["sha256", "source", "cohort"],
    validate="one_to_one"
)

assert len(data) == 1016

samples = (
    data.assign(
        distance=(data.fracture_score - 0.30).abs()
    )
    .sort_values("distance")
    .groupby("pred_fracture")
    .head(3)
)

assert len(samples) == 6

records = []

with TestClient(app) as client:

    health = client.get("/health")
    assert health.status_code == 200

    health = health.json()

    assert health["version"] == "7.0"
    assert health["diagnosticMethod"] == "V7_K5_ABCD_HGB"

    print("V7 HEALTH: PASS")
    print(json.dumps(health, indent=2))

    for row in samples.itertuples(index=False):

        path = Path(row.image_path)

        with path.open("rb") as f:

            response = client.post(
                "/api/analyze",
                files={
                    "file": (
                        path.name,
                        f,
                        "image/png" if path.suffix.lower() == ".png"
                        else "image/jpeg"
                    )
                }
            )

        assert response.status_code == 200, response.text

        result = response.json()

        assert result["diagnosticMethod"] == "V7_K5_ABCD_HGB"
        assert result["modelVersion"] == "Full Fusion V7.0"
        assert result["diagnosticThreshold"] == 0.30
        assert result["featureCount"] == 84

        assert abs(
            result["diagnosticScore"] - row.fracture_score
        ) <= 1e-6

        assert result["fractureDetected"] == bool(
            row.pred_fracture
        )

        assert result["clinicalValidationCompleted"] is False
        assert result["researchOnly"] is True

        artifacts = []

        for key in [
            "gradCamPath",
            "boundingBoxPath",
            "anatomyMaskPath",
            "combinedResultPath"
        ]:

            url = result.get(key)

            if url is None:
                continue

            artifact = client.get(urlparse(url).path)

            assert artifact.status_code == 200, key

            with Image.open(BytesIO(artifact.content)) as image:
                image.verify()

            artifacts.append(key)

        assert "combinedResultPath" in artifacts

        records.append({
            "sha256": row.sha256,
            "score": result["diagnosticScore"],
            "decision": result["fractureDetected"],
            "artifacts_verified": artifacts,
            "analysis_id": result["analysisId"]
        })

        print(
            row.sha256[:12],
            "| API: PASS",
            "| Score:", round(result["diagnosticScore"], 6),
            "| Artifacts:", len(artifacts),
            flush=True
        )

    invalid = client.post(
        "/api/analyze",
        files={"file": ("invalid.txt", b"invalid", "text/plain")}
    )

    assert invalid.status_code == 400

report = {
    "stage": "V7.54.2",
    "status": "PASS",
    "images_checked": len(records),
    "api_decision_mismatches": 0,
    "visualization_files_verified": sum(
        len(r["artifacts_verified"]) for r in records
    ),
    "invalid_file_rejected": True,
    "clinical_validation_completed": False,
    "details": records
}

out = Path(__file__).with_name("api_regression_report.json")
out.write_text(json.dumps(report, indent=2), encoding="utf-8")

print("\n=== V7.54.2 RESULT ===")
print(json.dumps(report, indent=2))
