import ast
import io
import json
import time
import hashlib
from pathlib import Path
from urllib.parse import urlparse, urljoin

import requests
import numpy as np
import pandas as pd
from PIL import Image

APP = Path(__file__).resolve().parents[1]
TOOLS = APP / "deployment_tools"
DATA = TOOLS / "regression_data/TEST212"
OUTPUT = TOOLS / "integrated_regression_results_264865b744774ef5bb0d5042cbdc7c41_20261219_012220_565233"
API = "http://127.0.0.1:8000"

OUTPUT.mkdir(parents=True, exist_ok=True)

def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()

def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

manifest = read_json(
    DATA / "regression_data_manifest.json"
)

assert sha256(
    DATA / "selected_images.csv"
) == manifest["manifest_sha256"]

assert sha256(
    DATA / "reference_predictions.csv"
) == manifest["reference_sha256"]

selected = pd.read_csv(
    DATA / "selected_images.csv"
)

reference = pd.read_csv(
    DATA / "reference_predictions.csv"
).set_index("sha256")

assert len(selected) == len(reference) == 5
assert selected["sha256"].is_unique
assert reference.index.is_unique
assert set(selected["sha256"]) == set(reference.index)

source_path = (
    APP / "ai-service/test_api_regression_212.py"
)

assert sha256(source_path) == (
    manifest["source_script_sha256"]
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

required = {"normalize_zone", "to_bool"}

nodes = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in required
]

assert {node.name for node in nodes} == required

namespace = {"np": np, "pd": pd}

exec(
    compile(
        ast.Module(body=nodes, type_ignores=[]),
        str(source_path),
        "exec"
    ),
    namespace
)

normalize_zone = namespace["normalize_zone"]
to_bool = namespace["to_bool"]

# Discover the original multipart upload field.

upload_fields = set()

for node in ast.walk(tree):

    if isinstance(node, ast.Call):

        for keyword in node.keywords:

            if (
                keyword.arg == "files"
                and isinstance(keyword.value, ast.Dict)
            ):

                for key in keyword.value.keys:

                    if isinstance(key, ast.Constant):
                        upload_fields.add(key.value)

if not upload_fields:

    # Verify the field against the running API schema.

    schema_response = requests.get(
        API + "/openapi.json",
        timeout=30
    )

    schema_response.raise_for_status()
    schema = schema_response.json()

    body = schema["paths"]["/api/analyze"]["post"][
        "requestBody"
    ]["content"]["multipart/form-data"]["schema"]

    if "$ref" in body:

        body = schema["components"]["schemas"][
            body["$ref"].split("/")[-1]
        ]

    upload_fields = {
        name for name, value in body["properties"].items()
        if value.get("format") == "binary"
    }

assert len(upload_fields) == 1, upload_fields

upload_field = next(iter(upload_fields))

health_response = requests.get(
    API + "/health",
    timeout=30
)

health_response.raise_for_status()
health = health_response.json()

assert health["status"] == "ok"
assert health["version"] == "6.0"
assert health["integrityVerification"] is True

expected_methods = {
    "classifier": "MIX_B",
    "detector": "MIX_FULL_HYBRID",
    "anatomy": "MIX_E",
    "gradcam": "CAM_A",
    "zoneFusion": "Z08_FULL_EQUAL"
}

for key, value in expected_methods.items():
    assert health[key] == value

print("=" * 65)
print("11.93.5.4.4 - STANDALONE FASTAPI REGRESSION")
print("=" * 65)

print("Health check: PASS")
print("Reference integrity: PASS")
print("Selected images: 5")
print("Upload field:", upload_field)

rows = []

def find_visual_urls(value):

    found = set()

    if isinstance(value, dict):

        for item in value.values():
            found.update(find_visual_urls(item))

    elif isinstance(value, list):

        for item in value:
            found.update(find_visual_urls(item))

    elif isinstance(value, str):

        parsed = urlparse(value)

        if (
            parsed.path.startswith("/outputs/")
            and Path(parsed.path).suffix.lower()
            in (".png", ".jpg", ".jpeg")
        ):

            found.add(urljoin(API, value))

    return found

print("\n[1] API PREDICTIONS")

for _, case in selected.iterrows():

    case_id = case["case_id"]

    image_path = (
        DATA / case["relative_image_path"]
    ).resolve()

    assert image_path.is_relative_to(DATA.resolve())
    assert sha256(image_path) == case["sha256"]

    case_dir = OUTPUT / case_id
    case_dir.mkdir(exist_ok=True)

    old = reference.loc[case["sha256"]]

    start = time.perf_counter()

    mime = (
        "image/png"
        if image_path.suffix.lower() == ".png"
        else "image/jpeg"
    )

    with image_path.open("rb") as stream:

        response = requests.post(
            API + "/api/analyze",
            files={
                upload_field: (
                    image_path.name,
                    stream,
                    mime
                )
            },
            timeout=180
        )

    response.raise_for_status()

    elapsed = time.perf_counter() - start
    new = response.json()

    (case_dir / "api_response.json").write_text(
        json.dumps(new, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    probability_diff = abs(
        float(old["fracture_probability"])
        - float(new["fractureProbability"])
    )

    classification_match = (
        to_bool(old["pred_fracture"])
        == new["fractureDetected"]
    )

    zone_match = (
        normalize_zone(old["pred_zone"])
        == normalize_zone(new["detectedZone"])
    )

    evidence_match = (
        normalize_zone(old["zone_evidence"])
        == normalize_zone(new["zoneEvidence"])
    )

    old_bbox = old[
        ["bbox_x1", "bbox_y1", "bbox_x2", "bbox_y2"]
    ].to_numpy(dtype=float)

    new_bbox = new["boundingBox"]

    bbox_diff = None

    if np.isfinite(old_bbox).all() and new_bbox is not None:

        new_bbox = np.asarray(new_bbox, dtype=float)
        assert new_bbox.shape == (4,)

        bbox_diff = float(
            np.max(np.abs(old_bbox - new_bbox))
        )

        bbox_match = (
            bbox_diff <= manifest["bbox_tolerance"]
        )

    else:

        bbox_match = (
            np.isnan(old_bbox).all()
            and new_bbox is None
        )

    zone_differences = [
        abs(
            float(old[f"zone_{zone.lower()}_score"])
            - float(new["zoneScores"][zone])
        )
        for zone in ["Distal", "Proximal", "Shaft"]
    ]

    zone_score_diff = max(zone_differences)

    disagreement_diff = abs(
        float(old["model_disagreement"])
        - float(new["modelDisagreementScore"])
    )

    checks = {
        "classification_match": bool(classification_match),
        "zone_match": bool(zone_match),
        "evidence_match": bool(evidence_match),
        "bbox_match": bool(bbox_match),
        "probability_match": bool(
            probability_diff
            <= manifest["probability_tolerance"]
        ),
        "zone_scores_match": bool(
            np.isfinite(zone_differences).all()
            and zone_score_diff
            <= manifest["zone_score_tolerance"]
        ),
        "disagreement_match": bool(
            disagreement_diff
            <= manifest["probability_tolerance"]
        )
    }

    passed = all(checks.values())

    # Download and validate generated visualizations.

    visual_urls = sorted(find_visual_urls(new))

    visual_count = 0

    for index, url in enumerate(visual_urls, 1):

        parsed = urlparse(url)

        assert parsed.scheme == "http"
        assert parsed.hostname == "127.0.0.1"
        assert parsed.port == 8000

        visual = requests.get(
            url,
            timeout=30,
            allow_redirects=False
        )

        assert visual.status_code == 200

        with Image.open(io.BytesIO(visual.content)) as img:
            img.verify()

        with Image.open(io.BytesIO(visual.content)) as img:
            img.load()
            assert img.width > 0 and img.height > 0

        filename = (
            f"{index:02d}_"
            + Path(parsed.path).name
        )

        (case_dir / filename).write_bytes(
            visual.content
        )

        visual_count += 1

    visualization_pass = visual_count >= 4

    rows.append({
        "case_id": case_id,
        "sha256": case["sha256"],
        "gt_zone": case["gt_zone"],
        "probability_diff": probability_diff,
        "bbox_diff": bbox_diff,
        "zone_score_diff": zone_score_diff,
        "disagreement_diff": disagreement_diff,
        "api_seconds": elapsed,
        "visualizations": visual_count,
        "visualization_pass": visualization_pass,
        **checks,
        "passed": passed
    })

    print(
        case_id,
        "|", round(elapsed, 2), "s",
        "| regression:", "PASS" if passed else "FAIL",
        "| images:", visual_count,
        "|", "PASS" if visualization_pass else "FAIL"
    )

    if not passed:

        print(
            "FAILED:",
            ", ".join(
                key for key, value in checks.items()
                if not value
            )
        )

report = pd.DataFrame(rows)

report.to_csv(
    OUTPUT / "regression_results.csv",
    index=False
)

check_columns = list(checks.keys())

passed_checks = int(
    report[check_columns].sum().sum()
)

passed_cases = int(report["passed"].sum())

visual_cases = int(
    report["visualization_pass"].sum()
)

status = (
    "PASS"
    if passed_checks == 35 and visual_cases == 5
    else "FAIL"
)

summary = {
    "status": status,
    "cases_passed": passed_cases,
    "checks_passed": passed_checks,
    "total_checks": 35,
    "visualization_cases_passed": visual_cases,
    "visualizations_verified": int(
        report["visualizations"].sum()
    ),
    "mean_api_seconds": float(
        report["api_seconds"].mean()
    ),
    "clinical_validation_completed": False,
    "server_access_audit_pending": True
}

(OUTPUT / "regression_summary.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n[2] REGRESSION SUMMARY")

for column in check_columns:
    print(column, "|", int(report[column].sum()), "/ 5")

print("\n" + "=" * 65)
print("Cases passed:", passed_cases, "/ 5")
print("Checks passed:", passed_checks, "/ 35")
print("Visualization cases:", visual_cases, "/ 5")
print("Visualizations verified:", summary["visualizations_verified"])
print("Mean API time s:", round(summary["mean_api_seconds"], 2))
print("Server access audit: PENDING")
print("STATUS:", status)
print("=" * 65)

if status != "PASS":
    raise SystemExit(1)
