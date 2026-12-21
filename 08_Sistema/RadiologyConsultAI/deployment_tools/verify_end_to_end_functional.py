import json
import hashlib
import math
import os
import subprocess
import urllib.request

from pathlib import Path
from datetime import datetime
from urllib.parse import urlsplit
from io import BytesIO
from PIL import Image

APP = Path.cwd().resolve()
TOOLS = APP / "deployment_tools"
SERVICE = APP / "ai-service"
WEBROOT = APP / "RadiologyConsultAI.Web" / "wwwroot"

def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8-sig")
    )

def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def same_hash(actual, expected):
    return actual.lower() == expected.lower()

class NoRedirect(urllib.request.HTTPRedirectHandler):

    def redirect_request(self, *args, **kwargs):
        return None

opener = urllib.request.build_opener(
    urllib.request.ProxyHandler({}),
    NoRedirect()
)

print("=" * 65)
print("11.93.9.6.5.2.8 - FINAL END-TO-END VERIFICATION")
print("=" * 65)

print("\n[1] EVIDENCE INTEGRITY")

state_path = APP / "system_runtime/system_processes.json"
sql_path = TOOLS / "end_to_end_sql_inspection.json"

diagnostic_path = (
    TOOLS / "end_to_end_artifact_path_diagnostics.json"
)

regression_path = (
    TOOLS / "integrated_fastapi_regression_verification.json"
)

runtime_path = (
    TOOLS / "integrated_system_runtime_verification.json"
)

preparation_path = (
    TOOLS /
    "end_to_end_test_preparation_20261219_012507.json"
)

state = read_json(state_path)
sql = read_json(sql_path)
diagnostic = read_json(diagnostic_path)
regression = read_json(regression_path)
runtime = read_json(runtime_path)
preparation = read_json(preparation_path)

require(
    state["status"] == "RUNNING"
    and state["runtime_guard_active"] is True,
    "System is not running with active protection."
)

require(
    sql["status"] == "INSPECTION_COMPLETE"
    and diagnostic["status"] == "DIAGNOSTICS_COMPLETE"
    and regression["status"] == "PASS"
    and runtime["status"] == "PASS"
    and preparation["status"] == "PREPARED",
    "Required evidence is incomplete."
)

session_id = state["guarded_session_id"]
registry_hash = sha256(state_path)

for report in (
    sql, diagnostic, regression,
    runtime, preparation
):

    require(
        report["guarded_session_id"] == session_id,
        "Evidence session mismatch."
    )

    require(
        same_hash(
            registry_hash,
            report["active_registry_sha256"]
        ),
        "Evidence registry mismatch."
    )

require(
    same_hash(
        sha256(sql_path),
        diagnostic["sql_inspection_sha256"]
    ),
    "SQL inspection integrity mismatch."
)

require(
    same_hash(
        sha256(regression_path),
        diagnostic["integrated_regression_sha256"]
    ),
    "Regression evidence integrity mismatch."
)

require(
    same_hash(
        sha256(regression_path),
        preparation["integrated_regression_report_sha256"]
    ),
    "Preparation evidence integrity mismatch."
)

session_path = (
    TOOLS / "guarded_sessions" /
    session_id / "session.json"
)

session_hash = sha256(session_path)
session = read_json(session_path)

require(
    session["status"] == "STARTING"
    and session["guard_installed"] is True
    and session["process_id"] == state["api_listener_pid"],
    "Invalid active guarded session."
)

require(
    same_hash(
        session_hash,
        regression["guarded_session_sha256"]
    ),
    "Guarded session integrity mismatch."
)

print("Evidence chain: PASS")
print("Active guarded session: PASS")

print("\n[2] MEDICAL IMAGE INTEGRITY")

require(
    sql["patient_id"] == 6
    and sql["medical_case_id"] == 5,
    "Unexpected test case."
)

require(
    len(sql["medical_images"]) == 1,
    "Unexpected medical image count."
)

image_record = sql["medical_images"][0]
analysis = sql["ai_analysis"]

require(
    analysis["MedicalImageId"] == image_record["Id"]
    and analysis["MedicalCaseId"] == 5,
    "Stored analysis relationship mismatch."
)

original = Path(preparation["image_path"]).resolve()

uploaded = (
    WEBROOT / image_record["FilePath"].lstrip("/")
).resolve()

require(
    original.is_relative_to(APP)
    and uploaded.is_relative_to(WEBROOT.resolve()),
    "Image path outside standalone application."
)

image_hash = sha256(original)

require(
    image_hash
    == sha256(uploaded)
    == preparation["image_sha256"],
    "Uploaded image integrity mismatch."
)

manifest_path = (
    TOOLS / "regression_data" / "TEST212" /
    "regression_data_manifest.json"
)

def walk_objects(value):

    if isinstance(value, dict):

        yield value

        for child in value.values():
            yield from walk_objects(child)

    elif isinstance(value, list):

        for child in value:
            yield from walk_objects(child)

manifest_matches = [
    item for item in walk_objects(read_json(manifest_path))
    if item.get("case_id") == "CASE_01"
    and str(item.get("sha256", "")).lower()
        == image_hash.lower()
]

require(
    len(manifest_matches) == 1,
    "Regression manifest identity mismatch."
)

print("CASE_01 manifest: PASS")
print("Uploaded image SHA256: PASS")
print("Medical case-image-analysis relationship: PASS")

print("\n[3] SQL AND FASTAPI PREDICTION EQUIVALENCE")

response_path = Path(
    diagnostic["regression_response_path"]
).resolve()

results_dir = Path(
    regression["results_directory"]
).resolve()

require(
    results_dir.is_relative_to(TOOLS.resolve())
    and response_path.is_relative_to(results_dir),
    "Unexpected regression response location."
)

require(
    same_hash(
        sha256(response_path),
        diagnostic["regression_response_sha256"]
    ),
    "Regression response integrity mismatch."
)

response = read_json(response_path)

mapping = {
    "FractureDetected": "fractureDetected",
    "FractureProbability": "fractureProbability",
    "ClassificationThreshold": "classificationThreshold",
    "ClassificationFractureDetected": "classificationFractureDetected",
    "DetectorFractureDetected": "detectorFractureDetected",
    "DetectionConfidence": "detectionConfidence",
    "DetectedZone": "detectedZone",
    "ZoneEvidence": "zoneEvidence",
    "ZoneConfidence": "zoneConfidence",
    "ZoneMargin": "zoneMargin",
    "ModelDisagreement": "modelDisagreement",
    "ModelDisagreementScore": "modelDisagreementScore",
    "ZoneMethod": "zoneMethod"
}

comparisons = []

for sql_key, api_key in mapping.items():

    require(
        sql_key in analysis and api_key in response,
        f"Missing prediction field: {sql_key}"
    )

    a = analysis[sql_key]
    b = response[api_key]

    if (
        type(a) in (float, int)
        and type(b) in (float, int)
    ):

        matched = (
            math.isfinite(a)
            and math.isfinite(b)
            and math.isclose(
                a, b,
                rel_tol=1e-9,
                abs_tol=1e-12
            )
        )

    else:

        matched = type(a) is type(b) and a == b

    require(
        matched,
        f"Prediction mismatch: {sql_key}: {a!r} != {b!r}"
    )

    comparisons.append({
        "sql_field": sql_key,
        "api_field": api_key,
        "sql_value": a,
        "api_value": b,
        "matched": True
    })

print("Prediction equivalence: 13/13 PASS")
print("NULL field preservation: PASS")
print("Fracture probability:", analysis["FractureProbability"])
print("Classification threshold:", analysis["ClassificationThreshold"])
print("Fracture detected:", analysis["FractureDetected"])

print("\n[4] FASTAPI VISUALIZATION INTEGRITY")

expected_files = {
    "GradCam": "gradcam.png",
    "BoundingBox": "fracture_bbox.png",
    "AnatomyMask": "anatomy_zones.png",
    "CombinedResult": "combined_result.png"
}

artifacts = sql["ai_analysis_artifacts"]

require(
    len(artifacts) == 4
    and {a["ArtifactType"] for a in artifacts}
        == set(expected_files),
    "Unexpected artifact inventory."
)

external_id = analysis["ExternalAnalysisId"]

require(
    isinstance(external_id, str)
    and len(external_id) == 32
    and all(c in "0123456789abcdef" for c in external_id),
    "Unexpected external analysis identifier."
)

output_root = (SERVICE / "outputs_v6").resolve()

require(
    output_root.is_relative_to(SERVICE.resolve()),
    "FastAPI output root is outside standalone service."
)

artifact_results = []

for artifact in artifacts:

    kind = artifact["ArtifactType"]
    filename = expected_files[kind]

    require(
        artifact["AIAnalysisId"] == analysis["Id"],
        "Artifact-analysis relationship mismatch."
    )

    url = artifact["FilePath"]
    parsed = urlsplit(url)

    expected_path = (
        f"/outputs/{external_id}/{filename}"
    )

    require(
        parsed.scheme == "http"
        and parsed.netloc == "127.0.0.1:8000"
        and parsed.path == expected_path
        and not parsed.query
        and not parsed.fragment,
        f"Unexpected artifact URL: {kind}"
    )

    local = (
        output_root / external_id / filename
    ).resolve()

    require(
        local.is_relative_to(output_root),
        "Artifact file outside local output directory."
    )

    require(
        local.is_file(),
        f"Missing local artifact: {local}"
    )

    with Image.open(local) as img:
        img.verify()

    with Image.open(local) as img:
        img.load()
        width, height = img.size

    require(
        width > 0 and height > 0,
        "Invalid visualization dimensions."
    )

    with opener.open(url, timeout=30) as http:

        status = http.status
        body = http.read()

    require(status == 200, "Artifact HTTP failure.")

    with Image.open(BytesIO(body)) as img:
        img.load()

    local_hash = sha256(local)
    http_hash = hashlib.sha256(body).hexdigest()

    require(
        local_hash == http_hash,
        "Local artifact and HTTP response differ."
    )

    artifact_results.append({
        "artifact_id": artifact["Id"],
        "artifact_type": kind,
        "url": url,
        "local_path": str(local.relative_to(APP)),
        "sha256": local_hash,
        "width": width,
        "height": height,
        "http_status": status,
        "file_http_identity_verified": True
    })

    print(f"{kind}: {width}x{height} | PASS")

print("Visualizations: 4/4 PASS")

print("\n[5] LIVE PROCESS IDENTITY")

powershell = os.environ["RC_POWERSHELL"]

process_check = r"""
$ErrorActionPreference = 'Stop'

$State = Get-Content `
    'system_runtime/system_processes.json' `
    -Raw | ConvertFrom-Json -DateKind String

$Api = Get-CimInstance Win32_Process `
    -Filter "ProcessId = $($State.api_listener_pid)"

$Launcher = Get-CimInstance Win32_Process `
    -Filter "ProcessId = $($State.api_launcher_pid)"

$Web = Get-CimInstance Win32_Process `
    -Filter "ProcessId = $($State.web_listener_pid)"

$ApiOwners = @(
    Get-NetTCPConnection -LocalPort 8000 -State Listen |
    Select-Object -ExpandProperty OwningProcess -Unique
)

$WebOwners = @(
    Get-NetTCPConnection -LocalPort 5027 -State Listen |
    Select-Object -ExpandProperty OwningProcess -Unique
)

[ordered]@{
    api_exists = ($null -ne $Api)
    launcher_exists = ($null -ne $Launcher)
    web_exists = ($null -ne $Web)

    api_port_verified = (
        $ApiOwners.Count -eq 1 -and
        $ApiOwners[0] -eq $State.api_listener_pid
    )

    web_port_verified = (
        $WebOwners.Count -eq 1 -and
        $WebOwners[0] -eq $State.web_listener_pid
    )

    api_hierarchy_verified = (
        $Api.ParentProcessId -eq $State.api_launcher_pid -or
        $State.api_listener_pid -eq $State.api_launcher_pid
    )

    api_session_verified = (
        $Api.CommandLine -match
        [regex]::Escape($State.guarded_session_id)
    )

    api_launcher_path_verified = (
        $Api.CommandLine -match
        [regex]::Escape(
            (Join-Path $PWD 'deployment_tools\start_fastapi_production.py')
        )
    )

    web_application_verified = (
        $Web.CommandLine -match
        [regex]::Escape(
            (Join-Path $PWD 'RadiologyConsultAI.Web\bin\Debug\net8.0\RadiologyConsultAI.Web.dll')
        )
    )

    api_start_time_verified = (
        (Get-Process -Id $State.api_listener_pid).StartTime.ToString('o') `
        -eq $State.api_listener_started_at
    )

    api_launcher_start_time_verified = (
        (Get-Process -Id $State.api_launcher_pid).StartTime.ToString('o') `
        -eq $State.api_launcher_started_at
    )

    web_start_time_verified = (
        (Get-Process -Id $State.web_launcher_pid).StartTime.ToString('o') `
        -eq $State.web_launcher_started_at
    )

    sql_running = (
        (Get-Service MSSQLSERVER).Status -eq 'Running'
    )
} | ConvertTo-Json -Compress
"""

result = subprocess.run(
    [
        powershell,
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        process_check
    ],
    cwd=str(APP),
    capture_output=True,
    text=True,
    timeout=60
)

require(
    result.returncode == 0,
    f"Live process check failed: {result.stderr}"
)

process_checks = json.loads(result.stdout)

for name, passed in process_checks.items():

    require(
        passed is True,
        f"Live process verification failed: {name}"
    )

print(
    f"Live process checks: "
    f"{len(process_checks)}/{len(process_checks)} PASS"
)

with opener.open(
    "http://127.0.0.1:8000/health",
    timeout=30
) as http:

    health = json.loads(http.read())

for key, expected in runtime["health"].items():

    require(
        key in health and health[key] == expected,
        f"Health response changed: {key}"
    )

with opener.open(
    "http://localhost:5027",
    timeout=30
) as http:

    require(
        http.status == 200,
        "ASP.NET website is unavailable."
    )

print("FastAPI health: PASS")
print("ASP.NET HTTP response: 200")

print("\n[6] FINAL EVIDENCE REPORT")

require(
    sha256(state_path) == registry_hash,
    "Active registry changed."
)

require(
    sha256(session_path) == session_hash,
    "Active guarded session changed."
)

report = {
    "status": "PASS",
    "completed_at": datetime.now().astimezone().isoformat(),
    "application_root": str(APP),
    "guarded_session_id": session_id,

    "active_registry_sha256": registry_hash,
    "guarded_session_sha256": session_hash,

    "evidence_sha256": {
        p.name: sha256(p)
        for p in (
            sql_path,
            diagnostic_path,
            regression_path,
            runtime_path,
            preparation_path,
            response_path,
            manifest_path
        )
    },

    "patient_id": 6,
    "medical_case_id": 5,
    "medical_image_id": image_record["Id"],
    "ai_analysis_id": analysis["Id"],
    "external_analysis_id": external_id,

    "regression_case_id": "CASE_01",
    "uploaded_image_sha256": image_hash,
    "uploaded_image_sha256_verified": True,

    "prediction_checks_passed": len(comparisons),
    "prediction_comparisons": comparisons,
    "prediction_equivalence_verified": True,

    "visualization_checks_passed": len(artifact_results),
    "visualization_results": artifact_results,

    "live_process_checks": process_checks,
    "live_process_reverification_completed": True,

    "aspnet_end_to_end_analysis_verified": True,
    "full_end_to_end_verification_completed": True,

    "verification_scope": "ONE_EXISTING_WEB_ANALYSIS_CASE",
    "all_api_response_fields_verified": False,
    "visualization_medical_accuracy_verified": False,

    "database_write_operations_during_verification": 0,
    "source_files_modified": False,
    "final_access_audit_completed": False,
    "full_system_independence_verified": False,
    "clinical_validation_completed": False
}

output = (
    TOOLS / "end_to_end_functional_verification.json"
)

with output.open("x", encoding="utf-8") as f:

    json.dump(
        report, f,
        indent=2,
        ensure_ascii=False
    )

print("Final functional verification report: SAVED")

print("\n" + "=" * 65)
print("Uploaded image integrity: PASS")
print("SQL/API prediction equivalence: 13/13 PASS")
print("Visualization integrity: 4/4 PASS")
print("End-to-end functional verification: COMPLETE")
print("System state: RUNNING")
print("STATUS: PASS")
print("=" * 65)
