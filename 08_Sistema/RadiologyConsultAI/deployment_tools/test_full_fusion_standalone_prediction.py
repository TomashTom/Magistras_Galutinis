import gc
import os
import sys
import json
import time
import hashlib
import traceback
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[2]
FUSION = (APP / "ai-service/fusion_v6").resolve()
DEPLOYMENT = FUSION / "deployment"
TOOLS = APP / "deployment_tools"

RESEARCH = (
    ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
).resolve()

sys.path.insert(0, str(FUSION))
os.chdir(FUSION)

blocked_access = []
local_access = set()

def audit_hook(event, args):

    if event != "open" or not args:
        return

    value = args[0]

    if not isinstance(value, (str, bytes, os.PathLike)):
        return

    try:
        path = Path(os.fsdecode(value)).resolve()
    except (TypeError, ValueError, OSError):
        return

    if path.is_relative_to(RESEARCH):

        blocked_access.append(str(path))

        raise PermissionError(
            f"Original research access blocked: {path}"
        )

    if path.is_relative_to(FUSION):
        local_access.add(str(path))

sys.addaudithook(audit_hook)

import torch

from fusion_v6_final import FusionV6
from classifier_mix_final import ClassifierMIX
from anatomy_mix_final import AnatomyMIX
from detector_mix_deployment import DetectorMIX
from gradcam_mix_deployment import GradCAMMIX

def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )

def sha256(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as stream:

        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

integration = read_json(
    TOOLS / "full_fusion_integration.json"
)

registry = read_json(
    DEPLOYMENT / "runtime_config_registry.json"
)

config_entry = registry["fusion"]

config_path = (
    FUSION / config_entry["relative_path"]
).resolve()

assert config_path.is_relative_to(FUSION)

assert sha256(config_path) == config_entry["sha256"]

assert sha256(
    FUSION / "fusion_v6_final.py"
) == integration["deployment_fusion_sha256"]

for group in (
    "adapter_sha256",
    "zone_algorithm_sha256"
):

    for filename, expected in integration[group].items():

        assert sha256(FUSION / filename) == expected

assert torch.cuda.is_available()
assert sys.flags.optimize == 0

print("=" * 65)
print("11.93.5.3.4.4 - FULL FUSION STANDALONE PREDICTION TEST")
print("=" * 65)

print("Device:", torch.cuda.get_device_name(0))
print("Fusion configuration SHA256: PASS")
print("Deployment runtime SHA256: PASS")
print("Adapter SHA256: 2/2 PASS")
print("Zone algorithm SHA256: 2/2 PASS")
print("Integrity verification: ENABLED")
print("Original research access guard: ENABLED")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

start = time.perf_counter()

fusion = None
status = "FAIL"
error = None
elapsed = None
peak = None
components = {}

try:

    fusion = FusionV6(
        config_path=config_path,
        device="cuda:0",
        verify_hashes=True,
        load_models=True
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak = (
        torch.cuda.max_memory_allocated() / 1024**2
    )

    expected_components = {
        "CLASSIFIER": ClassifierMIX,
        "ANATOMY": AnatomyMIX,
        "DETECTOR": DetectorMIX,
        "GRADCAM": GradCAMMIX
    }

    print("\n[1] COMPONENT VERIFICATION")

    for label, expected_type in expected_components.items():

        matches = [
            (name, value)
            for name, value in vars(fusion).items()
            if isinstance(value, expected_type)
        ]

        assert len(matches) == 1, (
            label,
            "Component missing or ambiguous"
        )

        name, component = matches[0]

        module = type(component).__module__

        assert module == expected_type.__module__

        models = getattr(component, "models", {})
        methods = getattr(component, "methods", {})

        components[label] = {
            "attribute": name,
            "module": module,
            "model_count": len(models),
            "method_count": len(methods)
        }

        print(
            label,
            "| models:", len(models),
            "| methods:", len(methods),
            "| PASS"
        )

    assert components["CLASSIFIER"]["model_count"] == 8
    assert components["ANATOMY"]["model_count"] == 3
    assert components["DETECTOR"]["model_count"] == 4
    assert components["GRADCAM"]["method_count"] == 7

    required_zone_functions = {
        "point_in_mask",
        "bbox_pixels",
        "geometry_features",
        "map_features",
        "zone_features",
        "normalize",
        "score_columns",
        "evidence_vector",
        "predict_zone"
    }

    assert all(
        callable(fusion.zone_functions.get(name))
        for name in required_zone_functions
    )

    print("ZONE FUNCTIONS | 9/9 PASS")

    assert not blocked_access


    import math
    import numpy as np
    import pandas as pd

    DATA = TOOLS / "regression_data/TEST212"

    data_manifest = read_json(
        DATA / "regression_data_manifest.json"
    )

    assert sha256(
        DATA / "selected_images.csv"
    ) == data_manifest["manifest_sha256"]

    assert sha256(
        DATA / "reference_predictions.csv"
    ) == data_manifest["reference_sha256"]

    selected = pd.read_csv(
        DATA / "selected_images.csv"
    )

    assert len(selected) == 5
    assert selected["sha256"].is_unique

    prediction_rows = []

    def json_value(value):

        if isinstance(value, dict):
            return {
                str(k): json_value(v)
                for k, v in value.items()
            }

        if isinstance(value, (list, tuple)):
            return [json_value(v) for v in value]

        if isinstance(value, np.ndarray):
            return json_value(value.tolist())

        if isinstance(value, np.generic):
            return json_value(value.item())

        if isinstance(value, torch.Tensor):
            return json_value(
                value.detach().cpu().tolist()
            )

        if isinstance(value, Path):
            return str(value)

        if isinstance(value, float):
            if not math.isfinite(value):
                return None

        if value is None or isinstance(
            value, (str, bool, int, float)
        ):
            return value

        raise TypeError(
            f"Unsupported result type: {type(value)}"
        )

    print("\n[2] LOCAL PREDICTIONS")

    torch.cuda.reset_peak_memory_stats()

    for _, row in selected.iterrows():

        image_path = (
            DATA / row["relative_image_path"]
        ).resolve()

        assert image_path.is_relative_to(DATA.resolve())

        assert sha256(image_path) == row["sha256"]

        torch.cuda.synchronize()

        case_start = time.perf_counter()

        result = fusion.predict(
            str(image_path),
            return_arrays=False
        )

        torch.cuda.synchronize()

        case_time = time.perf_counter() - case_start

        assert isinstance(result, dict)
        assert result

        clean_result = json_value(result)

        prediction_rows.append({
            "case_id": row["case_id"],
            "sha256": row["sha256"],
            "gt_zone": row["gt_zone"],
            "inference_seconds": case_time,
            "result": clean_result
        })

        print(
            row["case_id"],
            "|", row["gt_zone"],
            "|", round(case_time, 2), "s",
            "| PREDICTED"
        )

    assert len(prediction_rows) == 5
    assert not blocked_access

    prediction_peak = (
        torch.cuda.max_memory_allocated() / 1024**2
    )

    prediction_report = {
        "status": "PREDICTION_EXECUTION_PASS",
        "prediction_count": len(prediction_rows),
        "peak_gpu_allocated_mib": prediction_peak,
        "blocked_research_accesses": blocked_access,
        "predictions": prediction_rows,
        "reference_comparison_completed": False
    }

    prediction_output = (
        TOOLS / "full_fusion_standalone_predictions.json"
    )

    prediction_output.write_text(
        json.dumps(
            prediction_report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    print("\n[3] PREDICTION RESULTS")

    print("Predictions completed: 5/5")

    print(
        "Mean inference time s:",
        round(
            np.mean([
                r["inference_seconds"]
                for r in prediction_rows
            ]),
            2
        )
    )

    print(
        "Prediction peak GPU MiB:",
        round(prediction_peak, 2)
    )

    print(
        "Result keys:",
        ", ".join(prediction_rows[0]["result"].keys())
    )

    print("Prediction report:", prediction_output.name)

    status = "PASS"

except Exception as exc:

    error = {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc()
    }

    print("\n[1] LOADING ERROR")
    print("Type:", error["type"])
    print("Message:", error["message"][:600])

    for line in error["traceback"].splitlines()[-10:]:
        print(line)

finally:

    if fusion is not None:

        close = getattr(fusion, "close", None)

        if callable(close):
            close()

        del fusion

    gc.collect()
    torch.cuda.empty_cache()

weight_access = sorted(
    path for path in local_access
    if Path(path).suffix.lower() in (
        ".pt", ".pth", ".ckpt", ".safetensors"
    )
)

report = {
    "status": status,
    "components": components,
    "load_time_seconds": elapsed,
    "peak_gpu_allocated_mib": peak,
    "local_weight_accesses": weight_access,
    "local_access": sorted(local_access),
    "blocked_research_access": blocked_access,
    "integrity_verification_requested": True,
    "prediction_test_completed": status == "PASS",
    "error": error
}

output = TOOLS / "full_fusion_standalone_prediction_test.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n[2] RUNTIME RESULTS")

print("Components verified:", len(components), "/ 4")

if elapsed is not None:
    print("Total loading time s:", round(elapsed, 2))

if peak is not None:
    print("Peak GPU allocated MiB:", round(peak, 2))

print("Unique local weight files:", len(weight_access))
print("Unique local file accesses:", len(local_access))
print("Blocked research accesses:", len(blocked_access))

for path in blocked_access[:3]:
    print("BLOCKED |", path)

print("\n" + "=" * 65)
print("GPU cleanup requested: YES")
print("Prediction execution:", status)
print("Report:", output.name)
print("STATUS:", status)
print("=" * 65)

if status != "PASS":
    sys.exit(1)
