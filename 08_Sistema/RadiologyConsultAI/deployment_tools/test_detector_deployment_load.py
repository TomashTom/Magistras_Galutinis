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
FUSION = APP / "ai-service/fusion_v6"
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

    if path.is_relative_to(FUSION.resolve()):
        local_access.add(str(path))

sys.addaudithook(audit_hook)

import torch
import detector_mix_final

from detector_mix_deployment import DetectorMIX

def sha256(path):

    digest = hashlib.sha256()

    with Path(path).open("rb") as stream:

        for chunk in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            digest.update(chunk)

    return digest.hexdigest()

module_path = Path(
    detector_mix_final.__file__
).resolve()

assert module_path.is_relative_to(FUSION.resolve())
assert torch.cuda.is_available()

source_hash = sha256(module_path)

registry = json.loads(
    (DEPLOYMENT / "runtime_config_registry.json")
    .read_text(encoding="utf-8-sig")
)

entry = registry["components"]["DETECTOR"]

config_path = (
    FUSION / entry["relative_path"]
).resolve()

assert config_path.is_relative_to(FUSION.resolve())
assert sha256(config_path) == entry["sha256"]

fusion_config = json.loads(
    (
        FUSION / registry["fusion"]["relative_path"]
    ).read_text(encoding="utf-8-sig")
)

method = fusion_config["localization"]["primary_method"]

print("=" * 65)
print("11.93.5.2.9 - DETECTOR DEPLOYMENT LOAD TEST")
print("=" * 65)

print("Local module: VERIFIED")
print("Device:", torch.cuda.get_device_name(0))
print("Method:", method)
print("Configuration SHA256: PASS")
print("Integrity verification: ENABLED")
print("Original research access guard: ENABLED")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

start = time.perf_counter()

detector = None
error = None
elapsed = None
peak = None
attributes = []
status = "FAIL"

try:

    detector = DetectorMIX(
        method=method,
        device="cuda:0",
        verify_hashes=True,
        config_path=config_path
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    peak = (
        torch.cuda.max_memory_allocated() / 1024**2
    )

    assert not blocked_access

    print("\n[1] COMPONENT OBJECTS")

    for name, value in vars(detector).items():

        if isinstance(value, dict):

            attributes.append({
                "name": name,
                "type": "dict",
                "count": len(value),
                "keys": [str(k) for k in value]
            })

            if any(
                word in name.lower()
                for word in (
                    "model",
                    "registry",
                    "method",
                    "calib",
                    "weight"
                )
            ):

                print(
                    name,
                    "| entries:", len(value),
                    "| keys:", ", ".join(
                        str(k) for k in list(value)[:8]
                    )
                )

        elif isinstance(value, (list, tuple)):

            attributes.append({
                "name": name,
                "type": type(value).__name__,
                "count": len(value)
            })

            if "model" in name.lower():
                print(name, "| entries:", len(value))

    status = "CONSTRUCTOR_PASS"

except Exception as exc:

    error = {
        "type": type(exc).__name__,
        "message": str(exc),
        "traceback": traceback.format_exc()
    }

    print("\n[1] LOADING ERROR")

    print("Type:", error["type"])
    print("Message:", error["message"][:600])

    for line in error["traceback"].splitlines()[-8:]:
        print(line)

finally:

    if detector is not None:

        close = getattr(detector, "close", None)

        if callable(close):
            close()

        del detector

    gc.collect()
    torch.cuda.empty_cache()

weight_access = sorted(
    path for path in local_access
    if Path(path).suffix.lower() in (
        ".pt", ".pth", ".ckpt", ".safetensors"
    )
)

assert sha256(module_path) == source_hash

report = {
    "status": status,
    "method": method,
    "verify_hashes_requested": True,
    "configuration_sha256_verified": True,
    "source_code_unchanged": True,
    "load_time_seconds": elapsed,
    "peak_gpu_allocated_mib": peak,
    "component_attributes": attributes,
    "local_weight_accesses": weight_access,
    "local_access": sorted(local_access),
    "blocked_research_access": blocked_access,
    "error": error,
    "prediction_test_completed": False
}

output = TOOLS / "detector_deployment_load_test.json"

output.write_text(
    json.dumps(report, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n[2] RUNTIME RESULTS")

print("Constructor:", status)

if elapsed is not None:
    print("Loading time s:", round(elapsed, 2))

if peak is not None:
    print("Peak GPU allocated MiB:", round(peak, 2))

print("Local weight file accesses:", len(weight_access))

for path in weight_access[:8]:
    print("WEIGHT |", Path(path).relative_to(FUSION))

print("Local file accesses:", len(local_access))
print("Blocked research accesses:", len(blocked_access))

for path in blocked_access[:3]:
    print("BLOCKED |", path)

print("\n" + "=" * 65)
print("GPU cleanup: COMPLETED")
print("Detector source code: UNCHANGED")
print("Configuration content: UNCHANGED")
print("Model weights: UNCHANGED")
print("Original research: UNCHANGED")
print("Prediction test: NOT YET")
print("Report:", output.name)
print("STATUS:", status)
print("=" * 65)

if status == "FAIL":
    sys.exit(1)
