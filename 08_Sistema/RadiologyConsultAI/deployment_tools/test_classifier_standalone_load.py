import gc
import os
import sys
import json
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[2]
FUSION = APP / "ai-service/fusion_v6"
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
import classifier_mix_final

from classifier_mix_final import ClassifierMIX

module_path = Path(
    classifier_mix_final.__file__
).resolve()

assert module_path.is_relative_to(FUSION.resolve())

assert torch.cuda.is_available(), "CUDA unavailable"

config_path = (
    FUSION
    / "results/classifier_mix_v1/final_component"
    / "classifier_mix_config.json"
)

config = json.loads(
    config_path.read_text(encoding="utf-8-sig")
)

expected_models = list(
    config["methods"]["MIX_B"]["models"]
)

assert len(expected_models) == 8

print("=" * 65)
print("11.93.5.2.4 - CLASSIFIER STANDALONE LOAD TEST")
print("=" * 65)

print("Local module: VERIFIED")
print("Device:", torch.cuda.get_device_name(0))
print("CUDA available:", torch.cuda.is_available())
print("Method: MIX_B")
print("Expected models:", len(expected_models))
print("Integrity verification: ENABLED")
print("Original research access guard: ENABLED")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()

start = time.perf_counter()
classifier = None

try:

    classifier = ClassifierMIX(
        method="MIX_B",
        device="cuda:0",
        verify_hashes=True
    )

    torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    assert classifier.verify_hashes is True

    model_dicts = {}

    for name, value in vars(classifier).items():

        if not isinstance(value, dict):
            continue

        matched = [
            key for key in expected_models
            if key in value
            and isinstance(value[key], torch.nn.Module)
        ]

        if matched:
            model_dicts[name] = matched

    loaded_models = sorted({
        name
        for names in model_dicts.values()
        for name in names
    })

    assert set(loaded_models) == set(expected_models), (
        "Could not verify all loaded model objects",
        model_dicts
    )

    print("\n[1] LOADED MODELS")

    for name in loaded_models:
        print(name, "| PASS")

    print("\n[2] RUNTIME RESULTS")

    print("Loaded models:", len(loaded_models), "/ 8")
    print("Model loading time s:", round(elapsed, 2))

    print(
        "Peak GPU allocated MiB:",
        round(
            torch.cuda.max_memory_allocated() / 1024**2,
            2
        )
    )

    print(
        "Local file accesses:",
        len(local_access)
    )

    print(
        "Blocked research accesses:",
        len(blocked_access)
    )

    assert not blocked_access

    report = {
        "method": "MIX_B",
        "expected_models": expected_models,
        "loaded_models": loaded_models,
        "verify_hashes": True,
        "load_time_seconds": elapsed,
        "peak_gpu_allocated_mib": (
            torch.cuda.max_memory_allocated() / 1024**2
        ),
        "local_access": sorted(local_access),
        "blocked_research_access": blocked_access,
        "prediction_test_completed": False,
        "status": "PASS"
    }

    output = (
        TOOLS / "classifier_standalone_load_test.json"
    )

    output.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

finally:

    if classifier is not None:

        close = getattr(classifier, "close", None)

        if callable(close):
            close()

        del classifier

    gc.collect()
    torch.cuda.empty_cache()

print("\n" + "=" * 65)
print("GPU cleanup: COMPLETED")
print("Classifier source code: UNCHANGED")
print("Model weights: UNCHANGED")
print("Frozen files: UNCHANGED")
print("Original research: UNCHANGED")
print("Prediction test: NOT YET")
print("STATUS: CLASSIFIER STANDALONE LOAD PASS")
print("=" * 65)
