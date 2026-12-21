import copy
import json
from pathlib import Path

import torch

from deployment_paths import resolve_local

from gradcam_mix_final import (
    GradCAMMIX as OriginalGradCAMMIX,
    CONFIG_PATH,
    EXP,
    load_algorithms,
    sha256_file
)

EXPECTED_RUNTIME_SHA256 = (
    "f2dd71fa28abf66b2a6148e6c14306ba9"
    "41390b6d67ffa19fb00905798523590"
)

ALGORITHM_FILES = (
    "run_gradcam_multilayer_mix.py",
    "run_gradcam_heterogeneous_mix.py",
    "run_gradcam_classifier_b_and_candidate_pool.py",
    "run_gradcam_anatomy_mix.py",
    "run_gradcam_heterogeneous_nested_cv.py"
)

class GradCAMMIX(OriginalGradCAMMIX):

    def __init__(
        self,
        device="cuda:0",
        verify_hashes=True,
        config_path=CONFIG_PATH
    ):

        if verify_hashes is not True:
            raise ValueError(
                "Deployment requires integrity verification."
            )

        self.device = torch.device(device)

        self.config_path = resolve_local(config_path)

        lock_path = (
            self.config_path.parent / "_FROZEN.json"
        )

        if not lock_path.is_file():
            raise RuntimeError("Grad-CAM frozen lock missing.")

        lock = json.loads(
            lock_path.read_text(encoding="utf-8-sig")
        )

        assert lock["status"] == "FROZEN"

        assert sha256_file(self.config_path) == (
            lock["config_sha256"]
        )

        original_module = (
            Path(__file__).resolve().parent
            / "gradcam_mix_final.py"
        )

        assert sha256_file(original_module) == (
            EXPECTED_RUNTIME_SHA256
        )

        assert lock["runtime_sha256"] == (
            EXPECTED_RUNTIME_SHA256
        )

        raw_config = json.loads(
            self.config_path.read_text(
                encoding="utf-8-sig"
            )
        )

        self.config = copy.deepcopy(raw_config)

        verified_sources = {}

        def resolve_entry(entry):

            original_path = entry["path"]

            local_path = resolve_local(
                original_path,
                entry["sha256"]
            )

            filename = Path(original_path).name

            verified_sources.setdefault(
                filename, set()
            ).add(entry["sha256"])

            entry["path"] = str(local_path)

        for key in (
            "validation_lock",
            "core_implementation",
            "metrics_implementation",
            "candidate_registry",
            "model_inventory"
        ):

            resolve_entry(self.config[key])

        for group in (
            "dependencies",
            "historical_implementations",
            "runtime_source_dependencies"
        ):

            for entry in self.config.get(
                group, {}
            ).values():

                resolve_entry(entry)

        for model_id, entry in (
            self.config["models"].items()
        ):

            entry["weights"] = str(
                resolve_local(
                    entry["weights"],
                    entry["checkpoint_sha256"]
                )
            )

        self.methods = self.config["methods"]

        self.registry = self.config["models"]

        self.verify_hashes = True

        self.models = {}
        self.analyzers = {}
        self.legacy_analyzers = {}
        self.anatomy_component = None

        # Preserve the original integrity checks.
        self.verify_dependencies()

        # Verify the exact files used by load_algorithms().
        for filename in ALGORITHM_FILES:

            path = (EXP / filename).resolve()

            assert path.is_relative_to(EXP.resolve())

            assert path.is_file(), filename

            expected = verified_sources.get(
                filename, set()
            )

            assert len(expected) == 1, (
                "Missing or ambiguous algorithm hash",
                filename,
                expected
            )

            assert sha256_file(path) == next(
                iter(expected)
            ), filename

        # Use the original algorithm loader.
        self.alg = load_algorithms()

