import copy
import json
from pathlib import Path

import torch

from deployment_paths import resolve_local

from detector_mix_final import (
    DetectorMIX as OriginalDetectorMIX,
    CONFIG_PATH,
    sha256_file
)

EXPECTED_RUNTIME_SHA256 = (
    "09972e424846365c45b496a0b6f8bcf518"
    "3f5cefaa82d06961427057c7509870"
)

class DetectorMIX(OriginalDetectorMIX):

    def __init__(
        self,
        method=None,
        device="cuda:0",
        verify_hashes=True,
        config_path=CONFIG_PATH
    ):

        if verify_hashes is not True:
            raise ValueError(
                "Deployment requires integrity verification."
            )

        if str(device) not in {
            "cuda:0", "cuda", "0"
        }:
            raise ValueError(
                "This validated runtime requires cuda:0."
            )

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available.")

        self.device = torch.device("cuda:0")

        self.config_path = resolve_local(config_path)

        frozen = self.config_path.parent / "_FROZEN.json"

        if not frozen.is_file():
            raise RuntimeError("Detector frozen lock missing.")

        lock = json.loads(
            frozen.read_text(encoding="utf-8-sig")
        )

        assert lock["status"] == "FROZEN"

        assert sha256_file(self.config_path) == (
            lock["configuration_sha256"]
        )

        original_module = (
            Path(__file__).resolve().parent
            / "detector_mix_final.py"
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

        self.config["calibrator_file"] = str(
            resolve_local(
                raw_config["calibrator_file"],
                raw_config["calibrator_sha256"]
            )
        )

        self.config["anatomy_lock_path"] = str(
            resolve_local(
                raw_config["anatomy_lock_path"],
                raw_config["anatomy_lock_sha256"]
            )
        )

        anatomy_config = (
            Path(self.config["anatomy_lock_path"]).parent
            / "anatomy_mix_config.json"
        )

        assert sha256_file(anatomy_config) == (
            raw_config["anatomy_config_sha256"]
        )

        for model_id, cfg in self.config["models"].items():

            cfg["weights_path"] = str(
                resolve_local(
                    cfg["weights_path"],
                    cfg["checkpoint_sha256"]
                )
            )

        self.verify_hashes = True

        self.methods = self.config["methods"]

        self.model_configs = self.config["models"]

        self.calibrators = json.loads(
            Path(self.config["calibrator_file"])
            .read_text(encoding="utf-8-sig")
        )

        self.models = {}
        self.faster_configs = {}
        self.anatomy_model = None

        self.method = (
            method or self.config["default_method"]
        )

        assert self.method in self.methods

        self.verify_integrity()

        self.load_method(self.method)

