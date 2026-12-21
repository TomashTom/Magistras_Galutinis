import sys
import threading
from pathlib import Path

import torch

SERVICE_ROOT = Path(__file__).resolve().parent
FUSION_ROOT = SERVICE_ROOT / "fusion_v6"


CONFIG_PATH = FUSION_ROOT / 'results/fusion_v6/final_component/fusion_v6_config.json'

sys.path.insert(0, str(FUSION_ROOT))

from fusion_v6_final import FusionV6



EXPECTED_DEPLOYMENT_MANIFEST_SHA256 = '6b7fff6153f7684fe7ff453efe9c3946e890beb8a7cef6ee0a30be2eb4f491f7'


def verify_deployment_runtime():

    import hashlib
    import json
    import sys

    if sys.flags.optimize != 0:
        raise RuntimeError(
            "Python optimization disables integrity assertions."
        )

    manifest_path = (
        FUSION_ROOT
        / "deployment"
        / "fastapi_runtime_integrity.json"
    )

    manifest_bytes = manifest_path.read_bytes()

    if hashlib.sha256(manifest_bytes).hexdigest() != (
        EXPECTED_DEPLOYMENT_MANIFEST_SHA256
    ):
        raise RuntimeError(
            "Deployment integrity manifest mismatch."
        )

    manifest = json.loads(
        manifest_bytes.decode("utf-8-sig")
    )

    root = FUSION_ROOT.resolve()

    for relative_path, expected in manifest["files"].items():

        path = (root / relative_path).resolve()

        if not path.is_relative_to(root):
            raise RuntimeError(
                f"External runtime path: {path}"
            )

        digest = hashlib.sha256()

        with path.open("rb") as stream:

            for block in iter(
                lambda: stream.read(1024 * 1024),
                b""
            ):
                digest.update(block)

        if digest.hexdigest() != expected:
            raise RuntimeError(
                f"Runtime integrity mismatch: {path}"
            )


class FusionV6Pipeline:

    def __init__(self):

        verify_deployment_runtime()
        self.device = (
            "cuda:0"
            if torch.cuda.is_available()
            else "cpu"
        )

        self._lock = threading.Lock()

        self.engine = FusionV6(
            config_path=CONFIG_PATH,
            device=self.device,
            verify_hashes=True,
            load_models=False
        )

    def analyze(self, image_path):

        with self._lock:

            return self.engine.predict(
                str(image_path),
                return_arrays=True
            )

    def close(self):

        with self._lock:
            self.engine.close()

