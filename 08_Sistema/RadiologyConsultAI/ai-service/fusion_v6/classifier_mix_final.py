import gc
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch

from PIL import Image
from scipy.special import expit

from classifier_mix_models import (
    load_model,
    read_image,
    build_model_transform,
    predict_batch,
    sha256_file
)

EXP = Path(__file__).resolve().parent

FINAL = (
    EXP
    / "results/classifier_mix_v1/final_component"
)

EPS = 1e-6


def clip(p):

    return np.clip(
        np.asarray(p, dtype=np.float64),
        EPS,
        1.0 - EPS
    )


def safe_logit(p):

    p = clip(p)

    return np.log(p / (1.0 - p))


def calibrate_logits(logits, calibrators):

    logits = np.asarray(
        logits, dtype=np.float64
    )

    result = []

    for z, config in zip(
        logits, calibrators
    ):

        method = config["method"]

        if method == "RAW":

            p = expit(z)

        elif method == "TEMPERATURE":

            p = expit(
                z / config["temperature"]
            )

        elif method == "PLATT":

            p = expit(
                config["coefficient"] * z
                + config["intercept"]
            )

        else:

            raise ValueError(method)

        result.append(float(p))

    return clip(result)


def architecture_probabilities(
    probabilities,
    architectures
):

    p = np.asarray(probabilities)

    result = {}

    for architecture in sorted(
        set(architectures)
    ):

        indices = [
            i
            for i, a in enumerate(architectures)
            if a == architecture
        ]

        result[architecture] = float(
            p[indices].mean()
        )

    return result


def aggregate_cached(
    probabilities,
    logits,
    method_config,
    stacker=None
):

    raw = clip(probabilities)

    logits = np.asarray(
        logits, dtype=np.float64
    )

    assert len(raw) == len(
        method_config["models"]
    )

    assert len(logits) == len(raw)

    if method_config["calibration"] == "RAW":

        p = raw.copy()

    else:

        p = calibrate_logits(
            logits,
            method_config["calibrators"]
        )

    kind = method_config["kind"]

    arch_probs = architecture_probabilities(
        p,
        method_config["architectures"]
    )

    if kind == "F1_WEIGHTED":

        weights = np.asarray(
            method_config["weights"],
            dtype=np.float64
        )

        score = float(p @ weights)

    elif kind == "PAIR":

        score = float(p.mean())

        weights = np.ones(len(p)) / len(p)

    elif kind == "INDIVIDUAL":

        score = float(p[0])

        weights = np.ones(1)

    elif kind == "GB_STACK":

        if stacker is None:

            raise ValueError(
                "Stacking model required"
            )

        features = safe_logit(
            list(arch_probs.values())
        ).reshape(1, -1)

        score = float(
            stacker.predict_proba(
                features
            )[0, 1]
        )

        weights = None

    else:

        raise ValueError(kind)

    score = float(clip(score))

    threshold = float(
        method_config["threshold"]
    )

    votes = raw >= 0.5

    positive_fraction = float(
        votes.mean()
    )

    disagreement = float(
        2.0 * min(
            positive_fraction,
            1.0 - positive_fraction
        )
    )

    names = method_config["models"]

    return {
        "method": method_config["id"],

        "fracture_detected":
            bool(score >= threshold),

        "fracture_probability":
            score,

        "threshold":
            threshold,

        "decision_margin":
            score - threshold,

        "individual_probabilities": {
            name: float(value)
            for name, value in zip(names, raw)
        },

        "individual_logits": {
            name: float(value)
            for name, value in zip(names, logits)
        },

        "calibrated_probabilities": {
            name: float(value)
            for name, value in zip(names, p)
        },

        "architecture_probabilities":
            arch_probs,

        "model_disagreement":
            disagreement,

        "positive_vote_fraction":
            positive_fraction,

        "probability_std":
            float(raw.std(ddof=0)),

        "probability_min":
            float(raw.min()),

        "probability_max":
            float(raw.max()),

        "model_count":
            len(names),

        "model_weights": (
            {
                name: float(value)
                for name, value in zip(
                    names, weights
                )
            }
            if weights is not None
            else None
        )
    }


class ClassifierMIX:

    def __init__(
        self,
        method="MIX_B",
        device="cuda:0",
        verify_hashes=True
    ):

        self.device = str(device)

        self.final_dir = FINAL

        config_path = (
            FINAL / "classifier_mix_config.json"
        )

        lock_path = FINAL / "_FROZEN.json"

        if not lock_path.is_file():

            raise RuntimeError(
                "Classifier MIX is not frozen"
            )

        self.lock = json.loads(
            lock_path.read_text(
                encoding="utf-8-sig"
            )
        )

        if self.lock["status"] != "FROZEN":

            raise RuntimeError(
                "Invalid frozen component status"
            )

        if verify_hashes:

            assert sha256_file(config_path) == (
                self.lock["config_sha256"]
            )

            for filename, expected in (
                self.lock["artifact_sha256"].items()
            ):

                artifact = FINAL / filename

                assert sha256_file(artifact) == expected

            for filename, expected in (
                self.lock["source_sha256"].items()
            ):

                assert sha256_file(
                    EXP / filename
                ) == expected

        self.config = json.loads(
            config_path.read_text(
                encoding="utf-8-sig"
            )
        )

        self.methods = self.config["methods"]

        self.registry = self.config["model_registry"]

        self.verify_hashes = verify_hashes

        self.models = {}
        self.transforms = {}
        self.stackers = {}

        if self.device.startswith("cuda"):

            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        self.method = method

        self.load_method(method)


    def synchronize(self):

        if self.device.startswith("cuda"):

            torch.cuda.synchronize(
                torch.device(self.device)
            )


    def load_method(
        self,
        method,
        unload_unused=True
    ):

        if method not in self.methods:

            raise ValueError(
                f"Unknown method: {method}"
            )

        config = self.methods[method]

        required = set(
            config["models"]
        )

        if unload_unused:

            unused = (
                set(self.models) - required
            )

            for model_id in unused:

                del self.models[model_id]
                del self.transforms[model_id]

            gc.collect()

            if self.device.startswith("cuda"):

                torch.cuda.empty_cache()

        for model_id in config["models"]:

            if model_id in self.models:
                continue

            row = self.registry[model_id]

            model, state_hash = load_model(
                architecture=row["architecture"],
                weights_path=(
                    EXP / row["relative_weights"]
                ),
                device=self.device,
                state_dict_key=row["state_dict_key"],
                expected_sha256=(
                    row["checkpoint_sha256"]
                    if self.verify_hashes
                    else None
                )
            )

            if self.verify_hashes:

                assert state_hash == (
                    row["state_dict_sha256"]
                )

            self.models[model_id] = model

            self.transforms[model_id] = (
                build_model_transform(
                    model_id,
                    row["image_size"]
                )
            )

        if config["kind"] == "GB_STACK":

            if method not in self.stackers:

                filename = config["stacker_file"]

                path = FINAL / filename

                if self.verify_hashes:

                    assert sha256_file(path) == (
                        self.lock[
                            "artifact_sha256"
                        ][filename]
                    )

                self.stackers[method] = (
                    joblib.load(path)
                )

        self.method = method

        self.synchronize()


    @staticmethod
    def prepare_input(image):

        if isinstance(image, (str, Path)):

            return read_image(image)

        if isinstance(image, Image.Image):

            return image.convert("RGB")

        if isinstance(image, np.ndarray):

            if image.dtype != np.uint8:

                raise ValueError(
                    "NumPy image must use uint8"
                )

            return Image.fromarray(
                image
            ).convert("RGB")

        raise TypeError(
            "Expected image path, PIL image or RGB array"
        )


    def predict(
        self,
        image,
        method=None
    ):

        method = method or self.method

        if (
            method != self.method
            or not set(
                self.methods[method]["models"]
            ).issubset(self.models)
        ):

            self.load_method(method)

        config = self.methods[method]

        names = config["models"]

        self.synchronize()

        start_total = time.perf_counter()

        start = time.perf_counter()

        image = self.prepare_input(image)

        image_read_ms = (
            time.perf_counter() - start
        ) * 1000

        prep_ms = 0.0
        inference_ms = 0.0

        probabilities = []
        logits = []

        tensor_cache = {}

        for model_id in names:

            row = self.registry[model_id]

            key = (
                row["preprocessing"],
                row["image_size"]
            )

            if key not in tensor_cache:

                start = time.perf_counter()

                tensor_cache[key] = (
                    self.transforms[model_id](
                        image
                    ).unsqueeze(0)
                )

                prep_ms += (
                    time.perf_counter() - start
                ) * 1000

            x = tensor_cache[key]

            self.synchronize()

            start = time.perf_counter()

            z, p = predict_batch(
                self.models[model_id],
                x,
                device=self.device,
                use_amp=False
            )

            self.synchronize()

            inference_ms += (
                time.perf_counter() - start
            ) * 1000

            logits.append(float(z[0]))
            probabilities.append(float(p[0]))

        start = time.perf_counter()

        result = aggregate_cached(
            probabilities,
            logits,
            config,
            self.stackers.get(method)
        )

        fusion_ms = (
            time.perf_counter() - start
        ) * 1000

        result.update({
            "image_shape": [
                image.height,
                image.width
            ],

            "image_read_ms":
                image_read_ms,

            "preprocess_ms":
                prep_ms,

            "inference_ms":
                inference_ms,

            "fusion_ms":
                fusion_ms,

            "total_ms": (
                time.perf_counter()
                - start_total
            ) * 1000
        })

        return result


    def close(self):

        self.models.clear()
        self.transforms.clear()
        self.stackers.clear()

        gc.collect()

        if self.device.startswith("cuda"):

            torch.cuda.empty_cache()

        self.synchronize()

