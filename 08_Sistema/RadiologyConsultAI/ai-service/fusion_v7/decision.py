from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd


ARTIFACTS = Path(__file__).parent / "artifacts"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FrozenV7K5:
    def __init__(self):
        lock_path = ARTIFACTS / "full_fusion_v7_final_method_lock.json"

        expected_lock = (
            "500dc9154c7537947fccb5913141fefb7b50a7e5f7d88da35a406940b4cd16bd"
        )

        if sha256(lock_path) != expected_lock:
            raise RuntimeError("V7 final method lock hash mismatch")

        self.lock = json.loads(
            lock_path.read_text(encoding="utf-8-sig")
        )

        self.method = self.lock["selected_candidate"]
        self.features = tuple(self.lock["ordered_features"])
        self.threshold = float(self.lock["diagnostic_threshold"])

        if self.method != "V7_K5_ABCD_HGB":
            raise RuntimeError("Unexpected V7 candidate")

        if len(self.features) != 84:
            raise RuntimeError("Unexpected feature count")

        candidate_path = ARTIFACTS / f"{self.method}.json"
        model_path = ARTIFACTS / f"{self.method}.joblib"

        expected_candidate = next(
            value for key, value in self.lock["source_artifacts"].items()
            if key.replace("\\", "/").endswith(f"/{self.method}.json")
        )

        expected_model = next(
            value for key, value in self.lock["source_artifacts"].items()
            if key.replace("\\", "/").endswith(f"/{self.method}.joblib")
        )

        if sha256(candidate_path) != expected_candidate:
            raise RuntimeError("Candidate configuration hash mismatch")

        if sha256(model_path) != expected_model:
            raise RuntimeError("Model hash mismatch")

        config = json.loads(
            candidate_path.read_text(encoding="utf-8-sig")
        )

        if tuple(config["features"]) != self.features:
            raise RuntimeError("Frozen feature ordering mismatch")

        if float(config["threshold"]) != self.threshold:
            raise RuntimeError("Frozen threshold mismatch")

        self.model = joblib.load(model_path)

        if getattr(self.model, "n_features_in_", 84) != 84:
            raise RuntimeError("Model feature count mismatch")

        model_names = getattr(self.model, "feature_names_in_", None)

        if model_names is not None:
            if tuple(model_names) != self.features:
                raise RuntimeError("Model feature names mismatch")

        classes = list(self.model.classes_)

        if 1 not in classes:
            raise RuntimeError("Positive class not found")

        self.positive_class_index = classes.index(1)

    def predict_frame(self, frame):
        missing = [
            feature for feature in self.features
            if feature not in frame.columns
        ]

        if missing:
            raise ValueError(f"Missing V7 features: {missing}")

        X = frame.loc[:, self.features].apply(
            pd.to_numeric, errors="raise"
        )

        if np.isinf(X.to_numpy(dtype=float)).any():
            raise ValueError("Infinite V7 feature value")

        if getattr(self.model, "feature_names_in_", None) is None:
            X = X.to_numpy(dtype=float)

        probabilities = self.model.predict_proba(X)[
            :, self.positive_class_index
        ]

        decisions = (probabilities >= self.threshold).astype(int)

        return probabilities, decisions

    def predict_one(self, features):
        frame = pd.DataFrame([features])
        scores, decisions = self.predict_frame(frame)

        return {
            "method": self.method,
            "score": float(scores[0]),
            "threshold": self.threshold,
            "fracture_detected": bool(decisions[0]),
            "feature_count": len(self.features),
            "research_only": True
        }
