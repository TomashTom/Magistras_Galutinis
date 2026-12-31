import argparse
import csv
import json
import math
import hashlib
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    recall_score,
    precision_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]

def sha256_file(path):

    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024**2), b""):
            h.update(chunk)

    return h.hexdigest()

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--predictions",
        type=Path,
        default=ROOT / "reproduce/experiments/diagnostic_predictions"
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True
    )

    args = parser.parse_args()

    if args.output.exists():
        raise RuntimeError("Output directory already exists")

    datasets = [
        "TEST212", "TEST289", "TEST501",
        "TEST515", "TEST514", "TEST1016", "TEST1015"
    ]

    manifest_path = (
        ROOT / "reproduce/experiments"
        / "diagnostic_prediction_manifest.json"
    )

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    expected_hashes = {
        row["dataset"]: row["sha256"]
        for row in manifest["prediction_files"]
    }

    results = []

    for dataset in datasets:

        path = args.predictions / f"{dataset}.csv"

        if sha256_file(path) != expected_hashes[dataset]:
            raise RuntimeError(
                f"Prediction file hash mismatch: {dataset}"
            )

        with path.open(
            encoding="utf-8-sig", newline=""
        ) as f:
            rows = list(csv.DictReader(f))

        y = [int(r["gt_fracture"]) for r in rows]
        p = [int(r["pred_fracture"]) for r in rows]
        s = [float(r["fracture_probability"]) for r in rows]

        if len(rows) != int(dataset[4:]):
            raise ValueError(
                f"Unexpected sample count: {dataset}"
            )

        if len({r["sha256"] for r in rows}) != len(rows):
            raise ValueError(
                f"Duplicate identities: {dataset}"
            )

        if not all(v in {0, 1} for v in y + p):
            raise ValueError(
                f"Invalid binary labels: {dataset}"
            )

        if not all(
            math.isfinite(v) and 0 <= v <= 1
            for v in s
        ):
            raise ValueError(
                f"Invalid probabilities: {dataset}"
            )

        if p != [int(v >= 0.56) for v in s]:
            raise ValueError(
                f"Threshold mismatch: {dataset}"
            )

        tn, fp, fn, tp = confusion_matrix(
            y, p, labels=[0, 1]
        ).ravel()

        result = {
            "dataset": dataset,
            "images": len(rows),
            "positive": sum(y),
            "negative": len(y) - sum(y),
            "tp": int(tp),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "accuracy": float(accuracy_score(y, p)),
            "sensitivity": float(recall_score(y, p)),
            "specificity": float(tn / (tn + fp)),
            "precision": float(
                precision_score(y, p, zero_division=0)
            ),
            "f1": float(f1_score(y, p)),
            "balanced_accuracy": float(
                balanced_accuracy_score(y, p)
            ),
            "roc_auc": float(roc_auc_score(y, s)),
            "average_precision": float(
                average_precision_score(y, s)
            ),
            "brier_score": float(
                brier_score_loss(y, s)
            )
        }

        results.append(result)

        print(
            f"{dataset}: "
            f"ACC={result['accuracy']:.4f} | "
            f"SENS={result['sensitivity']:.4f} | "
            f"SPEC={result['specificity']:.4f} | "
            f"F1={result['f1']:.4f} | "
            f"AUC={result['roc_auc']:.4f}"
        )

    args.output.mkdir(
        parents=True, exist_ok=False
    )

    with (args.output / "diagnostic_metrics.csv").open(
        "x", encoding="utf-8", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(results[0])
        )

        writer.writeheader()
        writer.writerows(results)

    (args.output / "diagnostic_metrics.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8"
    )

if __name__ == "__main__":
    main()
