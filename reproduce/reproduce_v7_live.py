from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score
import argparse
import hashlib
import zipfile
import requests
import json
import csv
import math
import os

ROOT = Path(__file__).resolve().parents[1]
REPRO = ROOT / "reproduce"
BASE = "http://127.0.0.1:8000"
THRESHOLD = 0.30

parser = argparse.ArgumentParser()

parser.add_argument("--archive", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)

args = parser.parse_args()

archive = args.archive.resolve()
out = args.output.resolve()

assert archive.is_file(), archive

def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()

def sha_file(path):
    return sha_bytes(path.read_bytes())

def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))

def binary(value):
    s = str(value).strip().lower()

    if s in {"1", "1.0", "true"}:
        return 1

    if s in {"0", "0.0", "false"}:
        return 0

    raise ValueError(f"Unknown binary label: {value}")

registry_path = REPRO / "datasets/image_registry.csv"
registry = read_csv(registry_path)

truth = {}

for row in registry:

    digest = row["sha256"].strip().lower()

    assert len(digest) == 64
    assert digest not in truth

    truth[digest] = binary(row["gt_fracture"])

assert len(truth) == 1016
assert sum(truth.values()) == 424

datasets = {
    "TEST212": 212,
    "TEST289": 289,
    "TEST501": 501,
    "TEST515": 515,
    "TEST514": 514,
    "TEST1016": 1016,
    "TEST1015": 1015
}

memberships = {}

for dataset, count in datasets.items():

    p = (
        REPRO /
        "experiments/diagnostic_predictions" /
        f"{dataset}.csv"
    )

    rows = read_csv(p)

    hashes = []

    for row in rows:

        digest = row["sha256"].strip().lower()

        assert digest in truth
        assert binary(row["gt_fracture"]) == truth[digest]

        hashes.append(digest)

    assert len(hashes) == count
    assert len(set(hashes)) == count

    memberships[dataset] = hashes

assert set(memberships["TEST1016"]) == set(truth)

print("GROUND TRUTH: 1016 IMAGES")
print("POSITIVE: 424")
print("NEGATIVE: 592")
print("DATASET MEMBERSHIPS: 7/7 PASS")

session = requests.Session()
session.trust_env = False

r = session.get(BASE + "/health", timeout=15)
r.raise_for_status()

health = r.json()

expected_health = {
    "status": "ok",
    "version": "7.0",
    "pipeline": "FUSION_V7_K5",
    "diagnosticMethod": "V7_K5_ABCD_HGB",
    "diagnosticThreshold": THRESHOLD,
    "featureCount": 84,
    "integrityVerification": True,
    "researchOnly": True,
    "clinicalValidationCompleted": False
}

for key, value in expected_health.items():
    assert health.get(key) == value, (key, health.get(key))

print("V7 LIVE API: PASS")

manifest = (
    ROOT / "08_Sistema/RadiologyConsultAI/ai-service/"
    "fusion_v7/deployment_manifest.json"
)

run_spec = {
    "pipeline": "FUSION_V7_K5",
    "threshold": THRESHOLD,
    "registry_sha256": sha_file(registry_path),
    "deployment_manifest_sha256": sha_file(manifest),
    "membership_hashes": {
        name: sha_bytes(
            "\n".join(hashes).encode("utf-8")
        )
        for name, hashes in memberships.items()
    }
}

print("\n=== VERIFY TEST ARCHIVE ===")

images = {}

with zipfile.ZipFile(archive) as z:

    for item in z.infolist():

        suffix = Path(item.filename).suffix.lower()

        if suffix not in {".png", ".jpg", ".jpeg"}:
            continue

        content = z.read(item)
        digest = sha_bytes(content)

        if digest in truth and digest not in images:

            images[digest] = (item, suffix)

        if len(images) == len(truth):
            break

    print("EXACT IMAGE HASHES:", len(images), "/ 1016")

    assert set(images) == set(truth), (
        "Missing exact test images", len(images)
    )

    out.mkdir(parents=True, exist_ok=True)

    spec_path = out / "run_spec.json"
    checkpoint = out / "predictions.jsonl"

    if spec_path.exists():

        existing_spec = json.loads(
            spec_path.read_text(encoding="utf-8-sig")
        )

        assert existing_spec == run_spec, (
            "Checkpoint configuration differs"
        )

    else:

        assert not checkpoint.exists()

        spec_path.write_text(
            json.dumps(run_spec, indent=2),
            encoding="utf-8"
        )

    recorded = {}

    if checkpoint.exists():

        for line in checkpoint.read_text(
            encoding="utf-8-sig"
        ).splitlines():

            if not line.strip():
                continue

            row = json.loads(line)

            digest = row["sha256"]

            assert digest in truth
            assert digest not in recorded
            assert row["gt_fracture"] == truth[digest]

            score = float(row["fracture_score"])

            assert math.isfinite(score)
            assert 0 <= score <= 1

            assert row["pred_fracture"] == int(
                score >= THRESHOLD
            )

            recorded[digest] = row

    resumed = len(recorded)

    print("CHECKPOINT RESUMED:", resumed)
    print("\n=== FULL V7 LIVE INFERENCE ===")

    with checkpoint.open("a", encoding="utf-8") as log:

        for digest in truth:

            if digest in recorded:
                continue

            item, suffix = images[digest]

            content = z.read(item)

            assert sha_bytes(content) == digest

            mime = (
                "image/png"
                if suffix == ".png"
                else "image/jpeg"
            )

            response = session.post(
                BASE + "/api/analyze",
                files={
                    "file": (
                        digest + suffix,
                        content,
                        mime
                    )
                },
                timeout=120
            )

            response.raise_for_status()
            result = response.json()

            score_key = (
                "diagnosticScore"
                if "diagnosticScore" in result
                else "fractureProbability"
            )

            score = float(result[score_key])
            decision = binary(result["fractureDetected"])

            assert math.isfinite(score)
            assert 0 <= score <= 1
            assert decision == int(score >= THRESHOLD)

            row = {
                "sha256": digest,
                "gt_fracture": truth[digest],
                "pred_fracture": decision,
                "fracture_score": score
            }

            log.write(json.dumps(row) + "\n")
            log.flush()
            os.fsync(log.fileno())

            recorded[digest] = row

            count = len(recorded)

            if count <= 10 or count % 25 == 0 or count == 1016:

                print(
                    f"IMAGE {count}/1016",
                    flush=True
                )

assert len(recorded) == 1016

def metrics(name, hashes):

    rows = [recorded[h] for h in hashes]

    y = [r["gt_fracture"] for r in rows]
    pred = [r["pred_fracture"] for r in rows]
    scores = [r["fracture_score"] for r in rows]

    tp = sum(a == 1 and b == 1 for a, b in zip(y, pred))
    tn = sum(a == 0 and b == 0 for a, b in zip(y, pred))
    fp = sum(a == 0 and b == 1 for a, b in zip(y, pred))
    fn = sum(a == 1 and b == 0 for a, b in zip(y, pred))

    def divide(a, b):
        return a / b if b else 0.0

    sensitivity = divide(tp, tp + fn)
    specificity = divide(tn, tn + fp)

    return {
        "dataset": name,
        "images": len(rows),
        "positive": sum(y),
        "negative": len(y) - sum(y),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": divide(tp + tn, len(y)),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": divide(tp, tp + fp),
        "f1": divide(2 * tp, 2 * tp + fp + fn),
        "balanced_accuracy": (
            sensitivity + specificity
        ) / 2,
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(
            average_precision_score(y, scores)
        ),
        "brier_score": sum(
            (a - b) ** 2 for a, b in zip(y, scores)
        ) / len(y)
    }

results = [
    metrics(name, hashes)
    for name, hashes in memberships.items()
]

with (out / "diagnostic_predictions.csv").open(
    "w", encoding="utf-8", newline=""
) as stream:

    writer = csv.DictWriter(
        stream,
        fieldnames=list(next(iter(recorded.values())))
    )

    writer.writeheader()
    writer.writerows(recorded.values())

with (out / "v7_diagnostic_metrics.csv").open(
    "w", encoding="utf-8", newline=""
) as stream:

    writer = csv.DictWriter(
        stream,
        fieldnames=list(results[0])
    )

    writer.writeheader()
    writer.writerows(results)

print("\n=== REPRODUCED V7 DIAGNOSTIC METRICS ===")

for row in results:

    print(
        row["dataset"],
        f'ACC={row["accuracy"]:.4f}',
        f'SENS={row["sensitivity"]:.4f}',
        f'SPEC={row["specificity"]:.4f}',
        f'F1={row["f1"]:.4f}',
        f'AUC={row["roc_auc"]:.4f}'
    )

final = next(
    r for r in results
    if r["dataset"] == "TEST1016"
)

expected_counts = {
    "tp": 361,
    "tn": 530,
    "fp": 62,
    "fn": 63
}

counts_match = all(
    final[key] == value
    for key, value in expected_counts.items()
)

auc_match = round(final["roc_auc"], 4) == 0.9270

passed = counts_match and auc_match

report = {
    "method": "V7_K5_ABCD_HGB",
    "status": "PASS" if passed else "FAIL",
    "images_checked": len(recorded),
    "new_inference_images": len(recorded) - resumed,
    "resumed_images": resumed,
    "image_hash_verification": True,
    "datasets_evaluated": len(results),
    "test1016_confusion_matrix_match": counts_match,
    "test1016_rounded_roc_auc_match": auc_match,
    "per_image_frozen_score_equivalence_checked": False,
    "model_retraining_performed": False,
    "score_is_calibrated": False,
    "clinical_validation_completed": False,
    "full_historical_reexecution_verified": False,
    "results": results
}

(out / "v7_live_reproduction_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n=== V7 LIVE REPRODUCTION RESULT ===")
print("IMAGES:", len(recorded))
print("DATASETS:", len(results))
print("CONFUSION MATRIX MATCH:", counts_match)
print("ROC-AUC MATCH (4 DECIMALS):", auc_match)
print("STATUS:", report["status"])

assert passed, "Frozen aggregate benchmark differs."
