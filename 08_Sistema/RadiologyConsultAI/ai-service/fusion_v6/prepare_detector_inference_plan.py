import json
import hashlib
from pathlib import Path
from collections import defaultdict

import pandas as pd

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent

ROOT = EXP / "results/detector_mix_v1"
VAL = ROOT / "validation_final"
OUT = ROOT / "inference_plan"

OUT.mkdir(parents=True, exist_ok=True)

registry = pd.read_csv(
    ROOT / "registry/detector_model_registry.csv",
    dtype=str
).fillna("")

lock_path = VAL / "_FROZEN.json"

lock = json.loads(
    lock_path.read_text(encoding="utf-8-sig")
)

assert lock["status"] == "FROZEN"
assert len(registry) == 47
assert registry.model_id.is_unique

def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()

print("=" * 80)
print("DETECTOR MIX - INFERENCE EXECUTION PLAN")
print("=" * 80)

# ==================================================
# Verify frozen VALID manifests.
# ==================================================

manifests = {}

for group, config in lock[
    "comparison_groups"
].items():

    path = Path(config["path"])

    assert path.is_file()
    assert sha256_file(path) == config["sha256"]

    frame = pd.read_csv(
        path,
        dtype=str
    ).fillna("")

    assert len(frame) == config["images"]
    assert frame.sha256.is_unique

    manifests[group] = frame

    print(
        f"{group}: {len(frame)} images | "
        f"{len(config['models'])} models | VERIFIED"
    )

# ==================================================
# Verify source audit integrity.
# ==================================================

for reference, expected in lock[
    "source_sha256"
].items():

    path = Path(reference)

    assert path.is_file()
    assert sha256_file(path) == expected

print("\nFrozen source audit: VERIFIED")

# ==================================================
# Create unique model-image inference jobs.
# ==================================================

jobs = {}

group_jobs = []

for group, config in lock[
    "comparison_groups"
].items():

    frame = manifests[group]

    for model_id in config["models"]:

        for row in frame.itertuples(index=False):

            key = (
                model_id,
                row.sha256
            )

            if key not in jobs:

                jobs[key] = {
                    "model_id": model_id,
                    "sha256": row.sha256,
                    "image_identity": row.image_identity,
                    "image_path": row.image_path,
                    "width": int(row.width),
                    "height": int(row.height),
                    "groups": set()
                }

            jobs[key]["groups"].add(group)

            group_jobs.append({
                "group": group,
                "model_id": model_id,
                "case_id": row.case_id,
                "sha256": row.sha256
            })

records = []

for key, item in jobs.items():

    records.append({
        **item,

        "groups": ";".join(
            sorted(item["groups"])
        ),

        "group_count": len(
            item["groups"]
        ),

        "status": "PENDING"
    })

plan = pd.DataFrame(records)

assert not plan.duplicated([
    "model_id", "sha256"
]).any()

plan = plan.merge(
    registry[[
        "model_id",
        "architecture_family",
        "weights_path",
        "checkpoint_sha256",
        "state_dict_sha256",
        "imgsz"
    ]],
    on="model_id",
    how="left",
    validate="many_to_one"
)

assert plan.architecture_family.notna().all()

# ==================================================
# Verify checkpoints before inference.
# ==================================================

print("\nCHECKPOINT INTEGRITY")

checkpoint_records = []

for row in registry.itertuples(index=False):

    path = Path(row.weights_path)

    assert path.is_file(), path

    actual = sha256_file(path)

    assert actual == row.checkpoint_sha256, (
        row.model_id
    )

    checkpoint_records.append({
        "model_id": row.model_id,
        "architecture_family": row.architecture_family,
        "weights_path": str(path),
        "checkpoint_sha256": actual,
        "status": "VERIFIED"
    })

print(
    f"Verified checkpoints: "
    f"{len(checkpoint_records)}/{len(registry)}"
)

# ==================================================
# Protected image safety check.
# ==================================================

protected = pd.read_csv(
    EXP / "results/classifier_mix_v1/optimization_validation/protected_test_identities.csv",
    dtype=str
)

identities = pd.read_csv(
    ROOT / "duplicate_decisions_final/final_detector_identity_registry.csv",
    dtype=str
).fillna("")

blocked = set(
    identities.loc[
        identities.blocked_from_optimization
        .str.lower().eq("true"),
        "sha256"
    ]
)

assert not (
    set(plan.sha256)
    & set(protected.sha256)
)

assert not (
    set(plan.sha256)
    & blocked
)

print("Protected image safety: PASS")

# ==================================================
# Save execution plan.
# ==================================================

plan = plan.sort_values([
    "architecture_family",
    "model_id",
    "sha256"
]).reset_index(drop=True)

plan.insert(
    0,
    "job_id",
    [
        f"DET_JOB_{i:06d}"
        for i in range(1, len(plan) + 1)
    ]
)

plan.to_csv(
    OUT / "unique_detector_inference_jobs.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(group_jobs).to_csv(
    OUT / "group_inference_memberships.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(checkpoint_records).to_csv(
    OUT / "checkpoint_integrity.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = plan.groupby([
    "architecture_family",
    "model_id"
]).agg(
    unique_images=("sha256", "nunique"),
    group_memberships=("group_count", "sum")
).reset_index()

summary.to_csv(
    OUT / "model_inference_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nMODEL EXECUTION PLAN")

print(summary.to_string(index=False))

print("\nARCHITECTURE EXECUTION SUMMARY")

print(
    summary.groupby(
        "architecture_family"
    ).agg(
        models=("model_id", "nunique"),
        unique_inference_jobs=("unique_images", "sum"),
        group_memberships=("group_memberships", "sum")
    ).to_string()
)

original_jobs = len(group_jobs)
unique_jobs = len(plan)

report = {
    "status": "DETECTOR_INFERENCE_PLAN_PREPARED",

    "detector_models": len(registry),

    "validation_groups": len(manifests),

    "unique_validation_images":
        int(plan.sha256.nunique()),

    "original_group_inference_jobs":
        original_jobs,

    "unique_inference_jobs":
        unique_jobs,

    "redundant_inference_jobs_removed":
        original_jobs - unique_jobs,

    "inference_reduction_percent":
        round(
            100 * (
                1 - unique_jobs / original_jobs
            ),
            4
        ),

    "verified_checkpoints":
        len(checkpoint_records),

    "frozen_validation_sha256":
        sha256_file(lock_path),

    "protected_image_overlap": 0,

    "registered_blocked_image_overlap": 0,

    "new_model_inference_performed": False,

    "new_training_performed": False,

    "test_datasets_modified": False
}

(OUT / "inference_plan_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))
print("\nRESULTS:", OUT)

