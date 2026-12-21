import ast
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST515"

CAM = RESULTS / "gradcam_mix_v1"

OUT = TEST / "gradcam_preparation"
OUT.mkdir(parents=True, exist_ok=True)

PRIMARY = "CAM_A"

print("=" * 75)
print("TEST515 - GRAD-CAM FINAL EVALUATION PREPARATION")
print("=" * 75)


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def entry(path):

    path = Path(path).resolve()

    return {
        "path": str(path),
        "sha256": sha(path)
    }


def verify(item):

    path = Path(item["path"])

    assert path.is_file(), path

    assert sha(path) == item["sha256"], path

    return path


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def save_csv(frame, name):

    path = OUT / f"{name}.csv"

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    return entry(path)


# ==================================================
# 1. Verify complete Fusion V6 freeze.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

assert sha(lock_path) == (
    FINAL / "fusion_v6_FROZEN.sha256"
).read_text(
    encoding="utf-8-sig"
).split()[0]


def verify_frozen():

    verify(lock["configuration"])
    verify(lock["source_code"])

    for component in lock["frozen_components"].values():

        for item in component.values():
            verify(item)

    for item in lock["algorithm_dependencies"].values():
        verify(item)

    for item in lock["model_artifacts"].values():
        verify(item)


verify_frozen()

print("Full Fusion V6 FROZEN: PASS")


# ==================================================
# 2. Verify completed detector scientific archive.
# ==================================================

archive_path = (

    RESULTS / "thesis_results_archive"
    / "final_test_results/TEST515/detection"
    / "archive_summary.json"
)

archive = read_json(archive_path)

assert archive["status"] == (
    "TEST515_DETECTOR_ARCHIVE_COMPLETE"
)

assert archive["total_methods"] == 52

assert archive["missing_mathematical_sources"] == []

print("Detector scientific archive: PASS")


# ==================================================
# 3. Verify protected TEST515.
# ==================================================

prep = read_json(

    TEST / "detector_preparation"
    / "test515_detector_preparation_report.json"
)

assert prep["status"] == "TEST515_DETECTOR_INPUTS_READY"

manifest_path = verify(prep["v5_manifest"])

manifest = pd.read_csv(
    manifest_path,
    keep_default_na=False
)

assert len(manifest) == 515
assert manifest.sha256.is_unique

assert manifest.label.sum() == 255
assert manifest.bbox_count.sum() == 260

protected = pd.read_csv(

    verify(lock["protected_test_registry"]),

    dtype=str
)

protected_ids = set(

    protected.loc[
        protected.test_set.eq("TEST515"),
        "sha256"
    ]
)

assert set(manifest.sha256) == protected_ids

for row in manifest.itertuples(index=False):

    assert sha(row.image_path) == row.sha256

    assert sha(row.label_path) == row.label_sha256

print("TEST515 images and annotations: PASS")


# ==================================================
# 4. Verify cached Anatomy MIX_E results.
# ==================================================

detector_report_path = (

    TEST / "detector_evaluation"
    / "frozen_detector_inference_report.json"
)

detector_report = read_json(detector_report_path)

assert detector_report["status"] == (

    "TEST515_FROZEN_DETECTOR_INFERENCE_COMPLETE"
)

assert detector_report["primary_anatomy_method"] == "MIX_E"

cache_path = verify(

    detector_report["outputs"]["cache_registry"]
)

cache = pd.read_csv(
    cache_path,
    keep_default_na=False
)

assert len(cache) == 515
assert cache.sha256.is_unique

assert set(cache.sha256) == protected_ids

manifest = manifest.merge(

    cache,

    on="sha256",

    how="left",

    validate="one_to_one"
)

anatomy_records = []

for row in manifest.itertuples(index=False):

    path = Path(row.anatomy_path)

    assert path.is_file()

    assert sha(path) == row.anatomy_sha256

    prediction_path = Path(row.prediction_path)

    assert sha(prediction_path) == row.prediction_sha256

    prediction = read_json(prediction_path)

    assert prediction["sha256"] == row.sha256

    with np.load(path, allow_pickle=False) as data:

        masks = data["masks"].astype(bool)

        union = data["union_mask"].astype(bool)

        assert masks.shape == (

            3,
            int(row.height),
            int(row.width)
        )

        assert union.shape == masks.shape[1:]

        assert np.array_equal(
            masks.any(axis=0),
            union
        )

        available = bool(union.any())

        assert available == bool(
            prediction["anatomy_available"]
        )

        anatomy_records.append({

            "sha256": row.sha256,

            "anatomy_available": available,

            "distal_pixels":
                int(masks[0].sum()),

            "proximal_pixels":
                int(masks[1].sum()),

            "shaft_pixels":
                int(masks[2].sum()),

            "union_pixels":
                int(union.sum()),

            "union_fraction":
                float(union.mean())
        })

anatomy_summary = pd.DataFrame(anatomy_records)

manifest = manifest.merge(

    anatomy_summary,

    on="sha256",

    validate="one_to_one"
)

print("Cached anatomy masks verified:", len(cache))

print(
    "Anatomy available:",
    int(manifest.anatomy_available.sum())
)


# ==================================================
# 5. Verify previous classifier and detector outputs.
# ==================================================

classifier_report_path = (

    TEST / "classifier_evaluation_complete"
    / "complete_classifier_evaluation_report.json"
)

classifier_report = read_json(classifier_report_path)

classifier = pd.read_csv(

    verify(
        classifier_report["outputs"]["all_predictions"]
    )
)

primary_classifier = classifier[

    classifier.model_id.eq("MIX_B")

][[

    "sha256",
    "label",
    "probability",
    "prediction"

]].rename(columns={

    "label": "classifier_gt_label",

    "probability": "classifier_probability",

    "prediction": "classifier_prediction"
})

assert len(primary_classifier) == 515

manifest = manifest.merge(

    primary_classifier,

    on="sha256",

    validate="one_to_one"
)

assert manifest.label.eq(
    manifest.classifier_gt_label
).all()

manifest["classifier_false_negative"] = (

    manifest.label.eq(1)

    & manifest.classifier_prediction.eq(0)
)

assert manifest.classifier_false_negative.sum() == 20

detector_cases = pd.read_csv(

    verify(
        detector_report["outputs"]["case_predictions"]
    )
)

primary_detector = detector_cases[

    detector_cases.method.eq("MIX_FULL_HYBRID")

][[

    "sha256",

    "top1_iou",

    "top1_hit50",

    "candidate_count"

]].rename(columns={

    "top1_iou": "detector_top1_iou",

    "top1_hit50": "detector_top1_hit50",

    "candidate_count": "detector_candidate_count"
})

assert len(primary_detector) == 515

manifest = manifest.merge(

    primary_detector,

    on="sha256",

    validate="one_to_one"
)

print("Cached classifier results: PASS")
print("Cached detector results: PASS")


# ==================================================
# 6. Frozen Grad-CAM configuration.
# ==================================================

cam_component = lock["frozen_components"]["GRADCAM"]

config_path = verify(cam_component["configuration"])

runtime_path = verify(cam_component["source_code"])

config = read_json(config_path)

print("\nFROZEN GRAD-CAM CONFIGURATION")

print("Configuration keys:", list(config))

for key in [

    "status",

    "default_method",

    "primary_method",

    "model_registry",

    "models",

    "methods",

    "anatomy_method",

    "output_contract"
]:

    if key not in config:
        continue

    value = config[key]

    if key in ["models", "model_registry"]:

        if isinstance(value, dict):

            print(key, ":", list(value))

        elif isinstance(value, list):

            print(key, "| rows:", len(value))

    elif key == "methods":

        if isinstance(value, dict):

            print("\nFROZEN METHODS")

            for name, cfg in value.items():

                print("\nMETHOD:", name)

                print(
                    json.dumps(
                        cfg,
                        indent=2,
                        ensure_ascii=False
                    )
                )

        else:

            print(
                json.dumps(
                    value,
                    indent=2,
                    ensure_ascii=False
                )
            )

    else:

        print(
            key,
            ":",
            json.dumps(
                value,
                ensure_ascii=False
            )
        )


# ==================================================
# 7. Original Grad-CAM runtime contract.
# ==================================================

text = runtime_path.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(text)

print("\nORIGINAL GRAD-CAM RUNTIME FUNCTIONS")

for node in tree.body:

    if isinstance(node, ast.FunctionDef):

        print(
            node.name,
            "(" + ast.unparse(node.args) + ")"
        )

    elif isinstance(node, ast.ClassDef):

        print("\nCLASS:", node.name)

        for method in node.body:

            if isinstance(method, ast.FunctionDef):

                print(

                    " ",

                    method.name,

                    "(" + ast.unparse(method.args) + ")"
                )

selected = {

    "predict_individual",

    "predict_all_methods",

    "fuse_cached",

    "predict",

    "prepare_anatomy",

    "build_anatomy_features"
}

print("\nRELEVANT INFERENCE IMPLEMENTATIONS")

for node in ast.walk(tree):

    if (

        isinstance(node, ast.FunctionDef)

        and node.name in selected
    ):

        print("\n" + ast.unparse(node))


# ==================================================
# 8. Identify existing Grad-CAM model and method
#    registries without creating new selections.
# ==================================================

registry_records = []

print("\nEXISTING GRAD-CAM REGISTRIES")

for path in sorted(CAM.rglob("*.csv")):

    name = path.name.lower()

    if not any(

        key in name

        for key in [

            "registry",

            "inventory",

            "method_summary",

            "model_summary",

            "inference_summary"
        ]
    ):
        continue

    try:

        frame = pd.read_csv(
            path,
            keep_default_na=False
        )

    except Exception:
        continue

    registry_records.append({

        "file": str(path.relative_to(CAM)),

        "path": str(path.resolve()),

        "rows": len(frame),

        "sha256": sha(path)
    })

    print(

        path.relative_to(CAM),

        "| rows:", len(frame),

        "| columns:", list(frame.columns)
    )

    if len(frame) <= 35:

        columns = [

            c for c in frame.columns

            if c in {

                "model_id",

                "method",

                "architecture",

                "cam_method",

                "layer",

                "layer_name",

                "target_layer",

                "status",

                "model",

                "variant"
            }
        ]

        if columns:

            print(
                frame[columns].to_string(index=False)
            )


# ==================================================
# 9. Find original Grad-CAM metric implementations.
# ==================================================

metric_records = []

print("\nORIGINAL GRAD-CAM METRIC FUNCTIONS")

for path in sorted(EXP.glob("*.py")):

    name = path.name.lower()

    if "gradcam" not in name:
        continue

    if name.startswith(("archive_", "prepare_")):
        continue

    try:

        source = path.read_text(
            encoding="utf-8-sig"
        )

        source_tree = ast.parse(source)

    except SyntaxError:
        continue

    for node in ast.walk(source_tree):

        if not isinstance(node, ast.FunctionDef):
            continue

        function_name = node.name.lower()

        if not any(

            key in function_name

            for key in [

                "metric",

                "evaluate",

                "pointing",

                "energy",

                "distance",

                "topk",

                "top_k",

                "inside_bbox"
            ]
        ):
            continue

        metric_records.append({

            "file": path.name,

            "function": node.name,

            "arguments": ast.unparse(node.args),

            "start_line": node.lineno,

            "end_line": node.end_lineno,

            "source_sha256": sha(path)
        })

        print(

            path.name,

            "|",

            node.name,

            "(" + ast.unparse(node.args) + ")"
        )


# ==================================================
# 10. Save immutable evaluation inputs.
# ==================================================

outputs = {

    "evaluation_manifest": save_csv(

        manifest,

        "test515_gradcam_evaluation_manifest"
    ),

    "anatomy_cache_audit": save_csv(

        anatomy_summary,

        "anatomy_cache_audit"
    ),

    "gradcam_registry_index": save_csv(

        pd.DataFrame(registry_records),

        "gradcam_registry_index"
    ),

    "metric_function_index": save_csv(

        pd.DataFrame(metric_records),

        "gradcam_metric_function_index"
    )
}

verify_frozen()

report = {

    "status": "TEST515_GRADCAM_INPUTS_READY",

    "test515_images": 515,

    "test514_images": 514,

    "positive_images": 255,

    "negative_images": 260,

    "ground_truth_boxes": 260,

    "verified_anatomy_cache_files": 515,

    "anatomy_available_images":
        int(manifest.anatomy_available.sum()),

    "classifier_false_negatives": 20,

    "primary_gradcam_method": PRIMARY,

    "original_registry_files":
        len(registry_records),

    "original_metric_functions":
        len(metric_records),

    "known_duplicate_sha256":
        prep["known_duplicate_sha256"],

    "frozen_integrity_verified": True,

    "existing_classifier_results_reused": True,

    "existing_detector_results_reused": True,

    "existing_anatomy_masks_reused": True,

    "new_model_inference": False,

    "parameter_optimization": False,

    "test_based_model_selection": False,

    "fusion_frozen_lock": entry(lock_path),

    "gradcam_configuration": entry(config_path),

    "gradcam_runtime": entry(runtime_path),

    "outputs": outputs
}

(OUT / "test515_gradcam_preparation_report.json").write_text(

    json.dumps(
        report,
        indent=2,
        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key: value

    for key, value in report.items()

    if not isinstance(value, dict)

}, indent=2))

print("\nRESULTS:", OUT)

