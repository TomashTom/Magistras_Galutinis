import ast
import json
import hashlib
import time
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.ndimage import distance_transform_edt

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"

BASE = FUSION / "localization_transfer"

OUT = BASE / "full348_candidate_features"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

INDIVIDUAL = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A"
]

HYBRID = "MIX_FULL_HYBRID"

CAM_METHODS = [
    "CAM_A", "CAM_B", "CAM_C", "CAM_D",
    "CAM_E", "CAM_F", "CAM_G"
]

HEATMAP_METHODS = [
    method for method in CAM_METHODS
    if method != "CAM_D"
]

BOX_COLS = ["x1", "y1", "x2", "y2"]

ZONE_NAMES = ["distal", "proximal", "shaft"]

RESOLUTION = 256

print("=" * 80)
print("FUSION V6 - FULL348 CANDIDATE FEATURES")
print("=" * 80)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1048576), b""
        ):
            h.update(block)

    return h.hexdigest()


def entry(path):

    return {
        "path": str(Path(path).resolve()),
        "sha256": sha256_file(path)
    }


def verify(item):

    path = Path(item["path"])

    assert sha256_file(path) == item["sha256"], path

    return path


def verify_file(path, digest):

    path = Path(path)

    assert sha256_file(path) == digest, path

    return path


# ==================================================
# Verify frozen components.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

for name, item in prep["frozen_components"].items():

    assert read_json(
        verify(item)
    )["status"] == "FROZEN"

    print(name.upper(), "FROZEN: PASS")


# ==================================================
# Verify previous algorithm transfer.
# ==================================================

transfer_path = (
    BASE / "localization_transfer_report.json"
)

transfer = read_json(transfer_path)

assert transfer["status"] == (
    "FUSION_V6_LOCALIZATION_TRANSFER_PREPARED"
)

source_path = verify(
    transfer["source_registry"][
        "build_fusion_v6_candidate_features.py"
    ]
)

schema_path = verify(
    transfer["candidate_feature_schema"]
)

expected_columns = read_json(schema_path)

assert len(expected_columns) == 227

print("Original feature implementation: PASS")


# ==================================================
# Load original mathematical functions using AST.
#
# The original main program is not executed.
# ==================================================

source = source_path.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

required_functions = {

    "safe_divide",

    "area",

    "iou_against",

    "pixel_bounds",

    "integral_image",

    "integral_sum",

    "point_features",

    "prepare_heatmap",

    "heatmap_features",

    "prepare_anatomy",

    "anatomy_features",

    "prepare_detector_groups",

    "detector_features"
}

nodes = [

    node for node in tree.body

    if isinstance(node, ast.FunctionDef)

    and node.name in required_functions
]

assert {
    node.name for node in nodes
} == required_functions

# Preserve the original EPS constant.

eps_nodes = []

for node in tree.body:

    if isinstance(node, ast.Assign):

        if any(

            isinstance(target, ast.Name)

            and target.id == "EPS"

            for target in node.targets
        ):

            eps_nodes.append(node)

    elif isinstance(node, ast.AnnAssign):

        if (

            isinstance(node.target, ast.Name)

            and node.target.id == "EPS"
        ):

            eps_nodes.append(node)

assert len(eps_nodes) == 1

namespace = {

    "np": np,

    "pd": pd,

    "Path": Path,

    "distance_transform_edt":
        distance_transform_edt,

    "INDIVIDUAL": INDIVIDUAL,

    "HYBRID": HYBRID,

    "CAM_METHODS": CAM_METHODS,

    "HEATMAP_METHODS": HEATMAP_METHODS,

    "ZONE_NAMES": ZONE_NAMES,

    "BOX_COLS": BOX_COLS,

    "RESOLUTION": RESOLUTION
}

module = ast.Module(

    body=eps_nodes + nodes,

    type_ignores=[]
)

exec(

    compile(
        module,
        str(source_path),
        "exec"
    ),

    namespace
)

for name in required_functions:

    globals()[name] = namespace[name]

EPS = namespace["EPS"]

print("Original functions loaded:", len(nodes))
print("Original EPS:", EPS)


# ==================================================
# Reuse original candidate feature computation.
#
# Extract the original per-candidate loop instead
# of independently rewriting its formulas.
# ==================================================

candidate_loop = None

for node in ast.walk(tree):

    if not isinstance(node, ast.For):
        continue

    if not isinstance(node.target, ast.Name):
        continue

    if node.target.id != "candidate":
        continue

    loop_source = ast.get_source_segment(
        source, node
    )

    if (

        "detector_features(" in loop_source

        and "anatomy_features(" in loop_source

        and "point_features(" in loop_source

        and "heatmap_features(" in loop_source

        and "records.append(record)" in loop_source

    ):

        candidate_loop = node
        break

assert candidate_loop is not None, (
    "Original candidate loop not found"
)

loop_module = ast.Module(

    body=[candidate_loop],

    type_ignores=[]
)

loop_code = compile(

    loop_module,

    str(source_path),

    "exec"
)

print("Original candidate computation: LOADED")


# ==================================================
# Verify candidate registry.
# ==================================================

candidate_report_path = (

    BASE / "full348_candidates"

    / "full348_candidate_report.json"
)

candidate_report = read_json(
    candidate_report_path
)

assert candidate_report["status"] == (
    "FULL348_LOCALIZATION_CANDIDATES_PREPARED"
)

candidates = pd.read_csv(

    verify(
        candidate_report["outputs"][
            "all_bbox_candidates"
        ]
    ),

    keep_default_na=False
)

assert len(candidates) == 44011

assert candidates.candidate_id.is_unique

assert candidates.sha256.nunique() == 348

candidate_groups = {

    digest: group.copy()

    for digest, group in candidates.groupby(
        "sha256", sort=False
    )
}

print("Candidate registry: PASS")


# ==================================================
# Verify inference registries.
# ==================================================

INFERENCE = FUSION / "final_zone_inference"

registries = {}

inference_reports = {}

for component in ["anatomy", "gradcam"]:

    path = (

        INFERENCE / component

        / f"{component}_inference_report.json"
    )

    report = read_json(path)

    assert report["status"] == (

        f"FINAL_ZONE_{component.upper()}_INFERENCE_COMPLETE"
    )

    assert report["inference_errors"] == 0

    frame = pd.read_csv(

        verify(report["prediction_manifest"]),

        keep_default_na=False
    )

    assert len(frame) == 348

    assert frame.sha256.is_unique

    assert set(frame.sha256) == set(
        candidates.sha256
    )

    registries[component] = frame.set_index(
        "sha256"
    )

    inference_reports[component] = entry(path)

    print(component.upper(), "REGISTRY: PASS")

anat = registries["anatomy"]

cam = registries["gradcam"]

protected = pd.read_csv(

    verify(prep["protected_test_registry"]),

    dtype=str
)

assert not (

    set(candidates.sha256)

    & set(protected.sha256)
)

print("Protected TEST separation: PASS")


# ==================================================
# Calculate original features for all candidates.
#
# No GT data is loaded into this computation.
# ==================================================

records = []

first_checked = False

for index, (digest, frame) in enumerate(

    candidate_groups.items(), 1
):

    ar = anat.loc[digest]
    cr = cam.loc[digest]

    height = int(ar.height)
    width = int(ar.width)

    # Original anatomy implementation.

    anatomy = prepare_anatomy(

        verify_file(
            ar.mask_path,
            ar.mask_sha256
        ),

        height,

        width
    )

    # Restore original ranked CAM points.

    point_record = read_json(

        verify_file(

            cr.points_path,

            cr.points_sha256
        )
    )

    assert point_record["sha256"] == digest

    points = {

        method:

            point_record["methods"][method]["points"]

        for method in CAM_METHODS
    }

    # Original heatmap implementation.

    with np.load(

        verify_file(

            cr.heatmap_path,

            cr.heatmap_sha256
        ),

        allow_pickle=False

    ) as data:

        heatmaps = {

            method: prepare_heatmap(data[method])

            for method in HEATMAP_METHODS
        }

    detector_groups = prepare_detector_groups(
        frame
    )

    before = len(records)

    # Execute the original feature computation
    # with the current image's cached predictions.

    namespace.update({

        "digest": digest,

        "frame": frame,

        "height": height,

        "width": width,

        "anatomy": anatomy,

        "points": points,

        "heatmaps": heatmaps,

        "detector_groups": detector_groups,

        "records": records
    })

    exec(loop_code, namespace)

    assert len(records)-before == len(frame)

    if not first_checked:

        actual_columns = set(records[-1])

        missing = (
            set(expected_columns)-actual_columns
        )

        extra = (
            actual_columns-set(expected_columns)
        )

        assert not missing, (
            "Missing columns", sorted(missing)
        )

        assert not extra, (
            "Unexpected columns", sorted(extra)
        )

        print("\nFIRST IMAGE FEATURE CHECK")

        print("Candidates:", len(frame))
        print("Expected columns:", len(expected_columns))
        print("Actual columns:", len(actual_columns))
        print("Feature schema: PASS")

        first_checked = True

    if index % 50 == 0 or index == 348:

        print(

            f"IMAGE {index}/348"

            f" | features={len(records)}"

            f" | seconds={time.perf_counter()-START:.1f}",

            flush=True
        )


# ==================================================
# Feature integrity.
# ==================================================

features = pd.DataFrame(records)

assert len(features) == len(candidates)

assert features.candidate_id.is_unique

assert set(features.candidate_id) == set(
    candidates.candidate_id
)

assert set(features.columns) == set(
    expected_columns
)

features = features[expected_columns]

numeric = features.select_dtypes(
    include=[np.number]
)

assert numeric.shape[1] == 223

assert np.isfinite(
    numeric.to_numpy()
).all()

assert not features.isna().any().any()

assert not any(

    col in features.columns

    for col in [

        "label",

        "gt_zone",

        "max_gt_iou",

        "target_iou50",

        "target_iou75"
    ]
)

# Check original coordinates and detector scores.

control = features.merge(

    candidates[[

        "candidate_id",

        "x1", "y1", "x2", "y2",

        "detector_score"

    ]],

    on="candidate_id",

    suffixes=("_feature", "_original"),

    validate="one_to_one"
)

max_difference = 0.0

for name in BOX_COLS + ["detector_score"]:

    difference = np.abs(

        control[f"{name}_feature"]

        - control[f"{name}_original"]
    ).max()

    max_difference = max(

        max_difference,

        float(difference)
    )

assert max_difference < 1e-10

print("\nFEATURE INTEGRITY: PASS")
print("Rows:", len(features))
print("Columns:", len(features.columns))
print("Numeric columns:", numeric.shape[1])
print("NaN values:", int(features.isna().sum().sum()))
print("Infinite values:", int(np.isinf(numeric.to_numpy()).sum()))
print("Coordinate/score difference:", max_difference)


# ==================================================
# Compact feature diagnostics.
# ==================================================

diagnostics = features.groupby(
    "source_model"
).agg(

    candidates=("candidate_id", "size"),

    images=("sha256", "nunique"),

    mean_score=("detector_score", "mean"),

    mean_consensus=(
        "detector_consensus50_fraction",
        "mean"
    ),

    mean_anatomy=(
        "anatomy_bbox_fraction",
        "mean"
    ),

    mean_cam_energy=(
        "cam_consensus_energy_mean",
        "mean"
    )
).reset_index()

print("\nFEATURE SUMMARY BY MODEL")

print(
    diagnostics.round(5).to_string(index=False)
)

constant_columns = [

    column for column in numeric.columns

    if numeric[column].nunique() == 1
]


# ==================================================
# Save artifacts.
# ==================================================

features_path = OUT / "candidate_features.csv"

features.to_csv(

    features_path,

    index=False,

    encoding="utf-8-sig"
)

diagnostics_path = OUT / "feature_diagnostics.csv"

diagnostics.to_csv(

    diagnostics_path,

    index=False,

    encoding="utf-8-sig"
)

# Preserve the exact extracted computation.

implementation_path = (

    OUT / "original_feature_implementation.txt"
)

implementation_path.write_text(

    "\n\n".join(

        ast.get_source_segment(source,node)

        for node in eps_nodes+nodes+[candidate_loop]
    ),

    encoding="utf-8"
)

# Verify original source was not modified.

verify(

    transfer["source_registry"][
        "build_fusion_v6_candidate_features.py"
    ]
)

for item in prep["frozen_components"].values():

    verify(item)

report = {

    "status":

        "FULL348_LOCALIZATION_CANDIDATE_FEATURES_COMPLETE",

    "images": features.sha256.nunique(),

    "candidate_rows": len(features),

    "feature_columns": len(features.columns),

    "numeric_columns": numeric.shape[1],

    "original_functions_reused": len(nodes),

    "original_candidate_loop_reused": True,

    "original_feature_schema_matched": True,

    "constant_numeric_columns": constant_columns,

    "nan_values": 0,

    "infinite_values": 0,

    "maximum_coordinate_score_difference":

        max_difference,

    "gt_used_for_feature_computation": False,

    "calibration_applied": False,

    "new_parameters_fitted": False,

    "new_model_inference": False,

    "model_weights_modified": False,

    "original_source_modified": False,

    "historical_numeric_reproduction_verified": False,

    "protected_test_images_used": False,

    "candidate_features": entry(features_path),

    "feature_diagnostics": entry(diagnostics_path),

    "extracted_implementation":

        entry(implementation_path),

    "candidate_report":

        entry(candidate_report_path),

    "transfer_report":

        entry(transfer_path),

    "inference_reports":

        inference_reports,

    "runtime_seconds":

        time.perf_counter()-START
}

(OUT / "full348_candidate_features_report.json").write_text(

    json.dumps(

        report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({

    key:value

    for key,value in report.items()

    if not isinstance(value,dict)

},indent=2))

print("\nRESULTS:",OUT)

