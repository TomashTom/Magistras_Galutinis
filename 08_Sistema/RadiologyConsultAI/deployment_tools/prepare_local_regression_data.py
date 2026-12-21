import ast
import json
import shutil
import hashlib
from pathlib import Path

import pandas as pd

APP = Path(__file__).resolve().parents[1]
ROOT = APP.parents[2]

RESEARCH = (
    ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
)

TEST = (
    RESEARCH / "results/fusion_v6"
    / "final_test_evaluation/TEST212"
)

OUTPUT = APP / "deployment_tools/regression_data/TEST212"

SOURCE = APP / "ai-service/test_api_regression_212.py"

def sha256(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()

assert sha256(SOURCE) == (
    "8a4df59ef8a6e23040299dafe0f1fd9e5"
    "e0679b166f2704155844284ad113551"
)

manifest = pd.read_csv(
    TEST / "preparation/test212_evaluation_manifest.csv"
)

reference = pd.read_csv(
    TEST / "paired_comparison"
    / "fusion_v2_v6_all_paired_predictions.csv"
)

assert len(manifest) == 212
assert manifest["sha256"].is_unique
assert reference["sha256"].is_unique

SEED = 42

zones = (
    manifest["gt_zone"]
    .astype(str).str.strip().str.lower()
)

positive = (
    manifest["gt_fracture"]
    .astype(str).str.strip().str.lower()
    .isin(["1", "1.0", "true"])
)

negative = (
    manifest["gt_fracture"]
    .astype(str).str.strip().str.lower()
    .isin(["0", "0.0", "false"])
)

source = SOURCE.read_text(encoding="utf-8-sig")
tree = ast.parse(source)

start = next(
    i for i, node in enumerate(tree.body)
    if isinstance(node, ast.Assign)
    and ast.unparse(node) == "selected = []"
)

end = next(
    i for i, node in enumerate(tree.body)
    if i > start
    and isinstance(node, ast.Assign)
    and ast.unparse(node).startswith(
        "selected = pd.concat("
    )
)

selection_tree = ast.Module(
    body=tree.body[start:end+1],
    type_ignores=[]
)

namespace = {
    "pd": pd,
    "manifest": manifest,
    "positive": positive,
    "negative": negative,
    "zones": zones,
    "SEED": SEED
}

exec(
    compile(selection_tree, str(SOURCE), "exec"),
    namespace
)

selected = namespace["selected"].copy()

assert len(selected) == 5
assert selected["sha256"].is_unique

print("=" * 65)
print("11.93.5.3.4.3 - LOCAL REGRESSION DATA PREPARATION")
print("=" * 65)

print("Original regression script SHA256: PASS")
print("TEST212 manifest rows:", len(manifest))
print("Original selection logic: REUSED")
print("Selected images:", len(selected))

print("\n[1] IMAGE PATH RESOLUTION")

prepared = []

for index, row in selected.iterrows():

    expected = str(row["sha256"]).lower()

    candidates = set()

    for value in row.values:

        if not isinstance(value, str):
            continue

        try:
            path = Path(value)

            if path.suffix.lower() not in (
                ".png", ".jpg", ".jpeg", ".bmp",
                ".tif", ".tiff"
            ):
                continue

            possible = (
                path,
                RESEARCH / path,
                ROOT / path,
                TEST / path
            )

            for candidate in possible:

                if candidate.is_file():
                    candidates.add(candidate.resolve())

        except (OSError, ValueError):
            continue

    verified = sorted(
        path for path in candidates
        if sha256(path) == expected
    )

    assert verified, (
        "No image matching expected SHA256",
        index,
        expected,
        row.to_dict()
    )

    original = verified[0]

    name = (
        f"case_{index+1:02d}_"
        f"{expected[:12]}"
        f"{original.suffix.lower()}"
    )

    destination = OUTPUT / "images" / name

    prepared.append({
        "index": int(index),
        "original": original,
        "destination": destination,
        "sha256": expected,
        "gt_zone": str(row["gt_zone"]),
        "gt_fracture": str(row["gt_fracture"])
    })

    print(
        f"CASE {index+1:02d}",
        "|", row["gt_zone"],
        "| SHA256: PASS"
    )

reference_index = reference.set_index("sha256")

selected_reference = reference_index.loc[
    selected["sha256"].tolist()
].reset_index()

assert len(selected_reference) == 5

OUTPUT.mkdir(parents=True, exist_ok=True)
(OUTPUT / "images").mkdir(exist_ok=True)

records = []

for item in prepared:

    destination = item["destination"]

    if destination.exists():

        assert sha256(destination) == item["sha256"]

    else:

        shutil.copy2(
            item["original"],
            destination
        )

    assert sha256(destination) == item["sha256"]

    records.append({
        "case_id": f"CASE_{item['index']+1:02d}",
        "sha256": item["sha256"],
        "gt_zone": item["gt_zone"],
        "gt_fracture": item["gt_fracture"],
        "relative_image_path": (
            destination.relative_to(OUTPUT).as_posix()
        )
    })

local_manifest = OUTPUT / "selected_images.csv"
local_reference = OUTPUT / "reference_predictions.csv"

pd.DataFrame(records).to_csv(
    local_manifest, index=False
)

selected_reference.to_csv(
    local_reference, index=False
)

report = {
    "seed": SEED,
    "selection_logic": "ORIGINAL_AST_REUSED",
    "image_count": len(records),
    "source_script_sha256": sha256(SOURCE),
    "manifest_sha256": sha256(local_manifest),
    "reference_sha256": sha256(local_reference),
    "images": records,
    "probability_tolerance": 0.001,
    "bbox_tolerance": 0.001,
    "zone_score_tolerance": 0.001,
    "prediction_test_completed": False
}

(OUTPUT / "regression_data_manifest.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n[2] LOCAL TEST DATA")

print("Images copied and verified: 5/5")
print("Reference predictions:", len(selected_reference))
print("Reference columns:", len(selected_reference.columns))

print("\n[3] ORIGINAL COMPARISON LOGIC")

lines = source.splitlines()

for number in range(225, min(300, len(lines))):

    line = lines[number]

    if line.strip():
        print(f"{number+1:4} | {line}")

print("\n" + "=" * 65)
print("Local regression dataset: READY")
print("Original research: READ ONLY")
print("Prediction test: NOT YET")
print("STATUS: PASS")
print("=" * 65)
