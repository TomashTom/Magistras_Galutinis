
# Portable experiment workspace paths
import os as _v7_os
from pathlib import Path as _V7Path

_v7_script = _V7Path(__file__).resolve()

_v7_default_root = (
    _v7_script.parents[4]
    if _v7_script.parents[1].name == "14_Full_Fusion_V7"
    else _v7_script.parents[3]
)

_V7_ROOT = _V7Path(
    _v7_os.environ.get(
        "MAGISTRAS_ROOT",
        str(_v7_default_root)
    )
).resolve()

_V7_HISTORY = _V7Path(
    _v7_os.environ.get(
        "MAGISTRAS_HISTORY",
        str(_V7_ROOT.parent / "Magistras_Galutinis")
    )
).resolve()


from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import pandas as pd

ROOT = Path(str(_V7_ROOT))
P = ROOT/"Magistras_Naujas_Nepriklausomas_Tyrimas"
V7 = P/"Full_Fusion_V7_Experimental"

FINAL = Path(
    str(_V7_HISTORY)
)

OUT = V7/"results/scientific_terminology"

OUT.mkdir(parents=True,exist_ok=True)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

print("="*70)
print("V7.51.5.1 - MASTER THESIS TERMINOLOGY INVENTORY")
print("="*70)

# ============================================================
# 1. Verify frozen V7 configuration
# ============================================================

lock_path = (
    V7/"results/final_method_selection/"
    "full_fusion_v7_final_method_lock.json"
)

LOCK_SHA = (
    "500dc9154c7537947fccb5913141fefb7b50a7e5f7d88da35a406940b4cd16bd"
)

assert sha(lock_path)==LOCK_SHA

lock = read_json(lock_path)

print("Final V7 method lock: PASS")

# ============================================================
# 2. Research locations
# ============================================================

locations = [
    ("V2_LEGACY",ROOT/"results"),
    ("V3_V6_RESEARCH",P/"results"),
    ("V7_RESEARCH",V7/"results"),
    ("FINAL_EXPERIMENTS",FINAL/"reproduce/experiments"),
    ("FINAL_SCIENTIFIC",FINAL/"results/final_scientific_results")
]

locations = [
    (name,path)
    for name,path in locations
    if path.is_dir()
]

assert locations

# ============================================================
# 3. Identify relevant terminology columns
# ============================================================

column_names = {
    "model",
    "model_id",
    "model_name",
    "architecture",
    "arch",
    "method",
    "method_id",
    "method_name",
    "candidate",
    "candidate_id",
    "classifier",
    "classifier_mix",
    "detector",
    "detector_mix",
    "anatomy",
    "anatomy_mix",
    "gradcam",
    "cam_method",
    "zone_method",
    "family",
    "algorithm",
    "feature_set",
    "feature_group",
    "ensemble",
    "mix",
    "mix_id",
    "strategy",
    "fusion_method",
    "variant",
    "version",
    "dataset",
    "cohort",
    "subset",
    "reference",
    "method_a",
    "method_b",
    "scenario",
    "endpoint",
    "metric",
    "source",
    "configuration",
    "config_name",
    "model_a",
    "model_b",
    "base_model",
    "weighting",
    "ranking_method",
    "calibration",
    "cam_variant"
}

json_keys = column_names | {
    "selected_candidate",
    "primary_candidate",
    "full_fusion_candidate",
    "selected_method",
    "selected_model",
    "primary_model",
    "primary",
    "selected_mix",
    "system_name",
    "combination",
    "diagnostic_algorithm",
    "control_method",
    "original_baseline"
}

excluded_dirs = {
    "scientific_terminology",
    "test1016_inference",
    "primary108_inference",
    "__pycache__",
    ".venv",
    ".git"
}

records = []
file_records = []
errors = []
seen = set()

def add_record(scope,path,field,value):

    if not isinstance(value,str):
        return

    value = value.strip()

    if not value or len(value)>180:
        return

    if "\n" in value or "\r" in value:
        return

    if re.fullmatch(r"[a-fA-F0-9]{64}",value):
        return

    if re.fullmatch(r"[-+]?\d+(\.\d+)?",value):
        return

    records.append({
        "scope":scope,
        "field":field,
        "technical_id":value,
        "source_file":str(path)
    })

def scan_json(obj,scope,path,prefix=""):

    if isinstance(obj,dict):

        for key,value in obj.items():

            key_str = str(key)
            field = key_str.lower()

            current = (
                f"{prefix}.{key_str}"
                if prefix else key_str
            )

            if field in json_keys:

                if isinstance(value,str):
                    add_record(
                        scope,path,current,value
                    )

                elif isinstance(value,list):

                    for item in value:
                        if isinstance(item,str):
                            add_record(
                                scope,path,current,item
                            )

            if isinstance(value,(dict,list)):
                scan_json(
                    value,scope,path,current
                )

    elif isinstance(obj,list):

        for item in obj:
            if isinstance(item,(dict,list)):
                scan_json(
                    item,scope,path,prefix
                )

# ============================================================
# 4. Scan research CSV and JSON files
# ============================================================

for scope,base in locations:

    before = len(file_records)

    paths = sorted(
        list(base.rglob("*.csv"))+
        list(base.rglob("*.json"))
    )

    for path in paths:

        rel = path.relative_to(base)

        if any(
            part in excluded_dirs
            for part in rel.parts
        ):
            continue

        resolved = str(path.resolve()).lower()

        if resolved in seen:
            continue

        seen.add(resolved)

        try:

            if path.suffix.lower()==".csv":

                header = pd.read_csv(
                    path,nrows=0
                )

                selected = [
                    c for c in header.columns
                    if str(c).strip().lower()
                    in column_names
                ]

                if not selected:
                    continue

                df = pd.read_csv(
                    path,
                    usecols=selected,
                    dtype=str,
                    low_memory=False
                )

                for col in selected:

                    for value in df[col].dropna().unique():

                        add_record(
                            scope,path,col,str(value)
                        )

            else:

                obj = read_json(path)

                scan_json(
                    obj,scope,path
                )

            file_records.append({
                "scope":scope,
                "path":str(path),
                "format":path.suffix.lower(),
                "bytes":path.stat().st_size,
                "sha256":sha(path)
            })

        except Exception as exc:

            errors.append({
                "scope":scope,
                "path":str(path),
                "error":str(exc)
            })

    print(
        scope,
        "| inspected files:",
        len(file_records)-before
    )

assert records

# ============================================================
# 5. Build unique terminology inventory
# ============================================================

raw = pd.DataFrame(records).drop_duplicates()

raw = raw.sort_values([
    "technical_id","scope","field"
])

unique = raw.groupby(
    "technical_id"
).agg(
    occurrences=("source_file","size"),
    source_files=("source_file","nunique"),
    scopes=(
        "scope",
        lambda x:" | ".join(sorted(set(x)))
    ),
    fields=(
        "field",
        lambda x:" | ".join(sorted(set(x)))
    )
).reset_index()

# Preliminary classification only.
# No scientific names assigned yet.

def classify(value):

    s = str(value).upper()

    if re.match(r"^(TRAIN|VALID|VAL|TEST)\d*",s):
        return "DATASET"

    if "GRADCAM" in s or "GRAD-CAM" in s:
        return "EXPLAINABILITY"

    if re.match(r"^CAM[_-]",s):
        return "EXPLAINABILITY"

    if re.match(r"^Z\d{2}",s):
        return "ZONE_METHOD"

    if re.match(r"^V7_K\d",s):
        return "DIAGNOSTIC_CANDIDATE"

    if "MIX" in s or "WBF" in s:
        return "ENSEMBLE_OR_FUSION"

    if "YOLO" in s or "FASTERRCNN" in s or "FASTER_R" in s:
        return "DETECTION_OR_SEGMENTATION"

    if any(x in s for x in [
        "DENSENET","CONVNEXT",
        "EFFICIENTNET","RESNET","SWIN"
    ]):
        return "NEURAL_NETWORK"

    if any(x in s for x in [
        "LOGISTIC","GRADIENT_BOOSTING",
        "RANDOM_FOREST","EXTRA_TREES"
    ]):
        return "MACHINE_LEARNING"

    if s in {
        "A_CLASSIFIER",
        "B_DETECTOR",
        "AB_CLASSIFIER_DETECTOR",
        "ABC_ANATOMY",
        "ABCD_FULL",
        "CONTROL"
    }:
        return "FEATURE_GROUP"

    if re.match(r"^A[1-9]_",s):
        return "ANATOMY_CANDIDATE"

    return "OTHER_REQUIRES_REVIEW"

unique["preliminary_category"] = (
    unique.technical_id.map(classify)
)

summary = unique.groupby(
    "preliminary_category"
).size().reset_index(name="unique_ids")

raw_path = OUT/"terminology_source_occurrences.csv"
unique_path = OUT/"terminology_unique_ids.csv"
summary_path = OUT/"terminology_category_summary.csv"
files_path = OUT/"terminology_source_files.csv"
errors_path = OUT/"terminology_scan_errors.csv"

raw.to_csv(raw_path,index=False,encoding="utf-8-sig")
unique.to_csv(unique_path,index=False,encoding="utf-8-sig")
summary.to_csv(summary_path,index=False)
pd.DataFrame(file_records).to_csv(files_path,index=False)

pd.DataFrame(
    errors,
    columns=["scope","path","error"]
).to_csv(errors_path,index=False)

# ============================================================
# 6. Verify selected configuration sources
# ============================================================

component_records = []

for component,cfg in lock["components"].items():

    record = {
        "component":component,
        "method":cfg.get("method"),
        "config_verified":None
    }

    if "config_path" in cfg:

        path = P/cfg["config_path"]

        assert sha(path)==cfg["config_sha256"]

        record.update({
            "config_path":str(path),
            "config_sha256":sha(path),
            "config_verified":True
        })

    component_records.append(record)

component_path = OUT/"selected_component_registry.json"

component_path.write_text(
    json.dumps(
        component_records,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

# ============================================================
# 7. Final report
# ============================================================

assert sha(lock_path)==LOCK_SHA

report = {
    "status":(
        "TERMINOLOGY_INVENTORY_COMPLETE"
        if not errors else
        "TERMINOLOGY_INVENTORY_REVIEW_REQUIRED"
    ),
    "final_method_lock_sha256":LOCK_SHA,
    "research_locations":[
        {"scope":name,"path":str(path)}
        for name,path in locations
    ],
    "inspected_files":len(file_records),
    "terminology_occurrences":len(raw),
    "unique_technical_ids":len(unique),
    "preliminary_categories":len(summary),
    "scan_errors":len(errors),
    "scientific_names_assigned":False,
    "category_assignment_preliminary":True,
    "source_files_modified":False,
    "model_parameters_modified":False,
    "published_releases_modified":False,
    "artifacts":{
        p.name:sha(p)
        for p in [
            raw_path,
            unique_path,
            summary_path,
            files_path,
            errors_path,
            component_path
        ]
    }
}

(OUT/"terminology_inventory_report.json").write_text(
    json.dumps(report,indent=2,ensure_ascii=False),
    encoding="utf-8"
)

print("\n[1] TERMINOLOGY CATEGORIES")
print(summary.to_string(index=False))

print("\n[2] INVENTORY SUMMARY")
print("Inspected files:",len(file_records))
print("Terminology occurrences:",len(raw))
print("Unique technical IDs:",len(unique))
print("Scan errors:",len(errors))
print("Selected component configurations: PASS")

print("\n[3] MOST FREQUENT TECHNICAL IDS")

print(
    unique.nlargest(12,"source_files")[
        ["technical_id","source_files"]
    ].to_string(index=False)
)

print("\n"+"="*70)
print(report["status"])
print("SCIENTIFIC NAMES NOT YET ASSIGNED")
print("ORIGINAL RESULTS AND MODELS UNCHANGED")
print("FINAL V7 METHOD LOCK PRESERVED")
print("="*70)
