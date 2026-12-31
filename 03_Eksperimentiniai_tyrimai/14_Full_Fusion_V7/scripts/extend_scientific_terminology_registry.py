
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
import json
import hashlib
import re
import pandas as pd

V7 = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental'))
OUT = V7 / "results/scientific_terminology"

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

print("=" * 70)
print("V7.51.5.4.2 - CONTEXTUAL TERMINOLOGY EXTENSION")
print("=" * 70)

lock = V7 / "results/final_method_selection/full_fusion_v7_final_method_lock.json"

LOCK_SHA = "500dc9154c7537947fccb5913141fefb7b50a7e5f7d88da35a406940b4cd16bd"

assert sha(lock) == LOCK_SHA

core_report = read_json(
    OUT / "core_terminology_registry_report.json"
)

for name, digest in core_report["artifacts"].items():
    assert sha(OUT / name) == digest, name

core = read_json(
    OUT / "scientific_terminology_registry.json"
)

package = read_json(
    OUT / "master_thesis_semantic_review.json"
)

assert package["final_method_lock_sha256"] == LOCK_SHA

print("Core registry integrity: PASS")
print("Final V7 method lock: PASS")

# 1. Contextual registry

entries = {
    (e["context"], e["technical_id"]): dict(e)
    for e in core["entries"]
}

initial_count = len(entries)

def add(context, technical, lt, en, short, status):

    key = (context, technical)

    if key in entries:
        return

    entries[key] = {
        "context": context,
        "technical_id": technical,
        "name_lt": lt,
        "name_en": en,
        "abbreviation": short,
        "plot_label_lt": short,
        "plot_label_en": short,
        "status": status
    }

# 2. Standard architecture aliases

architectures = {
    "DenseNet161": "DenseNet161",
    "ConvNeXtTiny": "ConvNeXt-Tiny",
    "ConvNeXt-Tiny": "ConvNeXt-Tiny",
    "EfficientNetV2S": "EfficientNetV2-S",
    "EfficientNetV2-S": "EfficientNetV2-S",
    "ResNet50": "ResNet50",
    "SwinTiny": "Swin-Tiny",
    "Swin-Tiny": "Swin-Tiny",
    "FASTER_RCNN": "Faster R-CNN",
    "FasterRCNN": "Faster R-CNN",
    "Faster R-CNN": "Faster R-CNN",
    "YOLOV8": "YOLOv8",
    "YOLO11": "YOLO11",
    "YOLO26": "YOLO26",
    "YOLOv8s": "YOLOv8s",
    "YOLO11s": "YOLO11s",
    "YOLO26s": "YOLO26s",
    "YOLOv8s-seg": "YOLOv8s-seg"
}

for technical, name in architectures.items():
    add(
        "architecture", technical,
        name, name, name,
        "STANDARD_ARCHITECTURE_ALIAS"
    )

# 3. Dataset sources

for name in [
    "MURA",
    "PediaSHF",
    "FracAtlas",
    "BoneFract",
    "Mendeley"
]:
    add(
        "source", name,
        name, name, name,
        "SOURCE_LABEL"
    )

# 4. Historical test cohorts

datasets = [
    (
        "TEST50",
        "50 vaizdų testavimo rinkinys",
        "Test cohort of 50 images"
    ),
    (
        "TEST514",
        "514 vaizdų testavimo rinkinys",
        "Test cohort of 514 images"
    ),
    (
        "TEST1015",
        "Jungtinis 1015 vaizdų testavimo rinkinys",
        "Combined test cohort of 1015 images"
    ),
    (
        "POOLED804",
        "Jungtinis 804 vaizdų rinkinys",
        "Pooled cohort of 804 images"
    ),
    (
        "POOLED803",
        "Jungtinis 803 vaizdų rinkinys",
        "Pooled cohort of 803 images"
    )
]

for technical, lt, en in datasets:
    add(
        "dataset", technical,
        lt, en, technical,
        "PROJECT_DATASET_LABEL"
    )

# 5. Additional scientific metrics

metrics = [
    ("mAP50", "Vidutinis AP esant IoU = 0,50",
     "Mean AP at IoU = 0.50", "mAP50"),

    ("mAP50-95", "Vidutinis AP esant IoU nuo 0,50 iki 0,95",
     "Mean AP across IoU thresholds 0.50 to 0.95", "mAP50-95"),

    ("mean_iou", "Vidutinis IoU",
     "Mean IoU", "Mean IoU"),

    ("median_iou", "IoU mediana",
     "Median IoU", "Median IoU"),

    ("macro_f1", "Makrovidutinis F1 rodiklis",
     "Macro-averaged F1 score", "Macro F1"),

    ("source_macro_f1", "Šaltinių F1 rodiklių vidurkis",
     "Mean source-level F1 score", "Source Macro F1"),

    ("source_worst_f1", "Mažiausias šaltinio F1 rodiklis",
     "Worst source-level F1 score", "Worst Source F1"),

    ("top1_accuracy", "Top-1 tikslumas",
     "Top-1 accuracy", "Top-1"),

    ("top3_accuracy", "Top-3 tikslumas",
     "Top-3 accuracy", "Top-3"),

    ("top5_accuracy", "Top-5 tikslumas",
     "Top-5 accuracy", "Top-5")
]

for technical, lt, en, short in metrics:
    add(
        "metric", technical,
        lt, en, short,
        "STANDARD_METRIC_LABEL"
    )

# 6. Diagnostic candidate aliases

for e in core["entries"]:

    if e["context"] != "diagnostic_candidate":
        continue

    alias = e["abbreviation"]

    add(
        "diagnostic_candidate",
        alias,
        e["name_lt"],
        e["name_en"],
        alias,
        "CONTEXTUAL_ALIAS"
    )

# 7. Recognize explicit model architecture identifiers
# Only normalize typography; do not infer training methods.

model_pattern = re.compile(
    r"^(V[1-7])_"
    r"(DenseNet161|ConvNeXtTiny|EfficientNetV2S|"
    r"ResNet50|SwinTiny)"
    r"(?:_([A-Za-z0-9]+))?$"
)

detector_pattern = re.compile(
    r"^(YOLOv8s|YOLO11s|YOLO26s|FasterRCNN)"
    r"_(V[1-7])(?:_([A-Za-z0-9]+))?$"
)

review = []

field_context = {
    "architecture": "architecture",
    "arch": "architecture",
    "model": "model",
    "model_id": "model",
    "model_name": "model",
    "dataset": "dataset",
    "cohort": "dataset",
    "source": "source",
    "metric": "metric",
    "algorithm": "algorithm",
    "feature_set": "feature_set",
    "feature_group": "feature_group",
    "classifier": "classifier",
    "classifier_mix": "classifier",
    "detector": "detector",
    "detector_mix": "detector",
    "anatomy": "anatomy",
    "anatomy_mix": "anatomy",
    "gradcam": "gradcam",
    "zone_method": "zone"
}

for record in package["terminology_records"]:

    technical = record["technical_id"]
    field = record["field"].lower()
    scope = record["scope"]

    context = field_context.get(field)

    if scope == "V7" and field in {
        "candidate", "reference", "method",
        "method_a", "method_b"
    }:
        if ("diagnostic_candidate", technical) in entries:
            context = "diagnostic_candidate"

    if context == "model":

        m = model_pattern.fullmatch(technical)

        if m:
            version, arch, variant = m.groups()

            label = (
                f"{architectures[arch]} ({version}"
                + (f"-{variant}" if variant else "")
                + ")"
            )

            add(
                "model", technical,
                label, label, label,
                "TYPOGRAPHIC_NORMALIZATION_ONLY"
            )

        m = detector_pattern.fullmatch(technical)

        if m:
            arch, version, variant = m.groups()

            label = (
                f"{architectures[arch]} ({version}"
                + (f"-{variant}" if variant else "")
                + ")"
            )

            add(
                "model", technical,
                label, label, label,
                "TYPOGRAPHIC_NORMALIZATION_ONLY"
            )

    resolved = (
        context is not None
        and (context, technical) in entries
    )

    review.append({
        "scope": scope,
        "field": field,
        "technical_id": technical,
        "registry_context": context or "",
        "status": (
            "CONTEXTUAL_MATCH"
            if resolved else
            "SEMANTIC_REVIEW_REQUIRED"
        ),
        "source_tables": " | ".join(
            record["source_tables"]
        )
    })

# 8. Save separate extended registry

df = pd.DataFrame(entries.values())

assert not df.duplicated(
    ["context", "technical_id"]
).any()

audit = pd.DataFrame(review)

pending = audit[
    audit.status.eq("SEMANTIC_REVIEW_REQUIRED")
].copy()

registry = {
    "registry_version": "1.1-contextual",
    "scope": "MASTER_THESIS_V2_V7",
    "languages": ["LT", "EN"],
    "context_required": True,
    "full_historical_coverage_verified": False,
    "semantic_review_completed": False,
    "entries": list(entries.values()),
    "rules": core["rules"]
}

json_path = OUT / "scientific_terminology_registry_extended.json"
csv_path = OUT / "scientific_terminology_registry_extended.csv"
audit_path = OUT / "contextual_terminology_audit.csv"
pending_path = OUT / "contextual_semantic_review_pending.csv"

json_path.write_text(
    json.dumps(registry, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

df.to_csv(csv_path, index=False, encoding="utf-8-sig")
audit.to_csv(audit_path, index=False, encoding="utf-8-sig")
pending.to_csv(pending_path, index=False, encoding="utf-8-sig")

assert sha(lock) == LOCK_SHA

report = {
    "status": "CONTEXTUAL_EXTENSION_COMPLETE",
    "initial_registry_entries": initial_count,
    "extended_registry_entries": len(df),
    "contextual_records": len(audit),
    "contextual_matches": int(
        audit.status.eq("CONTEXTUAL_MATCH").sum()
    ),
    "pending_contextual_records": len(pending),
    "semantic_review_completed": False,
    "source_files_modified": False,
    "final_method_lock_sha256": LOCK_SHA,
    "artifacts": {
        p.name: sha(p)
        for p in [
            json_path, csv_path,
            audit_path, pending_path
        ]
    }
}

(OUT / "contextual_extension_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\n[1] REGISTRY SUMMARY")
print("Initial entries:", initial_count)
print("Extended entries:", len(df))
print("New entries:", len(df) - initial_count)

print("\n[2] CONTEXTUAL COVERAGE")
print(audit.groupby(["scope", "status"]).size().to_string())

print("\n[3] REMAINING REVIEW BY FIELD")
print(
    pending.groupby("field").technical_id.nunique()
    .sort_values(ascending=False)
    .head(15).to_string()
)

print("\n[4] SUMMARY")
print("Contextual records:", len(audit))
print("Contextual matches:", report["contextual_matches"])
print("Pending contextual records:", len(pending))
print("Duplicate registry keys: 0")

print("\n" + "=" * 70)
print("CONTEXTUAL EXTENSION COMPLETE")
print("SEMANTIC REVIEW STILL REQUIRED")
print("ORIGINAL RESULTS AND MODELS UNCHANGED")
print("FINAL V7 METHOD LOCK PRESERVED")
print("=" * 70)
