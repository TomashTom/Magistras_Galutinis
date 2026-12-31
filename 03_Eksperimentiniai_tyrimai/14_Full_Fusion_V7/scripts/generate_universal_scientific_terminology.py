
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
import pandas as pd
import json
import hashlib
import re
from collections import Counter

V7 = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental'))
OUT = V7 / "results/scientific_terminology"
DEST = OUT / "universal"
DEST.mkdir(parents=True, exist_ok=True)

def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

print("=" * 70)
print("V7.51.5.4.5 - UNIVERSAL SCIENTIFIC TERMINOLOGY")
print("=" * 70)

# ============================================================
# 1. INTEGRITY VERIFICATION
# ============================================================

previous = read_json(
    OUT / "v7_terminology_coverage_report.json"
)

for name, digest in previous["artifacts"].items():
    assert sha(OUT / name) == digest, name

lock = V7 / "results/final_method_selection/full_fusion_v7_final_method_lock.json"
LOCK_SHA = previous["final_method_lock_sha256"]

assert sha(lock) == LOCK_SHA

base = read_json(
    OUT / "scientific_terminology_registry_v7.json"
)

package = read_json(
    OUT / "master_thesis_semantic_review.json"
)

audit = pd.read_csv(
    OUT / "contextual_terminology_audit_v7.csv",
    dtype=str
).fillna("")

assert len(audit) == 773
assert len(base["entries"]) == 186
assert package["final_method_lock_sha256"] == LOCK_SHA

registry = {
    (e["context"], e["technical_id"]): dict(e)
    for e in base["entries"]
}

print("Previous terminology registry: PASS")
print("Final V7 method lock: PASS")

# ============================================================
# 2. SCIENTIFIC LABEL STRUCTURE
# ============================================================

def label(lt, en, short_lt=None, short_en=None,
          rule="", evidence="", status="RESOLVED_LABEL"):

    return {
        "name_lt": lt,
        "name_en": en,
        "plot_label_lt": short_lt or lt,
        "plot_label_en": short_en or en,
        "resolution_rule": rule,
        "evidence": evidence,
        "status": status
    }

# ============================================================
# 3. DESCRIPTIVE V7 METHOD NAMES
# ============================================================

diagnostic = {

    "V6": label(
        "V6 neuroninių tinklų rezultatų derinimo metodas",
        "V6 neural network output fusion method",
        "V6 - modeliu derinimas",
        "V6 - model fusion",
        "V7_DIAGNOSTIC_DESCRIPTION"
    ),

    "MIX-G": label(
        "Dviejų klasifikatorių tikimybių vidurkinimo ansamblis",
        "Two-classifier probability averaging ensemble",
        "MIX-G - tikimybiu vidurkis",
        "MIX-G - probability mean",
        "V7_DIAGNOSTIC_DESCRIPTION"
    ),

    "K1": label(
        "Adaptyvusis klasifikatorių rezultatų svėrimas",
        "Adaptive classifier output weighting",
        "K1 - adaptyvusis sverimas",
        "K1 - adaptive weighting",
        "V7_DIAGNOSTIC_DESCRIPTION"
    ),

    "K2": label(
        "Detektorių požymiais pagrįsta L1 reguliuojama logistinė regresija",
        "L1-regularized logistic regression using detector features",
        "K2 - detektoriai + LR (L1)",
        "K2 - detectors + LR (L1)",
        "V7_DIAGNOSTIC_DESCRIPTION"
    ),

    "K3": label(
        "Klasifikatorių ir detektorių požymių derinimas taikant L2 reguliuojamą logistinę regresiją",
        "Classifier and detector feature fusion using L2-regularized logistic regression",
        "K3 - klasifikatoriai ir detektoriai + LR (L2)",
        "K3 - classifiers and detectors + LR (L2)",
        "V7_DIAGNOSTIC_DESCRIPTION"
    ),

    "K4": label(
        "Klasifikavimo, aptikimo ir anatominių požymių derinimas taikant histogramomis pagrįstą gradientinį stiprinimą",
        "Classification, detection and anatomical feature fusion using histogram-based gradient boosting",
        "K4 - A+B+C + HGB",
        "K4 - A+B+C + HGB",
        "V7_DIAGNOSTIC_DESCRIPTION"
    ),

    "K5": label(
        "Keturių požymių grupių derinimas taikant histogramomis pagrįstą gradientinį stiprinimą",
        "Four-group feature fusion using histogram-based gradient boosting",
        "K5 - visi pozymiai + HGB",
        "K5 - all features + HGB",
        "V7_DIAGNOSTIC_DESCRIPTION"
    ),

    "K6": label(
        "Keturių požymių grupių derinimas taikant atsitiktinių miškų metodą",
        "Four-group feature fusion using random forest",
        "K6 - visi pozymiai + RF",
        "K6 - all features + RF",
        "V7_DIAGNOSTIC_DESCRIPTION"
    )
}

# Correct Lithuanian typography in short labels.

replacements = {
    "modeliu": "modelių",
    "tikimybiu": "tikimybių",
    "sverimas": "svėrimas",
    "pozymiai": "požymiai"
}

for item in diagnostic.values():
    for old, new in replacements.items():
        item["plot_label_lt"] = item["plot_label_lt"].replace(
            old, new
        )

# ============================================================
# 4. ARCHITECTURE NORMALIZATION
# ============================================================

architecture_aliases = {

    "DENSENET161": "DenseNet161",
    "DENSENET": "DenseNet",
    "CONVNEXTTINY": "ConvNeXt-Tiny",
    "EFFICIENTNETV2S": "EfficientNetV2-S",
    "RESNET50": "ResNet50",
    "SWINTINY": "Swin-Tiny",

    "YOLOV8S": "YOLOv8s",
    "YOLO11S": "YOLO11s",
    "YOLO26S": "YOLO26s",

    "YOLOV8": "YOLOv8",
    "YOLO11": "YOLO11",
    "YOLO26": "YOLO26",

    "FASTERRCNN": "Faster R-CNN",
    "YOLOV8SSEG": "YOLOv8s-seg"
}

def normalize_arch(value):

    key = re.sub(
        r"[^A-Za-z0-9]", "", value
    ).upper()

    return architecture_aliases.get(key)

# ============================================================
# 5. STANDARD METRICS
# ============================================================

metric_definitions = [

    (["accuracy", "acc"],
     "Tikslumas", "Accuracy", "Acc."),

    (["balanced_accuracy", "balanced_acc", "ba"],
     "Subalansuotas tikslumas",
     "Balanced accuracy", "BA"),

    (["sensitivity", "recall", "tpr"],
     "Jautrumas", "Sensitivity", "Sens."),

    (["specificity", "tnr"],
     "Specifiškumas", "Specificity", "Spec."),

    (["precision", "ppv"],
     "Teigiama prognostinė vertė",
     "Precision", "PPV"),

    (["f1", "f1_score", "f1-score"],
     "F1 rodiklis", "F1 score", "F1"),

    (["macro_f1", "f1_macro"],
     "Makrovidutinis F1 rodiklis",
     "Macro-averaged F1 score", "Macro F1"),

    (["roc_auc", "roc-auc", "auc_roc"],
     "Plotas po ROC kreive",
     "Area under the ROC curve", "ROC-AUC"),

    (["pr_auc", "pr-auc", "auc_pr"],
     "Tikslumo ir jautrumo kreivės ploto rodiklis",
     "Precision-recall curve area metric", "PR-AUC"),

    (["ap", "average_precision"],
     "Vidutinis tikslumas",
     "Average precision", "AP"),

    (["brier", "brier_score"],
     "Brier rodiklis", "Brier score", "Brier"),

    (["iou"],
     "Sankirtos ir sąjungos santykis",
     "Intersection over union", "IoU"),

    (["mean_iou", "iou_mean"],
     "Vidutinis IoU", "Mean IoU", "Mean IoU"),

    (["median_iou", "iou_median"],
     "IoU mediana", "Median IoU", "Median IoU"),

    (["dice", "dice_score"],
     "Dice koeficientas",
     "Dice coefficient", "Dice"),

    (["map50", "map_50", "map@0.5"],
     "Vidutinis AP esant IoU = 0,50",
     "Mean AP at IoU = 0.50", "mAP50"),

    (["map50-95", "map50_95", "map_50_95"],
     "Vidutinis AP esant IoU nuo 0,50 iki 0,95",
     "Mean AP across IoU thresholds 0.50 to 0.95",
     "mAP50-95"),

    (["tp"],
     "Teisingai teigiami atvejai",
     "True positives", "TP"),

    (["tn"],
     "Teisingai neigiami atvejai",
     "True negatives", "TN"),

    (["fp"],
     "Klaidingai teigiami atvejai",
     "False positives", "FP"),

    (["fn"],
     "Klaidingai neigiami atvejai",
     "False negatives", "FN")
]

metrics = {}

for aliases, lt, en, short in metric_definitions:
    for alias in aliases:
        metrics[alias.lower()] = label(
            lt, en, short, short,
            "STANDARD_METRIC"
        )

# PR-AUC and AP are deliberately not merged.
# Exact numerical implementation must be checked separately.

# ============================================================
# 6. DATASET AND SUBSET LABELS
# ============================================================

def dataset_label(value):

    match = re.fullmatch(
        r"TEST(\d+)", value, re.IGNORECASE
    )

    if match:

        n = match.group(1)

        return label(
            f"{n} vaizdų testavimo rinkinys",
            f"Test cohort of {n} images",
            value, value,
            "DATASET_SIZE_LABEL",
            status="LABEL_ONLY_DATASET_IDENTITY_NOT_VERIFIED"
        )

    match = re.fullmatch(
        r"VALID(\d+)", value, re.IGNORECASE
    )

    if match:

        n = match.group(1)

        return label(
            f"{n} vaizdų validavimo rinkinys",
            f"Validation cohort of {n} images",
            value, value,
            "DATASET_SIZE_LABEL",
            status="LABEL_ONLY_DATASET_IDENTITY_NOT_VERIFIED"
        )

    match = re.fullmatch(
        r"POOLED(\d+)", value, re.IGNORECASE
    )

    if match:

        n = match.group(1)

        return label(
            f"Jungtinis {n} vaizdų rinkinys",
            f"Pooled cohort of {n} images",
            value, value,
            "POOLED_DATASET_LABEL",
            status="LABEL_ONLY_DATASET_IDENTITY_NOT_VERIFIED"
        )

    return None

# ============================================================
# 7. INDIVIDUAL MODEL LABELS
# ============================================================

def model_label(value):

    patterns = [

        r"^(V[1-7])_(.+?)(?:_([A-Z]|[0-9]+))?$",

        r"^(.+?)_(V[1-7])(?:_([A-Z]|[0-9]+))?$"
    ]

    for i, pattern in enumerate(patterns):

        m = re.fullmatch(pattern, value)

        if not m:
            continue

        if i == 0:
            version, arch_raw, variant = m.groups()
        else:
            arch_raw, version, variant = m.groups()

        arch = normalize_arch(arch_raw)

        if not arch:
            continue

        suffix = version

        if variant:
            suffix += "-" + variant

        short = f"{arch} ({suffix})"

        if arch.endswith("-seg"):

            lt = f"{arch} segmentavimo modelis ({suffix})"
            en = f"{arch} segmentation model ({suffix})"

        elif arch.startswith("YOLO") or arch == "Faster R-CNN":

            lt = f"{arch} modelis ({suffix})"
            en = f"{arch} model ({suffix})"

        else:

            lt = f"{arch} klasifikatorius ({suffix})"
            en = f"{arch} classifier ({suffix})"

        return label(
            lt, en, short, short,
            "ARCHITECTURE_AND_VERSION",
            status="LABEL_ONLY_TRAINING_VARIANT_NOT_VERIFIED"
        )

    return None

# ============================================================
# 8. KNOWN CONTEXTUAL COMPONENTS
# ============================================================

components = {

    ("classifier", "MIX_B"): label(
        "Aštuonių klasifikatorių F1 rodikliu svertinis ansamblis",
        "F1-weighted ensemble of eight classifiers",
        "F1 svertinis ansamblis (MIX-B)",
        "F1-weighted ensemble (MIX-B)",
        "KNOWN_COMPONENT_DESCRIPTION",
        "classifier_mix_config.json"
    ),

    ("classifier", "MIX_G"): label(
        "Dviejų klasifikatorių tikimybių vidurkinimo ansamblis",
        "Two-classifier probability averaging ensemble",
        "Tikimybių vidurkinimas (MIX-G)",
        "Probability averaging (MIX-G)",
        "KNOWN_COMPONENT_DESCRIPTION",
        "full_fusion_v7_final_method_lock.json"
    ),

    ("detector", "MIX_FULL_HYBRID"): label(
        "Hibridinis detektorių rezultatų derinimas",
        "Hybrid detector output fusion",
        "Hibridinis detektorių ansamblis",
        "Hybrid detector ensemble",
        "KNOWN_COMPONENT_DESCRIPTION",
        "detector_mix_config.json"
    ),

    ("anatomy", "MIX_E"): label(
        "Anatomijos segmentavimo modelių ansamblis",
        "Anatomical segmentation model ensemble",
        "Anatomijos ansamblis (MIX-E)",
        "Anatomical ensemble (MIX-E)",
        "KNOWN_COMPONENT_DESCRIPTION",
        "anatomy_mix_config.json"
    ),

    ("gradcam", "CAM_A"): label(
        "Anatomine informacija papildytas Grad-CAM sluoksnių derinimas",
        "Anatomy-enhanced Grad-CAM layer fusion",
        "Anatominis Grad-CAM (CAM-A)",
        "Anatomical Grad-CAM (CAM-A)",
        "KNOWN_COMPONENT_DESCRIPTION",
        "gradcam_mix_config.json"
    ),

    ("zone", "Z08_FULL_EQUAL"): label(
        "Vienodais svoriais derinamų lokalizacijos požymių metodas",
        "Equal-weight localization evidence fusion",
        "Vienodų svorių lokalizacija (Z08)",
        "Equal-weight localization (Z08)",
        "KNOWN_COMPONENT_DESCRIPTION",
        "full_fusion_v6_method_summary.json"
    )
}

# ============================================================
# 9. UNIVERSAL CONTEXTUAL RESOLVER
# ============================================================

def resolve(row):

    scope = row["scope"]
    field = row["field"].lower()
    value = row["technical_id"]
    context = row["registry_context"]

    key = (context, value)

    # Existing V7 diagnostic entries get descriptive names.

    if (
        scope == "V7"
        and context == "diagnostic_candidate"
        and key in registry
    ):

        original = registry[key]
        short = original["abbreviation"]

        if short in diagnostic:
            return diagnostic[short]

    # Known component descriptions require exact context.

    if key in components:
        return components[key]

    # Standard metrics require metric field.

    if field == "metric":

        result = metrics.get(value.lower())

        if result:
            return result

    # Preserve previously registered contextual entries.

    if key in registry:

        e = registry[key]

        return label(
            e["name_lt"],
            e["name_en"],
            e["plot_label_lt"],
            e["plot_label_en"],
            "EXISTING_CONTEXTUAL_REGISTRY",
            status="EXISTING_LABEL_SEMANTICS_NOT_REAUDITED"
        )

    # Architecture names.

    if field in {"architecture", "arch"}:

        arch = normalize_arch(value)

        if arch:

            return label(
                arch, arch, arch, arch,
                "ARCHITECTURE_NORMALIZATION"
            )

    # Individual model names.

    if field in {"model", "model_id", "model_name"}:

        result = model_label(value)

        if result:
            return result

        arch = normalize_arch(value)

        if arch:

            return label(
                arch, arch, arch, arch,
                "ARCHITECTURE_LABEL_ONLY"
            )

    # Dataset labels do not imply independence.

    if field in {"dataset", "cohort", "subset"}:

        result = dataset_label(value)

        if result:
            return result

    # Unknown and ambiguous identifiers remain unchanged.

    return label(
        value, value, value, value,
        "UNRESOLVED",
        status="SEMANTIC_REVIEW_REQUIRED"
    )

# ============================================================
# 10. APPLY RULES AT TABLE LEVEL
# ============================================================

records = []

for row in audit.to_dict("records"):

    result = resolve(row)

    for table in row["source_tables"].split(" | "):

        records.append({
            "scope": row["scope"],
            "source_table": table,
            "field": row["field"],
            "technical_id": row["technical_id"],
            "registry_context": row["registry_context"],
            **result
        })

df = pd.DataFrame(records).drop_duplicates()

key_columns = [
    "scope", "source_table",
    "field", "technical_id"
]

assert not df.duplicated(key_columns).any()

pending = df[
    df.status.eq("SEMANTIC_REVIEW_REQUIRED")
].copy()

resolved = df[
    ~df.status.eq("SEMANTIC_REVIEW_REQUIRED")
].copy()

# ============================================================
# 11. DETECT AMBIGUOUS GLOBAL IDENTIFIERS
# ============================================================

ambiguities = []

for technical_id, group in df.groupby("technical_id"):

    labels = sorted(set(group.name_en))

    if len(labels) > 1:

        ambiguities.append({
            "technical_id": technical_id,
            "distinct_labels": len(labels),
            "labels_en": " | ".join(labels),
            "source_tables": " | ".join(
                sorted(set(group.source_table))
            )
        })

ambiguous = pd.DataFrame(
    ambiguities,
    columns=[
        "technical_id", "distinct_labels",
        "labels_en", "source_tables"
    ]
)

# ============================================================
# 12. EXPORT REGISTRY AND AUDIT
# ============================================================

registry_path = DEST / "terminology_registry.csv"
json_path = DEST / "terminology_registry.json"
pending_path = DEST / "unresolved_identifiers.csv"
ambiguous_path = DEST / "ambiguous_identifiers.csv"

df.to_csv(
    registry_path, index=False,
    encoding="utf-8-sig"
)

pending.to_csv(
    pending_path, index=False,
    encoding="utf-8-sig"
)

ambiguous.to_csv(
    ambiguous_path, index=False,
    encoding="utf-8-sig"
)

json_path.write_text(
    json.dumps({
        "registry_version": "2.0-universal-draft",
        "scope": "MASTER_THESIS_V2_V7",
        "key_columns": key_columns,
        "semantic_review_completed": False,
        "entries": df.to_dict("records")
    }, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

for lang in ["LT", "EN"]:

    lang_dir = DEST / lang
    lang_dir.mkdir(exist_ok=True)

    suffix = lang.lower()

    export = df[
        key_columns + [
            f"name_{suffix}",
            f"plot_label_{suffix}",
            "status"
        ]
    ].copy()

    export.to_csv(
        lang_dir / "scientific_names.csv",
        index=False,
        encoding="utf-8-sig"
    )

# ============================================================
# 13. FINAL INTEGRITY AND COVERAGE REPORT
# ============================================================

assert sha(lock) == LOCK_SHA

for name, digest in previous["artifacts"].items():
    assert sha(OUT / name) == digest, name

coverage = 100 * len(resolved) / len(df)

report = {
    "status": "UNIVERSAL_TERMINOLOGY_DRAFT_GENERATED",
    "input_contextual_records": len(audit),
    "table_level_records": len(df),
    "resolved_label_records": len(resolved),
    "unresolved_records": len(pending),
    "unresolved_unique_ids": int(
        pending.technical_id.nunique()
    ),
    "ambiguous_global_identifiers": len(ambiguous),
    "label_coverage_percent": coverage,
    "semantic_review_completed": False,
    "formula_semantics_verified": False,
    "source_files_modified": False,
    "figures_modified": False,
    "final_method_lock_sha256": LOCK_SHA,
    "artifacts": {
        p.name: sha(p)
        for p in [
            registry_path,
            json_path,
            pending_path,
            ambiguous_path
        ]
    }
}

(DEST / "coverage_report.json").write_text(
    json.dumps(report, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n[1] UNIVERSAL TERMINOLOGY")
print("Input contextual records:", len(audit))
print("Table-level records:", len(df))
print("Resolved label records:", len(resolved))
print("Unresolved records:", len(pending))
print("Unresolved unique IDs:", pending.technical_id.nunique())
print("Ambiguous global identifiers:", len(ambiguous))
print("Label coverage: {:.2f}%".format(coverage))

print("\n[2] RESOLUTION RULES")
print(
    df.resolution_rule.value_counts()
    .head(12).to_string()
)

print("\n[3] REMAINING REVIEW BY FIELD")
print(
    pending.groupby("field").technical_id.nunique()
    .sort_values(ascending=False)
    .head(10).to_string()
)

print("\n[4] INTEGRITY")
print("Previous registry: PASS")
print("Final V7 method lock: PASS")
print("Original results modified: NO")
print("Figures modified: NO")

print("\n" + "=" * 70)
print("UNIVERSAL TERMINOLOGY DRAFT GENERATED")
print("SEMANTIC REVIEW STILL REQUIRED")
print("=" * 70)
