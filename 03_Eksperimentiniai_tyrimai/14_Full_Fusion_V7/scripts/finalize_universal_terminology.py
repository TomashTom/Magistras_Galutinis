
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

V7 = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental'))
OUT = V7 / "results/scientific_terminology/universal"
SRC = OUT / "standardized/terminology_registry.csv"
DEST = OUT / "final"
DEST.mkdir(parents=True, exist_ok=True)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read_json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

report = read_json(OUT / "coverage_report.json")
lock = V7 / "results/final_method_selection/full_fusion_v7_final_method_lock.json"

assert sha(lock) == report["final_method_lock_sha256"]

for name, digest in report["artifacts"].items():
    assert sha(OUT / name) == digest, name

source_hash = sha(SRC)
df = pd.read_csv(SRC, dtype=str).fillna("")

assert len(df) == 1469

D = {}

def add(key, lt, en):
    D[key] = (lt, en)

# =====================================================
# ANATOMICAL SEGMENTATION
# =====================================================

add("01_A5_Original",
    "Pradinis V5 anatomijos modelis (A5)",
    "Original V5 anatomy model (A5)")

add("02_A6_Refined",
    "Patikslintas V5 anatomijos modelis (A6)",
    "Refined V5 anatomy model (A6)")

add("03_A7_Refined_V2",
    "Antras patikslintas V5 anatomijos modelis (A7)",
    "Second refined V5 anatomy model (A7)")

add("04_Without_A5",
    "Anatomijos ansamblis be A5",
    "Anatomical ensemble without A5")

add("05_Without_A6",
    "Anatomijos ansamblis be A6",
    "Anatomical ensemble without A6")

add("06_Without_A7",
    "Anatomijos ansamblis be A7",
    "Anatomical ensemble without A7")

add("07_Without_Reliability",
    "Be patikimumo komponento",
    "Without reliability component")

add("08_Without_Confidence",
    "Be pasitikėjimo įverčio komponento",
    "Without confidence component")

add("09_Without_Presence_Gate",
    "Be anatominės srities buvimo kontrolės",
    "Without anatomical presence gating")

add("10_Equal_Weights",
    "Anatomijos modelių derinimas vienodais svoriais",
    "Equal-weight anatomical model fusion")

for i in range(1, 5):
    add(
        f"A{i}_V{i}",
        f"Anatomijos segmentavimo modelis V{i} (A{i})",
        f"Anatomical segmentation model V{i} (A{i})"
    )

# =====================================================
# LOCALIZATION AND DETECTION
# =====================================================

add("A01_OVERLAP_DISTANCE",
    "Persidengimo ir atstumo požymių derinimas",
    "Overlap and distance evidence fusion")

add("A02_OVERLAP_CAM",
    "Persidengimo ir CAM požymių derinimas",
    "Overlap and CAM evidence fusion")

add("A03_DISTANCE_CAM",
    "Atstumo ir CAM požymių derinimas",
    "Distance and CAM evidence fusion")

add("A0_FULL_HYBRID",
    "Visas hibridinis metodas (A0)",
    "Full hybrid method (A0)")

add("MIX_FULL_PRE",
    "Visas detektorių ansamblis (PRE)",
    "Full detector ensemble (PRE)")

add("MIX_FULL_RAW",
    "Visas detektorių ansamblis (RAW)",
    "Full detector ensemble (RAW)")

add("LEGACY_CONTROLLED_BEST",
    "Ankstesnio kontroliuojamo eksperimento geriausias metodas",
    "Best method from the previous controlled experiment")

add("DETECTOR_MIX_D",
    "Detektorių ansamblis (MIX-D)",
    "Detector ensemble (MIX-D)")

# =====================================================
# METHOD FAMILIES
# =====================================================

families = {
    "ANATOMY_CONTROL": (
        "Anatominės informacijos kontrolė",
        "Anatomical information control"
    ),
    "CAM_MAP": (
        "Aktyvacijos žemėlapių metodai",
        "Activation map methods"
    ),
    "CANDIDATE_POOL": (
        "Lokalizacijos kandidatų rinkinys",
        "Localization candidate pool"
    ),
    "FROZEN_CAM_METHOD": (
        "Fiksuotos konfigūracijos CAM metodas",
        "Frozen-configuration CAM method"
    ),
    "INDIVIDUAL_MAP": (
        "Individualus aktyvacijos žemėlapis",
        "Individual activation map"
    ),
    "RAW_ANATOMY_ABLATION": (
        "Pradinio anatominio komponento abliacija",
        "Raw anatomical component ablation"
    )
}

D.update(families)

# =====================================================
# DATASET NAMES
# =====================================================

datasets = {
    "anatomy_segmentation_v3": (
        "Anatomijos segmentavimo duomenys V3",
        "Anatomical segmentation dataset V3"
    ),
    "anatomy_segmentation_v4": (
        "Anatomijos segmentavimo duomenys V4",
        "Anatomical segmentation dataset V4"
    ),
    "anatomy_segmentation_v4_expanded": (
        "Išplėstas anatomijos segmentavimo rinkinys V4",
        "Expanded anatomical segmentation dataset V4"
    ),
    "anatomy_segmentation_v5": (
        "Anatomijos segmentavimo duomenys V5",
        "Anatomical segmentation dataset V5"
    ),
    "anatomy_segmentation_v5_final": (
        "Galutinis anatomijos segmentavimo rinkinys V5",
        "Final anatomical segmentation dataset V5"
    ),
    "anatomy_segmentation_v5_refined": (
        "Patikslintas anatomijos segmentavimo rinkinys V5",
        "Refined anatomical segmentation dataset V5"
    ),
    "anatomy_segmentation_v5_refined_v2": (
        "Antras patikslintas anatomijos rinkinys V5",
        "Second refined anatomical dataset V5"
    ),
    "anatomy_v4_manual_review": (
        "Rankiniu būdu peržiūrėti anatomijos duomenys V4",
        "Manually reviewed anatomical dataset V4"
    ),
    "bonefract_v5_arm_review": (
        "BoneFract rankos vaizdų peržiūros rinkinys V5",
        "BoneFract arm-image review dataset V5"
    ),
    "CLASSIFICATION_V4": (
        "Lūžių klasifikavimo duomenys V4",
        "Fracture classification dataset V4"
    ),
    "CLASSIFICATION_V5": (
        "Lūžių klasifikavimo duomenys V5",
        "Fracture classification dataset V5"
    ),
    "DENSENET_BASELINE": (
        "Bazinis DenseNet duomenų rinkinys",
        "Baseline DenseNet dataset"
    ),
    "DENSENET_MURA_BASELINE_CLEAN": (
        "Išvalytas bazinis DenseNet MURA rinkinys",
        "Clean baseline DenseNet MURA dataset"
    ),
    "DENSENET_NEW_BASELINE": (
        "Naujasis bazinis DenseNet rinkinys",
        "New baseline DenseNet dataset"
    ),
    "DENSENET_V2": (
        "DenseNet duomenų rinkinys V2",
        "DenseNet dataset V2"
    ),
    "DENSENET_V2_FINAL": (
        "Galutinis DenseNet duomenų rinkinys V2",
        "Final DenseNet dataset V2"
    ),
    "detection_dataset_v1": (
        "Lūžių aptikimo duomenys V1",
        "Fracture detection dataset V1"
    ),
    "detection_v4_mixed_v1": (
        "Mišrus lūžių aptikimo rinkinys V4",
        "Mixed fracture detection dataset V4"
    ),
    "detection_v5_mixed_v1": (
        "Mišrus lūžių aptikimo rinkinys V5",
        "Mixed fracture detection dataset V5"
    ),
    "fracture_detection_A_v1": (
        "Lūžių aptikimo rinkinys A (V1)",
        "Fracture detection dataset A (V1)"
    ),
    "fracture_detection_B_500pedia_v1": (
        "Lūžių aptikimo rinkinys B su 500 Pedia vaizdų (V1)",
        "Fracture detection dataset B with 500 Pedia images (V1)"
    ),
    "fracture_yolo_v2_no_implant": (
        "YOLO lūžių aptikimo rinkinys V2 be implantų",
        "YOLO fracture detection dataset V2 without implants"
    )
}

for i in (1, 2):
    datasets[f"anatomy_yolo_v{i}"] = (
        f"YOLO anatomijos duomenys V{i}",
        f"YOLO anatomical dataset V{i}"
    )

for i in (1, 3):
    datasets[f"fracture_yolo_v{i}"] = (
        f"YOLO lūžių aptikimo duomenys V{i}",
        f"YOLO fracture detection dataset V{i}"
    )

D.update(datasets)

# =====================================================
# CAM AND CLASSIFIER REFERENCES
# =====================================================

add("RAW_CLASSIFIER_B",
    "Pradinis klasifikavimo metodas B",
    "Raw classification method B")

add("RAW_CONVNEXT",
    "Pradinis ConvNeXt metodas",
    "Raw ConvNeXt method")

add("RAW_DENSENET_B",
    "Pradinis DenseNet metodas B",
    "Raw DenseNet method B")

add("RAW_DENSENET_D",
    "Pradinis DenseNet metodas D",
    "Raw DenseNet method D")

add("RAW_HET_CONSENSUS",
    "Heterogeninis konsensuso metodas (RAW)",
    "Heterogeneous consensus method (RAW)")

add("RAW_HET_THREE_EQUAL",
    "Trijų komponentų heterogeninis derinimas vienodais svoriais",
    "Equal-weight fusion of three heterogeneous components")

add("RAW_POOL",
    "Pradinis kandidatų rinkinys",
    "Raw candidate pool")

# =====================================================
# CONTEXT-AWARE LABEL GENERATION
# =====================================================

def category(row):
    t = row["source_table"].lower()

    if "anatom" in t or "segment" in t:
        return "Anatomijos ansamblis", "Anatomical ensemble"

    if "detector" in t or "detection" in t:
        return "Detektorių ansamblis", "Detector ensemble"

    if "classifier" in t or "classification" in t:
        return "Klasifikatorių ansamblis", "Classifier ensemble"

    if "gradcam" in t or "grad_cam" in t:
        return "CAM derinimo metodas", "CAM fusion method"

    return "Modelių derinimo metodas", "Model fusion method"

def resolve(row):
    s = row["technical_id"]
    field = row["field"]

    if s in D:
        status = "DESCRIPTIVE_LABEL_ONLY"
        if field == "dataset":
            status = "DATASET_LABEL_IDENTITY_NOT_VERIFIED"
        return *D[s], status

    if field == "variant" and s in {"A", "B", "C"}:
        return f"Variantas {s}", f"Variant {s}", "VARIANT_LABEL"

    m = re.fullmatch(r"CAM_([A-E])_(RAW|RESTRICTED_OOF)", s)

    if m:
        code, mode = m.groups()

        if mode == "RAW":
            return (
                f"Pradinis CAM-{code}",
                f"Raw CAM-{code}",
                "DESCRIPTIVE_LABEL_ONLY"
            )

        return (
            f"Apribotas CAM-{code} (OOF)",
            f"Restricted CAM-{code} (OOF)",
            "DESCRIPTIVE_LABEL_ONLY"
        )

    if s == "14_MIX_C_Plus_A4":
        return (
            "Anatomijos ansamblis MIX-C su A4",
            "Anatomical ensemble MIX-C with A4",
            "DESCRIPTIVE_LABEL_ONLY"
        )

    m = re.fullmatch(r"(?:\d+_)?MIX_([A-H]\d?)", s)

    if m:
        code = m.group(1)
        lt, en = category(row)

        if re.match(r"^(11|12|13)_", s):
            lt = "Anatomijos ansamblis"
            en = "Anatomical ensemble"

        return (
            f"{lt} (MIX-{code})",
            f"{en} (MIX-{code})",
            "ALGORITHM_DEFINITION_PENDING"
        )

    special = {
        "MIX_BASE": (
            "Bazinis modelių ansamblis",
            "Baseline model ensemble"
        ),
        "MIX_C_ORIGINAL": (
            "Pradinis ansamblis MIX-C",
            "Original ensemble MIX-C"
        ),
        "MIX_D_WITHOUT_DENSENET": (
            "Ansamblis MIX-D be DenseNet",
            "Ensemble MIX-D without DenseNet"
        ),
        "Ensemble_W3": (
            "Modelių ansamblis W3",
            "Model ensemble W3"
        )
    }

    if s in special:
        return *special[s], "ALGORITHM_DEFINITION_PENDING"

    if re.fullmatch(r"V[1-4]", s):
        return (
            f"Modelio versija {s}",
            f"Model version {s}",
            "VERSION_LABEL_ONLY"
        )

    return None

# =====================================================
# COMPLETE PRESENTATION LABELS
# =====================================================

changed = 0

for idx, row in df.iterrows():

    if row["status"] != "SEMANTIC_REVIEW_REQUIRED":
        continue

    result = resolve(row)

    if result is None:
        continue

    lt, en, status = result

    for column, value in {
        "name_lt": lt,
        "name_en": en,
        "plot_label_lt": lt,
        "plot_label_en": en,
        "resolution_rule": "FINAL_CONTEXTUAL_LABEL",
        "status": status
    }.items():
        df.loc[idx, column] = value

    changed += 1

pending = df[df.status.eq("SEMANTIC_REVIEW_REQUIRED")]

keys = ["scope", "source_table", "field", "technical_id"]

assert not df.duplicated(keys).any()

# Preserve all original identifiers and contexts.
original = pd.read_csv(SRC, dtype=str).fillna("")
assert df[keys].equals(original[keys])

# =====================================================
# EXPORT FINAL PRESENTATION REGISTRY
# =====================================================

registry = DEST / "terminology_registry.csv"

df.to_csv(registry, index=False, encoding="utf-8-sig")

(DEST / "terminology_registry.json").write_text(
    json.dumps({
        "registry_version": "3.0-presentation",
        "scope": "V2-V7",
        "semantic_review_completed": False,
        "formula_semantics_verified": False,
        "entries": df.to_dict("records")
    }, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

pending.to_csv(
    DEST / "unresolved_identifiers.csv",
    index=False,
    encoding="utf-8-sig"
)

df[df.status.eq("ALGORITHM_DEFINITION_PENDING")].to_csv(
    DEST / "algorithm_definitions_pending.csv",
    index=False,
    encoding="utf-8-sig"
)

for lang in ["lt", "en"]:

    df[keys + [
        f"name_{lang}",
        f"plot_label_{lang}",
        "status"
    ]].to_csv(
        DEST / f"scientific_names_{lang.upper()}.csv",
        index=False,
        encoding="utf-8-sig"
    )

# =====================================================
# UNIVERSAL REUSABLE PYTHON MODULE
# =====================================================

module = '''
from pathlib import Path
import csv

REGISTRY = Path(__file__).with_name("terminology_registry.csv")

with REGISTRY.open(encoding="utf-8-sig", newline="") as f:
    ROWS = list(csv.DictReader(f))

INDEX = {
    (
        r["scope"],
        r["source_table"],
        r["field"],
        r["technical_id"]
    ): r
    for r in ROWS
}

def scientific_name(
    technical_id,
    scope,
    source_table,
    field,
    language="lt",
    short=False,
    strict=True
):
    language = language.lower()

    if language not in {"lt", "en"}:
        raise ValueError("Language must be lt or en")

    key = (
        str(scope),
        str(source_table),
        str(field),
        str(technical_id)
    )

    row = INDEX.get(key)

    if row is None:
        if strict:
            raise KeyError(key)
        return str(technical_id)

    if row["status"] == "SEMANTIC_REVIEW_REQUIRED":
        if strict:
            raise ValueError(f"Unresolved terminology: {key}")
        return str(technical_id)

    column = (
        "plot_label_" if short else "name_"
    ) + language

    return row[column]

def translate_values(
    values,
    scope,
    source_table,
    field,
    language="lt",
    short=False,
    strict=True
):
    return [
        scientific_name(
            v, scope, source_table, field,
            language, short, strict
        )
        for v in values
    ]
'''

(DEST / "terminology.py").write_text(
    module.strip() + "\n",
    encoding="utf-8"
)

# =====================================================
# MODULE REGRESSION CHECK
# =====================================================

import importlib.util

spec = importlib.util.spec_from_file_location(
    "scientific_terminology",
    DEST / "terminology.py"
)

mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

checks = 0

for row in df.to_dict("records"):

    if row["status"] == "SEMANTIC_REVIEW_REQUIRED":
        continue

    for lang in ("lt", "en"):
        for short in (False, True):

            actual = mod.scientific_name(
                row["technical_id"],
                row["scope"],
                row["source_table"],
                row["field"],
                lang,
                short
            )

            column = (
                "plot_label_" if short else "name_"
            ) + lang

            assert actual == row[column]
            assert actual.strip()

            checks += 1

# =====================================================
# FINAL INTEGRITY
# =====================================================

assert sha(SRC) == source_hash
assert sha(lock) == report["final_method_lock_sha256"]

for name, digest in report["artifacts"].items():
    assert sha(OUT / name) == digest, name

coverage = 100 * (len(df) - len(pending)) / len(df)

summary = {
    "status": (
        "PRESENTATION_REGISTRY_COMPLETE"
        if pending.empty
        else "PRESENTATION_REGISTRY_PARTIAL"
    ),
    "total_records": len(df),
    "newly_named": changed,
    "unresolved_records": len(pending),
    "presentation_coverage_percent": coverage,
    "module_checks": checks,
    "semantic_review_completed": False,
    "formula_semantics_verified": False,
    "original_identifiers_preserved": True,
    "original_results_modified": False,
    "figures_regenerated": False,
    "final_method_lock_sha256": sha(lock),
    "artifacts": {
        p.name: sha(p)
        for p in DEST.iterdir()
        if p.is_file() and p.name != "final_report.json"
    }
}

(DEST / "final_report.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("=" * 65)
print("V7.51.5.5 - UNIVERSAL TERMINOLOGY MODULE")
print("=" * 65)
print("Total contextual records:", len(df))
print("Newly named records:", changed)
print("Unresolved records:", len(pending))
print("Presentation coverage: {:.2f}%".format(coverage))
print("Module regression checks:", checks)
print("Algorithm definitions pending:",
      df.status.eq("ALGORITHM_DEFINITION_PENDING").sum())

if not pending.empty:
    print("\nRemaining identifiers:")
    print("\n".join(sorted(pending.technical_id.unique())))

print("\nOriginal identifiers: PRESERVED")
print("Original registry integrity: PASS")
print("Final V7 method lock: PASS")
print("Original results modified: NO")
print("Output:", DEST)
print("=" * 65)
print(summary["status"])
print("=" * 65)
