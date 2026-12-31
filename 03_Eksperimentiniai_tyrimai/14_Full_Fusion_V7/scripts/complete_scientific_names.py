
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
import re
import hashlib

V7 = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental'))
OUT = V7 / "results/scientific_terminology/universal"
DEST = OUT / "standardized"
DEST.mkdir(exist_ok=True)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

report = json.loads(
    (OUT / "coverage_report.json").read_text(encoding="utf-8-sig")
)

for name, digest in report["artifacts"].items():
    assert sha(OUT / name) == digest, name

lock = V7 / "results/final_method_selection/full_fusion_v7_final_method_lock.json"
assert sha(lock) == report["final_method_lock_sha256"]

df = pd.read_csv(
    OUT / "terminology_registry.csv",
    dtype=str
).fillna("")

evidence_path = OUT / "unresolved_method_evidence.json"
evidence = json.loads(evidence_path.read_text(encoding="utf-8-sig"))

evidence_report = json.loads(
    (OUT / "method_evidence_report.json").read_text(encoding="utf-8-sig")
)

assert sha(evidence_path) == evidence_report["package_sha256"]

ev = {
    x["technical_id"]: x
    for x in evidence["records"]
}

# =====================================================
# ARCHITECTURES AND EXPLAINABILITY METHODS
# =====================================================

ARCH = {
    "ConvNeXtTiny": "ConvNeXt-Tiny",
    "EfficientNetV2S": "EfficientNetV2-S",
    "SwinTiny": "Swin-Tiny",
    "FasterRCNN": "Faster R-CNN",
    "fasterrcnn_resnet50_fpn": "Faster R-CNN (ResNet50-FPN)",
    "faster_rcnn": "Faster R-CNN",
    "yolov8s": "YOLOv8s",
    "yolo11s": "YOLO11s",
    "yolo26s": "YOLO26s"
}

CAM = {
    "GRADCAM": "Grad-CAM",
    "GRADCAM_PLUS_PLUS": "Grad-CAM++",
    "LAYERCAM": "LayerCAM",
    "HIRESCAM": "HiResCAM",
    "EIGENCAM": "EigenCAM"
}

def arch_text(s):
    for old, new in sorted(
        ARCH.items(), key=lambda x: -len(x[0])
    ):
        s = s.replace(old, new)
    return s

def model_name(s):
    s = arch_text(s)

    m = re.fullmatch(
        r"(V\d+[a-zA-Z]?)_(.+?)(?:_([A-F]))?",
        s
    )

    if m:
        v, a, variant = m.groups()
        return f"{a} ({v}{'-' + variant if variant else ''})"

    m = re.fullmatch(
        r"(.+?)_(V\d+[a-zA-Z]?)(?:_([A-F]))?",
        s
    )

    if m:
        a, v, variant = m.groups()
        return f"{a} ({v}{'-' + variant if variant else ''})"

    return s.replace("_", " ")

# =====================================================
# DESCRIPTIVE DICTIONARY
# =====================================================

D = {}

def add(key, lt, en):
    D[key] = (lt, en)

add("CAM_A",
    "Anatomiškai papildytas Grad-CAM sluoksnių derinimas (CAM-A)",
    "Anatomy-enhanced Grad-CAM layer fusion (CAM-A)")

add("CAM_B",
    "Anatomiškai papildytas LayerCAM, DenseNet V5-B (CAM-B)",
    "Anatomy-enhanced LayerCAM, DenseNet V5-B (CAM-B)")

add("CAM_C",
    "Skirtingų architektūrų aktyvacijos žemėlapių derinimas (CAM-C)",
    "Heterogeneous activation map fusion (CAM-C)")

add("CAM_D",
    "Skirtingų architektūrų lokalizacijos kandidatų rinkinys (CAM-D)",
    "Heterogeneous localization candidate pool (CAM-D)")

add("CAM_E",
    "MIX-B klasifikatorių aktyvacijos žemėlapiai (CAM-E)",
    "MIX-B classifier activation maps (CAM-E)")

add("CAM_F",
    "Adityvusis lokalizacijos derinimas (CAM-F)",
    "Additive localization fusion (CAM-F)")

add("CAM_G",
    "Multiplikatyvusis lokalizacijos derinimas (CAM-G)",
    "Multiplicative localization fusion (CAM-G)")

add("MIX_FULL_HYBRID",
    "Keturių detektorių hibridinis ansamblis",
    "Hybrid ensemble of four detectors")

add("MIX_FAST",
    "YOLO11s ir YOLOv8s ansamblis",
    "YOLO11s and YOLOv8s ensemble")

add("MIX_FULL_NO_ANATOMY",
    "Detektorių ansamblis be anatominių požymių",
    "Detector ensemble without anatomical features")

add("Z01_CENTER", "Z01 – centro metodas", "Z01 – center method")
add("Z02_OVERLAP", "Z02 – persidengimo metodas", "Z02 – overlap method")
add("Z03_DISTANCE", "Z03 – atstumo metodas", "Z03 – distance method")
add("Z04_CAM_A_TOP1", "Z04 – CAM-A pirmasis kandidatas", "Z04 – CAM-A top candidate")
add("Z05_CAM_F_TOP1", "Z05 – CAM-F pirmasis kandidatas", "Z05 – CAM-F top candidate")
add("Z06_CAM_G_TOP1", "Z06 – CAM-G pirmasis kandidatas", "Z06 – CAM-G top candidate")
add("Z07_OVERLAP_CAM_ENERGY", "Z07 – persidengimas ir CAM energija", "Z07 – overlap and CAM energy")
add("Z08_FULL_EQUAL", "Z08 – vienodų svorių lokalizacijos derinimas", "Z08 – equal-weight localization fusion")

add("A5_V5_Original", "A5 – pradinis V5 anatomijos modelis", "A5 – original V5 anatomy model")
add("A6_V5_Refined", "A6 – patikslintas V5 anatomijos modelis", "A6 – refined V5 anatomy model")
add("A7_V5_Refined_V2", "A7 – antras patikslintas V5 anatomijos modelis", "A7 – second refined V5 anatomy model")

add("FIXED_THRESHOLD_050", "Fiksuotas 0,50 slenkstis", "Fixed threshold of 0.50")
add("EQUAL_WEIGHTS", "Vienodi svoriai", "Equal weights")
add("UNIFORM", "Tolygusis svėrimas", "Uniform weighting")
add("ONLY_V4", "Tik V4 modeliai", "V4 models only")
add("ONLY_V5", "Tik V5 modeliai", "V5 models only")
add("WITHOUT_CALIBRATION", "Be kalibravimo", "Without calibration")
add("TEMPERATURE_INSTEAD_PLATT", "Temperatūrinis kalibravimas vietoje Platt metodo", "Temperature scaling instead of Platt scaling")

add("Baseline_Standard", "Standartinis bazinis metodas", "Standard baseline")
add("Baseline_Distance_Only", "Bazinis atstumo metodas", "Distance-only baseline")
add("Baseline_Soft_Anatomy", "Bazinis metodas su minkštuoju anatominiu apribojimu", "Soft anatomy baseline")
add("ANATOMY_DISTANCE", "Anatominiu atstumu pagrįstas metodas", "Anatomical distance method")
add("ANATOMY_SOFT", "Minkštasis anatominis apribojimas", "Soft anatomical constraint")

add("Fusion_V2", "V2 – pradinis nuoseklusis metodas", "V2 – initial sequential method")
add("Fusion_V6", "V6 – heterogeninis modelių derinimas", "V6 – heterogeneous model fusion")

add("binary_accuracy", "Dvejetainio klasifikavimo tikslumas", "Binary classification accuracy")
add("final_accuracy", "Galutinis tikslumas", "Final accuracy")
add("final_balanced_accuracy", "Galutinis subalansuotas tikslumas", "Final balanced accuracy")
add("four_class_accuracy", "Keturių klasių tikslumas", "Four-class accuracy")
add("conditional_tp_zone_accuracy", "Zonos tikslumas teisingai aptiktiems lūžiams", "Zone accuracy among true positives")
add("zone_accuracy_given_tp", "Zonos tikslumas teisingai aptiktiems lūžiams", "Zone accuracy among true positives")
add("zone_accuracy_when_determined", "Zonos tikslumas, kai zona nustatyta", "Zone accuracy when determined")
add("zone_accuracy_when_returned", "Zonos tikslumas, kai zona pateikta", "Zone accuracy when returned")
add("positive_e2e_success", "Teigiamų atvejų visos grandinės sėkmė", "Positive-case end-to-end success")
add("positive_end_to_end_accuracy", "Teigiamų atvejų visos grandinės tikslumas", "Positive-case end-to-end accuracy")
add("positive_zone_coverage", "Teigiamų atvejų zonos aprėptis", "Positive-case zone coverage")
add("zone_coverage", "Zonos nustatymo aprėptis", "Zone coverage")
add("mean_iou_observed", "Vidutinis stebėtas IoU", "Mean observed IoU")
add("mean_top1_iou", "Vidutinis pirmojo kandidato IoU", "Mean top-1 IoU")
add("mean_oracle_iou", "Vidutinis Oracle IoU", "Mean oracle IoU")
add("iou50_observed", "Stebėtų atvejų IoU ≥ 0,50", "Observed IoU ≥ 0.50")
add("iou50_all_eligible_missing_as_failure", "IoU ≥ 0,50, trūkstamus rezultatus laikant nesėkmėmis", "IoU ≥ 0.50, missing results counted as failures")
add("pr_auc_ap", "PR-AUC / AP (originalus rodiklis)", "PR-AUC / AP (original metric)")
add("reported_pr_auc_or_ap", "Pateiktas PR-AUC arba AP", "Reported PR-AUC or AP")
add("mAP75", "mAP esant IoU = 0,75", "mAP at IoU = 0.75")

for key, lt, en in [
    ("n", "Atvejų skaičius", "Number of cases"),
    ("positive", "Teigiami atvejai", "Positive cases"),
    ("negative", "Neigiami atvejai", "Negative cases"),
    ("eligible_positive", "Tinkami teigiami atvejai", "Eligible positive cases"),
    ("true_positive", "Teisingai teigiami atvejai", "True positives"),
    ("zone_correct", "Teisingai nustatyta zona", "Correct zone"),
    ("zone_determined", "Nustatyta zona", "Determined zone"),
    ("iou_available", "IoU prieinamas", "IoU available"),
    ("iou_missing", "IoU trūksta", "IoU missing"),
    ("original_iou", "Pradinis IoU", "Original IoU"),
    ("oracle_center_corrected_iou", "Oracle IoU su patikslintu centru", "Oracle center-corrected IoU"),
    ("oracle_size_corrected_iou", "Oracle IoU su patikslintu dydžiu", "Oracle size-corrected IoU"),
    ("end_to_end_correct", "Teisingas visos grandinės rezultatas", "Correct end-to-end result"),
    ("NAUJASIS", "Naujasis metodas", "New method"),
    ("SENASIS", "Ankstesnis metodas", "Previous method"),
    ("original", "Pradinis variantas", "Original variant"),
    ("refined", "Patikslintas variantas", "Refined variant")
]:
    add(key, lt, en)

for zone, lt in [
    ("Distal", "distalinės dalies"),
    ("Proximal", "proksimalinės dalies"),
    ("Shaft", "diafizės"),
    ("No_fracture", "atvejų be lūžio")
]:
    add(
        "recall_" + zone,
        f"{lt.capitalize()} jautrumas",
        f"Recall – {zone.replace('_', ' ')}"
    )

# =====================================================
# AUTOMATIC STRUCTURAL RULES
# =====================================================

def resolve(row):
    s = row["technical_id"]
    field = row["field"]
    table = row["source_table"]

    if s in D:
        return (*D[s], "DESCRIPTIVE_LABEL")

    # Individual CAM methods.
    m = re.fullmatch(
        r"(.+?)\|\|\|(L\d+)__(.+)", s
    )

    if m and m.group(3) in CAM:
        model, layer, method = m.groups()
        name = f"{model_name(model)} – {CAM[method]}, {layer}"
        return name, name, "CAM_CONFIGURATION_LABEL"

    # Additive and multiplicative experiments.
    m = re.fullmatch(
        r"(Add|Multiply)_DB3_([\d.]+)_Distance_([\d.]+)", s
    )

    if m:
        mode, db3, distance = m.groups()
        lt = "Adityvusis" if mode == "Add" else "Multiplikatyvusis"
        en = "Additive" if mode == "Add" else "Multiplicative"

        return (
            f"{lt} derinimas (DB3={db3}; atstumas={distance})",
            f"{en} fusion (DB3={db3}; distance={distance})",
            "PARAMETER_LABEL"
        )

    m = re.fullmatch(
        r"(LayerMix|SoftLayerMix)_DB3_([\d.]+)", s
    )

    if m:
        mode, weight = m.groups()
        soft = mode == "SoftLayerMix"

        return (
            f"{'Minkštasis ' if soft else ''}Sluoksnių derinimas (DB3={weight})",
            f"{'Soft ' if soft else ''}Layer fusion (DB3={weight})",
            "PARAMETER_LABEL"
        )

    # Dataset/cohort size labels.
    m = re.fullmatch(
        r"(TEST|VALID|POOLED|SHARED|POSITIVE|COMMON_TP)(\d+)", s
    )

    if m:
        kind, n = m.groups()
        names = {
            "TEST": ("Testavimo rinkinys", "Test cohort"),
            "VALID": ("Validavimo rinkinys", "Validation cohort"),
            "POOLED": ("Jungtinis rinkinys", "Pooled cohort"),
            "SHARED": ("Bendri vaizdai", "Shared images"),
            "POSITIVE": ("Teigiami atvejai", "Positive cases"),
            "COMMON_TP": ("Bendri teisingai teigiami atvejai", "Common true positives")
        }

        lt, en = names[kind]
        return f"{lt} ({n})", f"{en} ({n})", "COHORT_LABEL_ONLY"

    # Ablations.
    m = re.fullmatch(
        r"(?:A\d+_)?WITHOUT_(?:ARCH_)?(.+)", s, re.I
    )

    if m:
        name = model_name(m.group(1))
        return f"Be {name}", f"Without {name}", "ABLATION_LABEL"

    m = re.fullmatch(
        r"(A\d+)_NO_(.+)", s
    )

    if m:
        code, component = m.groups()

        terms = {
            "ANATOMY": ("anatominės informacijos", "anatomy"),
            "PRE_ANATOMY": ("pirminio anatominio koregavimo", "pre-fusion anatomical adjustment"),
            "POST_ANATOMY": ("galutinio anatominio koregavimo", "post-fusion anatomical adjustment"),
            "BETA_CALIBRATION": ("beta kalibravimo", "beta calibration"),
            "EXPECTED_IOU": ("tikėtino IoU", "expected IoU"),
            "CONSENSUS": ("konsensuso", "consensus"),
            "ARCH_BALANCE": ("architektūrų balansavimo", "architecture balancing")
        }

        if component in terms:
            lt, en = terms[component]
            return f"{code} – be {lt}", f"{code} – without {en}", "ABLATION_LABEL"

    # Two-model detector ensembles from configuration evidence.
    if re.fullmatch(r"A\d+_TWO_MODELS", s):
        for item in ev.get(s, {}).get("source_evidence", []):
            snippet = item["snippet"]

            members = re.search(
                r'"members"\s*:\s*\[([\s\S]*?)\]',
                snippet
            )

            if members:
                models = re.findall(r'"([^"]+)"', members.group(1))

                if len(models) == 2:
                    names = " + ".join(model_name(x) for x in models)
                    return (
                        f"Dviejų detektorių ansamblis: {names}",
                        f"Two-detector ensemble: {names}",
                        "CONFIGURATION_SUPPORTED_LABEL"
                    )

    m = re.fullmatch(
        r"A\d+_INDIVIDUAL_(.+)", s
    )

    if m:
        name = model_name(m.group(1))
        return f"Individualus {name}", f"Individual {name}", "MODEL_LABEL"

    # Optimized classifiers.
    if s.endswith("_OPTIMIZED"):
        name = model_name(s[:-10])
        return f"{name} – optimizuotas", f"{name} – optimized", "MODEL_LABEL"

    # Training variants.
    m = re.fullmatch(
        r"(V\d+[A-Z]?)_(PADDING|RESIZE)_(AMP|FP32)", s
    )

    if m:
        version, mode, precision = m.groups()

        lt = "vaizdo papildymas" if mode == "PADDING" else "vaizdo dydžio keitimas"
        en = "padding" if mode == "PADDING" else "resizing"

        return (
            f"{version} – {lt}, {precision}",
            f"{version} – {en}, {precision}",
            "TRAINING_VARIANT_LABEL"
        )

    # Context-specific classifier ensembles.
    # Do not reuse these names for anatomical ensembles.
    if field == "candidate" and re.fullmatch(r"MIX_[A-I]", s):
        kinds = set()

        for item in ev.get(s, {}).get("source_evidence", []):
            text = item["snippet"]
            match = re.search(r'"kind"\s*:\s*"([^"]+)"', text)

            if match:
                kinds.add(match.group(1))

        known = {
            "F1_WEIGHTED": (
                "F1 rodikliu svertinis klasifikatorių ansamblis",
                "F1-weighted classifier ensemble"
            ),
            "GB_STACK": (
                "Klasifikatorių derinimas gradientinio stiprinimo metodu",
                "Gradient-boosting classifier stacking"
            )
        }

        if len(kinds) == 1:
            kind = next(iter(kinds))

            if kind in known:
                lt, en = known[kind]
                code = s.replace("_", "-")
                return (
                    f"{lt} ({code})",
                    f"{en} ({code})",
                    "CONFIGURATION_SUPPORTED_LABEL"
                )

    # Individual model identifiers.
    if field in {"model", "model_id", "method"}:
        if re.search(
            r"DenseNet|ConvNeXt|EfficientNet|ResNet50|SwinTiny|YOLO|yolo|FasterRCNN|faster_rcnn|fasterrcnn",
            s
        ) and not s.startswith(("MIX_", "RAW_")):

            name = model_name(s)
            return name, name, "MODEL_IDENTIFIER_FORMATTED"

    # Explicitly retain identifiers whose semantics are unknown.
    return None

# =====================================================
# APPLY AND SAVE
# =====================================================

changed = 0

for idx, row in df.iterrows():
    if row["status"] != "SEMANTIC_REVIEW_REQUIRED":
        continue

    result = resolve(row)

    if result is None:
        continue

    lt, en, rule = result

    df.loc[idx, "name_lt"] = lt
    df.loc[idx, "name_en"] = en
    df.loc[idx, "plot_label_lt"] = lt
    df.loc[idx, "plot_label_en"] = en
    df.loc[idx, "resolution_rule"] = rule
    df.loc[idx, "status"] = "LABEL_STANDARDIZED"

    changed += 1

pending = df[
    df.status.eq("SEMANTIC_REVIEW_REQUIRED")
].copy()

df.to_csv(
    DEST / "terminology_registry.csv",
    index=False,
    encoding="utf-8-sig"
)

pending.to_csv(
    DEST / "remaining_semantic_review.csv",
    index=False,
    encoding="utf-8-sig"
)

for lang in ["lt", "en"]:
    df[[
        "scope", "source_table", "field",
        "technical_id", f"name_{lang}",
        f"plot_label_{lang}", "status"
    ]].to_csv(
        DEST / f"scientific_names_{lang.upper()}.csv",
        index=False,
        encoding="utf-8-sig"
    )

(DEST / "terminology_registry.json").write_text(
    json.dumps({
        "registry_version": "2.1-standardized",
        "semantic_review_completed": False,
        "entries": df.to_dict("records")
    }, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

assert sha(lock) == report["final_method_lock_sha256"]

for name, digest in report["artifacts"].items():
    assert sha(OUT / name) == digest, name

print("=" * 65)
print("SCIENTIFIC TERMINOLOGY STANDARDIZATION")
print("=" * 65)
print("Total records:", len(df))
print("Newly standardized:", changed)
print("Remaining records:", len(pending))
print("Remaining unique IDs:", pending.technical_id.nunique())
print("Label coverage: {:.2f}%".format(
    100 * (len(df) - len(pending)) / len(df)
))

print("\nREMAINING IDENTIFIERS:")
for s in sorted(pending.technical_id.unique())[:30]:
    print(s)

print("\nOriginal registry integrity: PASS")
print("Final V7 method lock: PASS")
print("Original results modified: NO")
print("Output:", DEST)
print("=" * 65)
