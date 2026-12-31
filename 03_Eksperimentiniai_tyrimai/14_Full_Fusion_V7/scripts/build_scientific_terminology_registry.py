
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
import hashlib
import json
import pandas as pd

ROOT = Path(str(_V7_ROOT))
P = ROOT/"Magistras_Naujas_Nepriklausomas_Tyrimas"
V7 = P/"Full_Fusion_V7_Experimental"
OUT = V7/"results/scientific_terminology"

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def read_json(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

print("="*70)
print("V7.51.5.3 - CORE SCIENTIFIC TERMINOLOGY REGISTRY")
print("="*70)

lock_path = (
    V7/"results/final_method_selection/"
    "full_fusion_v7_final_method_lock.json"
)

LOCK_SHA = (
    "500dc9154c7537947fccb5913141fefb7b50a7e5f7d88da35a406940b4cd16bd"
)

assert sha(lock_path)==LOCK_SHA

lock = read_json(lock_path)

inventory = read_json(
    OUT/"terminology_inventory_report.json"
)

refinement = read_json(
    OUT/"terminology_refinement_report.json"
)

for report in [inventory,refinement]:
    for name,digest in report["artifacts"].items():
        assert sha(OUT/name)==digest,name

print("Inventory integrity: PASS")
print("Final V7 method lock: PASS")

# 1. Check previously unreadable CSV files

errors = pd.read_csv(
    OUT/"terminology_scan_errors.csv"
)

empty_checks = []

for row in errors.itertuples(index=False):

    path = Path(row.path)

    raw = path.read_bytes()

    empty = not raw.decode(
        "utf-8-sig",errors="replace"
    ).strip()

    empty_checks.append({
        "path":str(path),
        "bytes":len(raw),
        "empty_or_whitespace":empty
    })

print("Empty CSV files:",
      sum(x["empty_or_whitespace"] for x in empty_checks),
      "/",len(empty_checks))

# 2. Context-aware terminology

entries = []

def add(context,technical_id,lt,en,short,
        plot_lt=None,plot_en=None,
        status="STANDARD_TERM"):

    entries.append({
        "context":context,
        "technical_id":technical_id,
        "name_lt":lt,
        "name_en":en,
        "abbreviation":short,
        "plot_label_lt":plot_lt or short,
        "plot_label_en":plot_en or short,
        "status":status
    })

# 3. Neural network architectures

for technical,name in [
    ("DenseNet161","DenseNet161"),
    ("ConvNeXtTiny","ConvNeXt-Tiny"),
    ("EfficientNetV2S","EfficientNetV2-S"),
    ("ResNet50","ResNet50"),
    ("SwinTiny","Swin-Tiny"),
    ("YOLOv8s","YOLOv8s"),
    ("YOLO11s","YOLO11s"),
    ("YOLO26s","YOLO26s"),
    ("FasterRCNN","Faster R-CNN"),
    ("YOLOv8s-seg","YOLOv8s-seg")
]:
    add("architecture",technical,name,name,name)

# 4. Explainability methods

for technical,name in [
    ("GRADCAM","Grad-CAM"),
    ("GRADCAM_PLUS_PLUS","Grad-CAM++"),
    ("LAYERCAM","LayerCAM"),
    ("HIRESCAM","HiResCAM"),
    ("EIGENCAM","EigenCAM")
]:
    add("explainability",technical,name,name,name)

# 5. Machine learning algorithms

algorithms = [
    (
        "LOGISTIC_L1",
        "Logistinė regresija su L1 reguliarizacija",
        "L1-regularized logistic regression",
        "LR (L1)"
    ),
    (
        "LOGISTIC_L2",
        "Logistinė regresija su L2 reguliarizacija",
        "L2-regularized logistic regression",
        "LR (L2)"
    ),
    (
        "HIST_GRADIENT_BOOSTING",
        "Histograma pagrįstas gradientinis stiprinimas",
        "Histogram-based gradient boosting",
        "HGB"
    ),
    (
        "GRADIENT_BOOSTING",
        "Gradientinis stiprinimas",
        "Gradient boosting",
        "GB"
    ),
    (
        "RANDOM_FOREST",
        "Atsitiktinių miškų metodas",
        "Random forest",
        "RF"
    ),
    (
        "EXTRA_TREES",
        "Itin atsitiktinių medžių metodas",
        "Extremely randomized trees",
        "ET"
    ),
    (
        "MIX_G_CONTROL",
        "Kontrolinis klasifikatorių ansamblis",
        "Control classifier ensemble",
        "MIX-G"
    )
]

for technical,lt,en,short in algorithms:
    add("algorithm",technical,lt,en,short)

# 6. Feature groups

groups = [
    (
        "A_CLASSIFIER",
        "Klasifikavimo požymiai",
        "Classification features","A"
    ),
    (
        "B_DETECTOR",
        "Objektų aptikimo požymiai",
        "Detection features","B"
    ),
    (
        "AB_CLASSIFIER_DETECTOR",
        "Klasifikavimo ir aptikimo požymiai",
        "Classification and detection features","AB"
    ),
    (
        "ABC_ANATOMY",
        "Klasifikavimo, aptikimo ir anatomijos požymiai",
        "Classification, detection and anatomy features",
        "ABC"
    ),
    (
        "ABCD_FULL",
        "Visų keturių komponentų požymiai",
        "All four component feature groups","ABCD"
    ),
    (
        "CONTROL",
        "Kontrolinis metodas",
        "Control method","Control"
    )
]

for technical,lt,en,short in groups:
    add(
        "feature_set",technical,lt,en,short,
        "Kontrolinis" if technical=="CONTROL" else short,
        short
    )

for technical,lt,en in [
    ("A","Klasifikavimo požymiai","Classification features"),
    ("B","Aptikimo požymiai","Detection features"),
    ("C","Anatomijos požymiai","Anatomy features"),
    ("D","Grad-CAM požymiai","Grad-CAM features")
]:
    add("feature_group",technical,lt,en,technical)

# 7. Final system components
# Names remain linked to their original context.

components = [
    (
        "classifier","MIX_B",
        "Svertinis aštuonių klasifikatorių ansamblis",
        "Weighted ensemble of eight classifiers",
        "MIX-B"
    ),
    (
        "classifier","MIX_G",
        "Dviejų klasifikatorių ansamblis",
        "Ensemble of two classifiers",
        "MIX-G"
    ),
    (
        "detector","MIX_FULL_HYBRID",
        "Hibridinis detektorių ansamblis",
        "Hybrid detector ensemble",
        "MIX-Hybrid"
    ),
    (
        "anatomy","MIX_E",
        "Anatomijos segmentavimo ansamblis",
        "Anatomical segmentation ensemble",
        "MIX-E"
    ),
    (
        "gradcam","CAM_A",
        "Anatomine informacija papildytas Grad-CAM metodas",
        "Anatomy-guided Grad-CAM method",
        "CAM-A"
    ),
    (
        "zone","Z08_FULL_EQUAL",
        "Vienodai svertinis lokalizacijos požymių derinimas",
        "Equal-weight localization evidence fusion",
        "Z08"
    )
]

for context,technical,lt,en,short in components:
    add(
        context,technical,lt,en,short,
        status="PROJECT_TERM"
    )

# 8. Diagnostic candidates

candidates = [
    (
        "V6_STANDARD",
        "Bazinis heterogeninių modelių derinimo metodas",
        "Baseline heterogeneous model fusion method",
        "V6"
    ),
    (
        "CONTROL_MIX_G",
        "Kontrolinis dviejų klasifikatorių ansamblis",
        "Control ensemble of two classifiers",
        "MIX-G"
    ),
    (
        "V7_K1_ADAPTIVE",
        "Adaptyvus klasifikatorių derinimas",
        "Adaptive classifier fusion",
        "K1"
    ),
    (
        "V7_K2_DETECTOR_L1",
        "Detektorių požymių derinimas taikant L1 logistinę regresiją",
        "Detection feature fusion using L1 logistic regression",
        "K2"
    ),
    (
        "V7_K3_AB_L2",
        "Klasifikavimo ir aptikimo požymių derinimas taikant L2 logistinę regresiją",
        "Classification and detection feature fusion using L2 logistic regression",
        "K3"
    ),
    (
        "V7_K4_ABC_HGB",
        "Anatomine informacija papildytas diagnostinis derinimas taikant HGB",
        "Anatomy-augmented diagnostic fusion using HGB",
        "K4"
    ),
    (
        "V7_K5_ABCD_HGB",
        "Visų komponentų požymių diagnostinis derinimas taikant HGB",
        "Diagnostic fusion of all component features using HGB",
        "K5"
    ),
    (
        "V7_K6_ABCD_RF",
        "Visų komponentų požymių diagnostinis derinimas taikant RF",
        "Diagnostic fusion of all component features using RF",
        "K6"
    )
]

candidate_labels = {
    "V6":"V6",
    "MIX-G":"MIX-G",
    "K1":"K1",
    "K2":"K2 - B / LR (L1)",
    "K3":"K3 - AB / LR (L2)",
    "K4":"K4 - ABC / HGB",
    "K5":"K5 - ABCD / HGB",
    "K6":"K6 - ABCD / RF"
}

for technical,lt,en,short in candidates:

    add(
        "diagnostic_candidate",
        technical,lt,en,short,
        candidate_labels[short],
        candidate_labels[short],
        status="PROJECT_TERM"
    )

# 9. System-level terminology

add(
    "system","Full Fusion V6",
    "Heterogeninių neuroninių tinklų rezultatų derinimo metodas",
    "Heterogeneous neural network output fusion method",
    "V6",
    status="PROJECT_TERM"
)

add(
    "system","Full Fusion V7",
    "Išmoktu diagnostiniu derinimu pagrįstas metodas",
    "Learned diagnostic fusion method",
    "V7",
    status="PROJECT_TERM"
)

# 10. Scientific evaluation metrics

metrics = [
    ("accuracy","Tikslumas","Accuracy","ACC"),
    ("sensitivity","Jautrumas","Sensitivity","SENS"),
    ("specificity","Specifiškumas","Specificity","SPEC"),
    ("precision","Preciziškumas","Precision","PREC"),
    ("f1","F1 rodiklis","F1 score","F1"),
    ("balanced_accuracy","Subalansuotas tikslumas",
     "Balanced accuracy","BA"),
    ("roc_auc","Plotas po ROC kreive",
     "Area under the ROC curve","ROC-AUC"),
    ("pr_auc","PR kreivės ploto rodiklis",
     "Precision-recall area metric","PR-AUC"),
    ("brier","Brier rodiklis","Brier score","Brier"),
    ("TP","Teisingai teigiami atvejai","True positives","TP"),
    ("TN","Teisingai neigiami atvejai","True negatives","TN"),
    ("FP","Klaidingai teigiami atvejai","False positives","FP"),
    ("FN","Klaidingai neigiami atvejai","False negatives","FN"),
    ("iou","Sankirtos ir sąjungos santykis",
     "Intersection over union","IoU"),
    ("dice","Dice koeficientas","Dice coefficient","Dice"),
    ("e2e_accuracy","Visos grandinės tikslumas",
     "End-to-end accuracy","E2E ACC"),
    ("e2e_balanced_accuracy","Visos grandinės subalansuotas tikslumas",
     "End-to-end balanced accuracy","E2E BA"),
    ("e2e_macro_f1","Visos grandinės makrovidutinis F1",
     "End-to-end macro F1","E2E Macro F1"),
    ("positive_e2e","Teigiamų atvejų visos grandinės tikslumas",
     "Positive-case end-to-end accuracy","Positive E2E"),
    ("conditional_zone_accuracy","Sąlyginis zonos nustatymo tikslumas",
     "Conditional zone accuracy","Zone ACC")
]

for technical,lt,en,short in metrics:
    add(
        "metric",technical,lt,en,short,
        lt,en
    )

# 11. Dataset identifiers

datasets = [
    (
        "VALID518",
        "V7 diagnostinio derinimo kūrimo rinkinys (518 vaizdų)",
        "V7 diagnostic fusion development set (518 images)"
    ),
    (
        "TEST212",
        "Pagrindinis 212 vaizdų testavimo rinkinys",
        "Primary test cohort of 212 images"
    ),
    (
        "TEST289",
        "Tiriamasis 289 vaizdų testavimo rinkinys",
        "Exploratory test cohort of 289 images"
    ),
    (
        "TEST515",
        "Retrospektyvus 515 vaizdų testavimo rinkinys",
        "Retrospective test cohort of 515 images"
    ),
    (
        "TEST501",
        "Jungtinis TEST212 ir TEST289 rinkinys",
        "Combined TEST212 and TEST289 cohort"
    ),
    (
        "TEST1016",
        "Jungtinis TEST212, TEST289 ir TEST515 rinkinys",
        "Combined TEST212, TEST289 and TEST515 cohort"
    ),
    (
        "TEST1005",
        "TEST1016 jautrumo analizės poaibis",
        "TEST1016 sensitivity analysis subset"
    ),
    (
        "TEST496",
        "TEST501 jautrumo analizės poaibis",
        "TEST501 sensitivity analysis subset"
    )
]

for technical,lt,en in datasets:
    add(
        "dataset",technical,lt,en,technical,
        status="PROJECT_TERM"
    )

# 12. Verify and save core registry

df = pd.DataFrame(entries)

assert not df.duplicated(
    ["context","technical_id"]
).any()

assert df.notna().all().all()

assert lock["selected_candidate"] in set(
    df.technical_id
)

registry = {
    "registry_version":"1.0-core",
    "status":"CORE_REGISTRY_CREATED",
    "scope":"MASTER_THESIS_V2_V7",
    "languages":["LT","EN"],
    "context_required":True,
    "original_identifiers_preserved":True,
    "full_historical_coverage_verified":False,
    "entries":entries,
    "rules":{
        "preserve_architecture_names":True,
        "preserve_original_version_ids":True,
        "do_not_rename_model_files":True,
        "do_not_modify_original_results":True,
        "unknown_identifiers":"PRESERVE_AND_REPORT",
        "ambiguous_identifiers":"REQUIRE_CONTEXT"
    }
}

json_path = OUT/"scientific_terminology_registry.json"
csv_path = OUT/"scientific_terminology_registry.csv"

json_path.write_text(
    json.dumps(registry,indent=2,ensure_ascii=False),
    encoding="utf-8"
)

df.to_csv(
    csv_path,index=False,encoding="utf-8-sig"
)

summary = df.groupby("context").size()

assert sha(lock_path)==LOCK_SHA

report = {
    "status":"CORE_TERMINOLOGY_REGISTRY_COMPLETE",
    "entries":len(df),
    "contexts":len(summary),
    "empty_csv_checks":empty_checks,
    "full_historical_coverage_verified":False,
    "figures_updated":False,
    "source_files_modified":False,
    "final_method_lock_sha256":LOCK_SHA,
    "artifacts":{
        json_path.name:sha(json_path),
        csv_path.name:sha(csv_path)
    }
}

(OUT/"core_terminology_registry_report.json").write_text(
    json.dumps(report,indent=2,ensure_ascii=False),
    encoding="utf-8"
)

print("\n[1] TERMINOLOGY REGISTRY")

print(summary.to_string())

print("\n[2] DIAGNOSTIC CANDIDATE LABELS")

for technical,lt,en,short in candidates:
    print(short,"|",candidate_labels[short])

print("\n[3] SUMMARY")
print("Registry entries:",len(df))
print("Contexts:",len(summary))
print("Languages: LT / EN")
print("Duplicate contextual IDs: 0")

print("\n"+"="*70)
print("CORE TERMINOLOGY REGISTRY COMPLETE")
print("HISTORICAL COVERAGE AUDIT PENDING")
print("ORIGINAL RESULTS AND MODELS UNCHANGED")
print("FINAL V7 METHOD LOCK PRESERVED")
print("="*70)
