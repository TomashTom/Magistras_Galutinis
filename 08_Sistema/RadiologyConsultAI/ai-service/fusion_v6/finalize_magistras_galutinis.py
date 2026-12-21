from pathlib import Path
import pandas as pd
import numpy as np
import hashlib
import shutil
import json
import time
from datetime import datetime
from functools import lru_cache

START = time.perf_counter()

ROOT = Path.cwd()
P = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"
F = ROOT / "Magistras_Galutinis"

R = P / "results/fusion_v6"
BASE = P / "results/original_vs_fusion_v6"
C = R / "final_test_evaluation/TEST1016/component_analysis"

WORK = F / "00_Darbo_eiga"
FINAL = F / "07_Galutiniai_rezultatai"

GLOBAL = WORK / "global_artifact_registry.csv"

assert GLOBAL.is_file()
assert FINAL.is_dir()

print("=" * 70)
print("MAGISTRAS_GALUTINIS - FINAL DOCUMENTATION")
print("=" * 70)

# ============================================================
# 1. GLOBAL REGISTRY AND SHA256 VERIFICATION
# ============================================================

registry = pd.read_csv(GLOBAL, low_memory=False)

assert registry["destination"].is_unique

@lru_cache(maxsize=None)
def sha256(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


checks = []

for row in registry.itertuples(index=False):

    source = ROOT / row.source
    destination = F / row.destination

    source_exists = source.is_file()
    destination_exists = destination.is_file()

    source_ok = (
        source_exists
        and sha256(str(source)) == row.sha256
    )

    destination_ok = (
        destination_exists
        and sha256(str(destination)) == row.sha256
    )

    checks.append({
        "section": row.section,
        "source": row.source,
        "destination": row.destination,
        "source_exists": source_exists,
        "destination_exists": destination_exists,
        "source_sha256_verified": source_ok,
        "destination_sha256_verified": destination_ok,
        "verified": source_ok and destination_ok
    })

checks = pd.DataFrame(checks)

checks.to_csv(
    WORK / "final_integrity_verification.csv",
    index=False
)

failed = checks[~checks["verified"]]

failed.to_csv(
    WORK / "integrity_failures.csv",
    index=False
)

print(
    f"[1/10] Existing registry integrity: "
    f"{checks['verified'].sum()}/{len(checks)}"
)

assert failed.empty, (
    "Integrity failures detected. "
    "See integrity_failures.csv"
)

# ============================================================
# 2. PREVIOUSLY SKIPPED FILES
# ============================================================

skip_records = []

for path in F.rglob("*skipped_files.csv"):

    df = pd.read_csv(path)

    if "source" not in df.columns:
        continue

    for row in df.to_dict("records"):

        source = Path(str(row["source"]))

        if not source.is_absolute():
            source = ROOT / source

        skip_records.append({
            "source": str(source),
            "exists": source.is_file(),
            "size_mb": (
                round(source.stat().st_size / 1024**2, 2)
                if source.is_file()
                else None
            ),
            "sha256": (
                sha256(str(source))
                if source.is_file()
                else None
            ),
            "reason": row.get("reason", "UNKNOWN"),
            "handling": "ORIGINAL_RETAINED_NOT_COPIED"
        })

skipped = pd.DataFrame(
    skip_records,
    columns=[
        "source", "exists", "size_mb",
        "sha256", "reason", "handling"
    ]
).drop_duplicates(subset=["source"])

skipped.to_csv(
    WORK / "final_skipped_file_registry.csv",
    index=False
)

print("[2/10] Previously skipped files:", len(skipped))

if not skipped.empty:

    for row in skipped.itertuples(index=False):

        print(
            "  ",
            Path(row.source).name,
            "| MB:", row.size_mb,
            "| exists:", row.exists
        )

# ============================================================
# 3. VERIFY EVALUATION METRICS FROM ORIGINAL PREDICTIONS
# ============================================================

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss
)

components_path = C / "fusion_v6_test1016_components.csv"

components = pd.read_csv(
    components_path,
    low_memory=False
)

assert len(components) == 1016
assert components["sha256"].nunique() == 1016

def binary(series):

    values = (
        series.astype(str)
        .str.strip()
        .str.lower()
    )

    result = values.map({
        "true": 1,
        "false": 0,
        "1": 1,
        "0": 0,
        "1.0": 1,
        "0.0": 0,
        "fracture": 1,
        "no fracture": 0,
        "no_fracture": 0
    })

    assert result.notna().all()

    return result.astype(int)


components["_gt"] = binary(
    components["gt_fracture"]
)

components["_pred"] = binary(
    components["pred_fracture"]
)

components["_prob"] = pd.to_numeric(
    components["fracture_probability"],
    errors="raise"
)

assert np.isfinite(components["_prob"]).all()

assert components["_prob"].between(0, 1).all()

subset = (
    components["evaluation_subset"]
    .astype(str)
    .str.strip()
    .str.upper()
)

test212 = components[subset == "TEST212"]
test289 = components[subset == "TEST289"]
test515 = components[subset == "TEST515"]

assert len(test212) == 212
assert len(test289) == 289
assert len(test515) == 515

excluded_sha = (
    "8873606528ec53fa6c12032ec9a49f9bd"
    "0e8f7be3791505c9f53aa4e21341447"
)

excluded = test515[
    test515["sha256"].str.lower() == excluded_sha
]

assert len(excluded) == 1
assert int(excluded["_gt"].iloc[0]) == 1

test514 = test515[
    test515["sha256"].str.lower() != excluded_sha
]

test501 = pd.concat(
    [test212, test289],
    ignore_index=True
)

test1015 = pd.concat(
    [test501, test514],
    ignore_index=True
)

populations = {
    "TEST212": test212,
    "TEST289": test289,
    "TEST501": test501,
    "TEST515": test515,
    "TEST514": test514,
    "TEST1016": components,
    "TEST1015": test1015
}

metric_rows = []

for name, df in populations.items():

    y = df["_gt"].to_numpy()
    pred = df["_pred"].to_numpy()
    prob = df["_prob"].to_numpy()

    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    metric_rows.append({
        "dataset": name,
        "n": len(df),
        "positive": tp + fn,
        "negative": tn + fp,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": (tp + tn) / len(df),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": tp / (tp + fp),
        "f1": 2 * tp / (2 * tp + fp + fn),
        "balanced_accuracy": (
            sensitivity + specificity
        ) / 2,
        "roc_auc": roc_auc_score(y, prob),
        "average_precision": average_precision_score(y, prob),
        "brier_score": brier_score_loss(y, prob),
        "source": str(components_path.relative_to(ROOT)),
        "verification": "RECOMPUTED_FROM_ORIGINAL_PREDICTIONS"
    })

verified_metrics = pd.DataFrame(metric_rows)

reference_path = (
    F / "05_End_to_End_vertinimas"
    / "08_Bendras_palyginimas"
    / "frozen_evaluation_reference_metrics.csv"
)

reference = pd.read_csv(reference_path)

merged = verified_metrics.merge(
    reference,
    on="dataset",
    suffixes=("_verified", "_reference"),
    validate="one_to_one"
)

assert len(merged) == 7

for col in [
    "n", "positive", "negative",
    "tp", "tn", "fp", "fn",
    "accuracy", "sensitivity",
    "specificity", "precision",
    "f1", "balanced_accuracy"
]:

    assert np.allclose(
        merged[f"{col}_verified"],
        merged[f"{col}_reference"],
        atol=1e-10,
        rtol=0
    ), f"Metric mismatch: {col}"

verified_metrics.to_csv(
    FINAL / "01_Pagrindines_lenteles"
    / "verified_fusion_v6_diagnostic_metrics.csv",
    index=False
)

verified_metrics.to_csv(
    F / "05_End_to_End_vertinimas"
    / "08_Bendras_palyginimas"
    / "verified_evaluation_metrics.csv",
    index=False
)

print("[3/10] Original diagnostic metrics verified: 7/7")

# ============================================================
# 4. CURATED SCIENTIFIC TABLES AND FIGURES
# ============================================================

new_records = []
selected_records = []

def select_file(source, category, group):

    source = Path(source)

    assert source.is_file(), str(source)

    relative = source.relative_to(P)

    target = FINAL / category / group / relative

    target.parent.mkdir(
        parents=True, exist_ok=True
    )

    digest = sha256(str(source))

    if target.exists():

        assert sha256(str(target)) == digest

        status = "ALREADY_VERIFIED"

    else:

        shutil.copy2(source, target)

        assert sha256(str(target)) == digest

        status = "COPIED"

    new_records.append({
        "section": "07_Galutiniai_rezultatai",
        "category": category,
        "generation": "NEW",
        "source": str(source.relative_to(ROOT)),
        "destination": str(target.relative_to(F)),
        "sha256": digest,
        "size_bytes": source.stat().st_size,
        "status": status
    })

    selected_records.append({
        "group": group,
        "type": category,
        "filename": source.name,
        "source": str(source.relative_to(ROOT)),
        "destination": str(target.relative_to(F)),
        "publication_status": "CANDIDATE_REQUIRES_REVIEW"
    })


table_groups = {
    "01_Old_vs_new": [
        BASE / "final_comparison/tables"
    ],

    "02_Classifier": [
        C / "classifier_analysis"
    ],

    "03_Detector": [
        C / "detector_final_comprehensive"
    ],

    "04_GradCAM": [
        C / "gradcam_final_comprehensive"
    ],

    "05_Anatomy": [
        C / "anatomy_final_comprehensive"
    ],

    "06_Zone_fusion": [
        C / "zone_final_comprehensive"
    ],

    "07_Complementarity": [
        C / "fusion_complementarity_final"
    ],

    "08_Error_analysis": [
        C / "comprehensive_error_analysis"
    ],

    "09_Sensitivity": [
        BASE / "final_sensitivity_analysis"
    ]
}

table_terms = [
    "summary", "metrics", "comparison",
    "ablation", "taxonomy", "decomposition",
    "per_zone", "per_source",
    "error_patterns", "method_registry",
    "limitations", "statistics",
    "confidence_interval"
]

for group, folders in table_groups.items():

    for folder in folders:

        assert folder.is_dir(), str(folder)

        for path in sorted(folder.rglob("*.csv")):

            if path.stat().st_size > 5 * 1024**2:
                continue

            name = path.name.lower()

            if any(x in name for x in [
                "per_image", "per_case",
                "all_1016", "all_183",
                "all_66", "all_117",
                "curve_points", "input_integrity"
            ]):
                continue

            if not any(
                x in name for x in table_terms
            ):
                continue

            select_file(
                path,
                "01_Pagrindines_lenteles",
                group
            )

print("[4/10] Scientific table candidates selected")

# ============================================================
# 5. FIGURE CANDIDATES
# ============================================================

figure_groups = {
    "01_Old_vs_new":
        BASE / "final_comparison",

    "02_Classifier":
        C / "classifier_analysis",

    "03_Detector":
        C / "detector_final_comprehensive",

    "04_GradCAM":
        C / "gradcam_final_comprehensive",

    "05_Anatomy":
        C / "anatomy_final_comprehensive",

    "06_Zone_fusion":
        C / "zone_final_comprehensive",

    "07_Complementarity":
        C / "fusion_complementarity_final",

    "08_Error_analysis":
        C / "comprehensive_error_analysis",

    "09_Sensitivity":
        BASE / "final_sensitivity_analysis"
}

for group, folder in figure_groups.items():

    assert folder.is_dir()

    for path in sorted(folder.rglob("*")):

        if not path.is_file():
            continue

        if path.suffix.lower() not in {
            ".png", ".pdf"
        }:
            continue

        select_file(
            path,
            "02_Pagrindiniai_grafikai",
            group
        )

selected = pd.DataFrame(selected_records)

selected.to_csv(
    FINAL / "publication_candidate_index.csv",
    index=False
)

print("[5/10] Scientific figure candidates selected")

# ============================================================
# 6. RESEARCH CHRONOLOGY
# ============================================================

chronology = pd.DataFrame([
    [
        1, "Original research",
        "DenseNet161, Grad-CAM, YOLO and Faster R-CNN",
        "Original fracture diagnosis and localization"
    ],
    [
        2, "Original anatomy and Fusion V2",
        "YOLOv8s-seg and anatomical overlap",
        "Original anatomical classification"
    ],
    [
        3, "Independent research preparation",
        "Dataset cleaning, duplicate and patient audits",
        "New experimental datasets"
    ],
    [
        4, "Dataset and model evolution",
        "V2, V3, V4 and V5 experiments",
        "Expanded classification and detection research"
    ],
    [
        5, "Grad-CAM improvement",
        "Layer fusion, LayerCAM and anatomy correction",
        "Alternative localization methods"
    ],
    [
        6, "Anatomical segmentation refinement",
        "V5 original and refined annotations",
        "Improved segmentation alternatives"
    ],
    [
        7, "Classifier MIX",
        "Heterogeneous classifier ensembles",
        "MIX_B"
    ],
    [
        8, "Detector MIX",
        "Detection fusion and calibration",
        "MIX_FULL_HYBRID"
    ],
    [
        9, "Grad-CAM MIX",
        "Alternative CAM combinations",
        "CAM_A"
    ],
    [
        10, "Anatomy MIX",
        "Segmentation ensemble alternatives",
        "MIX_E"
    ],
    [
        11, "Zone fusion",
        "Overlap, distance and CAM evidence",
        "Z08_FULL_EQUAL"
    ],
    [
        12, "Full Fusion V6",
        "Frozen configuration and runtime",
        "Final proposed method"
    ],
    [
        13, "Final evaluation",
        "TEST212, TEST289, TEST515 and derived subsets",
        "Frozen method evaluation"
    ],
    [
        14, "Component analysis",
        "Ablation, statistics and complementarity",
        "Component contribution analysis"
    ],
    [
        15, "Error analysis",
        "Quantitative and visual error analysis",
        "Observed strengths and limitations"
    ],
    [
        16, "Original versus proposed method",
        "SHARED117, COMMON_TP60 and sensitivity analysis",
        "Paired comparative evidence"
    ],
    [
        17, "Final documentation",
        "Artifact collection and integrity verification",
        "Magistras_Galutinis"
    ]
], columns=[
    "stage",
    "research_phase",
    "activities",
    "main_outcome"
])

chronology["status"] = (
    "RECONSTRUCTED_RESEARCH_SEQUENCE"
)

chronology.to_csv(
    WORK / "Chronologija"
    / "research_chronology.csv",
    index=False
)

print("[6/10] Research chronology documented")

# ============================================================
# 7. MAIN SCIENTIFIC FINDINGS
# ============================================================

main = verified_metrics.set_index("dataset")

paired = pd.read_csv(
    BASE / "final_comparison/tables"
    / "paired_main_comparison.csv"
).set_index("metric")

findings = pd.DataFrame([
    {
        "finding": "Primary diagnostic accuracy",
        "population": "TEST212",
        "value": main.loc["TEST212", "accuracy"],
        "unit": "fraction",
        "source": str(components_path.relative_to(ROOT))
    },
    {
        "finding": "Pooled diagnostic accuracy",
        "population": "TEST1016",
        "value": main.loc["TEST1016", "accuracy"],
        "unit": "fraction",
        "source": str(components_path.relative_to(ROOT))
    },
    {
        "finding": "Pooled diagnostic errors",
        "population": "TEST1016",
        "value": (
            main.loc["TEST1016", "fn"]
            + main.loc["TEST1016", "fp"]
        ),
        "unit": "count",
        "source": str(components_path.relative_to(ROOT))
    },
    {
        "finding": "Final classification improvement",
        "population": "SHARED117",
        "value": paired.loc[
            "final_accuracy", "difference_pp"
        ],
        "unit": "percentage_points",
        "source": str(
            (
                BASE / "final_comparison/tables"
                / "paired_main_comparison.csv"
            ).relative_to(ROOT)
        )
    },
    {
        "finding": "Diagnostic sensitivity change",
        "population": "SHARED117",
        "value": paired.loc[
            "sensitivity", "difference_pp"
        ],
        "unit": "percentage_points",
        "source": str(
            (
                BASE / "final_comparison/tables"
                / "paired_main_comparison.csv"
            ).relative_to(ROOT)
        )
    }
])

findings.to_csv(
    FINAL / "04_Mokslines_isvados"
    / "main_scientific_findings.csv",
    index=False
)

limitations_source = (
    BASE / "final_comparison/tables"
    / "methodological_limitations.csv"
)

select_file(
    limitations_source,
    "05_Tyrimo_apribojimai",
    "Methodological_limitations"
)

summary = """# Galutine tyrimo santrauka

## Pasiulytas metodas

Full Fusion V6:

- MIX_B
- MIX_FULL_HYBRID
- CAM_A
- MIX_E
- Z08_FULL_EQUAL

Diagnostinis slenkstis: 0.56.

## Pagrindiniai rezultatai

TEST212 diagnostinis tikslumas: 81.60 procento.

TEST1016 diagnostinis tikslumas: 81.99 procento.

TEST1016 nustatytos 183 diagnostines klaidos:
66 FN ir 117 FP.

SHARED117 galutinis klasifikavimo tikslumas
pagerejo nuo 52.14 iki 64.10 procento.

COMMON_TP60 anatomines zonos tikslumas
pagerejo nuo 65 iki 85 procentu.

## Interpretacija

Naujasis metodas pagerino galutine anatomine
klasifikacija bendroje porineje imtyje.

Taciau pirmines diagnostikos jautrumas
SHARED117 imtyje sumazejo.

Pagrindines porines imties McNemar p = 0.0541.
Papildomu jautrumo imciu rezultatai yra
retrospektyvus palaikantys irodymai.

## Apribojimai

Visiskas duomenu nepriklausomumas nepatvirtintas.
Ne visi modeliu mokymo saltiniai patvirtinti.
Klinikinis validavimas neatliktas.
Ne visos anatomines zonos turi patvirtintas anotacijas.
Ne visos vizualizacijos detaliai perziuretos.

Jungtines testavimo imtys nera papildomi
nepriklausomi testavimo eksperimentai.

## Dokumentacijos busena

Pagrindines diagnostines metrikos perskaiciuotos
is originaliu prognoziu.

Metodu pasirinkimo pagrindimo lentele dar turi
buti sutikrinta su originaliais VALID rezultatais.

Grafikai ir lenteles yra kandidatai publikavimui.
Galutine ju atranka ir formatavimas bus atlikti
magistrinio darbo rengimo metu.
"""

(
    FINAL / "04_Mokslines_isvados"
    / "research_summary.md"
).write_text(
    summary,
    encoding="utf-8"
)

print("[7/10] Scientific findings and limitations saved")

# ============================================================
# 8. GLOBAL DOCUMENTATION INDEX
# ============================================================

new_registry = pd.DataFrame(new_records)

combined = pd.concat(
    [registry, new_registry],
    ignore_index=True
).drop_duplicates(
    subset=["destination"],
    keep="last"
)

combined.to_csv(
    GLOBAL,
    index=False
)

section_summary = (
    combined.groupby("section")
    .agg(
        files=("destination", "size"),
        unique_sources=("source", "nunique"),
        size_bytes=("size_bytes", "sum")
    )
    .reset_index()
)

section_summary["size_mb"] = (
    section_summary["size_bytes"] / 1024**2
).round(2)

section_summary.to_csv(
    WORK / "documentation_section_index.csv",
    index=False
)

# Include generated documentation that does not
# originate from a copied source artifact.

registered_destinations = set(
    combined["destination"]
)

generated = []

for path in sorted(F.rglob("*")):

    if not path.is_file():
        continue

    relative = str(path.relative_to(F))

    if relative in registered_destinations:
        continue

    generated.append({
        "path": relative,
        "size_bytes": path.stat().st_size,
        "type": "GENERATED_DOCUMENTATION_OR_REGISTRY"
    })

pd.DataFrame(generated).to_csv(
    WORK / "generated_documentation_index.csv",
    index=False
)

print("[8/10] Global documentation index saved")

# ============================================================
# 9. FINAL ARCHIVE STATUS
# ============================================================

new_verified = 0

for row in new_registry.itertuples(index=False):

    source = ROOT / row.source
    destination = F / row.destination

    assert sha256(str(source)) == row.sha256
    assert sha256(str(destination)) == row.sha256

    new_verified += 1

report = {
    "status": "RESEARCH_ARCHIVE_READY_WITH_LIMITATIONS",
    "timestamp": datetime.now().isoformat(),
    "previous_artifacts_verified": len(checks),
    "new_selected_artifacts_verified": new_verified,
    "registered_artifacts": len(combined),
    "unique_original_sources": combined["source"].nunique(),
    "registered_size_gib": round(
        combined["size_bytes"].sum() / 1024**3, 3
    ),
    "integrity_failures": len(failed),
    "skipped_original_files": len(skipped),
    "skipped_originals_available": int(
        skipped["exists"].sum()
    ),
    "diagnostic_evaluation_populations_verified": 7,
    "publication_candidate_tables": int(
        (
            selected["type"]
            == "01_Pagrindines_lenteles"
        ).sum()
    ),
    "publication_candidate_png": int(
        selected["filename"].str.endswith(".png").sum()
    ),
    "publication_candidate_pdf": int(
        selected["filename"].str.endswith(".pdf").sum()
    ),
    "registered_artifact_integrity_verified": True,
    "documentation_completeness_verified": False,
    "method_selection_source_verified": False,
    "publication_figures_manually_reviewed": False,
    "full_data_independence_verified": False,
    "clinical_validation_completed": False,
    "model_weights_packaged": False,
    "system_integration_completed": False,
    "original_files_modified": False,
    "new_training": False,
    "new_inference": False,
    "elapsed_seconds": round(
        time.perf_counter() - START, 2
    )
}

(WORK / "final_archive_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

readme = """# Magistras_Galutinis

Galutinis magistrinio tyrimo dokumentacijos katalogas.

## Tyrimo metodas

Full Fusion V6.

## Tyrimo dokumentacija

00 - Darbo eiga ir bendras dokumentacijos indeksas.
01 - Duomenu rinkiniai ir auditai.
02 - Modeliu mokymas.
03 - Eksperimentiniai tyrimai ir MIX metodai.
04 - Pasiulytas metodas.
05 - End-to-end vertinimas.
06 - Klaidu analize.
07 - Galutiniai rezultatai.
13 - Senojo ir naujojo tyrimo palyginimas.

## Tolimesni darbai

08 - RadiologyConsultAI integracija.
09 - Sistemos projektavimas.
10 - Sistemos testavimas.
11 - Magistrinio darbo rengimas.
12 - Pasiruosimas gynimui.

## Svarbiausi failai

00_Darbo_eiga/global_artifact_registry.csv
00_Darbo_eiga/documentation_section_index.csv
00_Darbo_eiga/final_archive_report.json
00_Darbo_eiga/final_integrity_verification.csv
07_Galutiniai_rezultatai/publication_candidate_index.csv

## Busena

Eksperimentinio tyrimo dokumentacija surinkta.
Registruotu kopiju vientisumas patikrintas.

Tai nera savarankiskai paleidziama sistemos kopija.
Modeliu svoriai ir pirminiai vaizdai nepaketuoti.

Metodikos saltiniu patikra ir publikavimo medziagos
galutine atranka bus atliekamos rengiant darba.
"""

(F / "README.md").write_text(
    readme,
    encoding="utf-8"
)

print("[9/10] Final archive report saved")

# ============================================================
# 10. COMPACT TERMINAL OUTPUT
# ============================================================

print("\n[VERIFIED DIAGNOSTIC METRICS]")

print(
    verified_metrics[
        [
            "dataset", "n", "accuracy",
            "sensitivity", "specificity", "f1"
        ]
    ].round(4).to_string(index=False)
)

print("\n[DOCUMENTATION SECTIONS]")

print(
    section_summary[
        ["section", "files", "size_mb"]
    ].to_string(index=False)
)

print("\n[FINAL STATUS]")

for key, value in report.items():
    print(f"{key}: {value}")

print("\n[10/10] Final documentation completed")
print("MAGISTRAS_GALUTINIS RESEARCH ARCHIVE READY")

