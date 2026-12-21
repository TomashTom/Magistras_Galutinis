from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

BASE = EXP / "results/end_to_end_test212_v1"

TEST = EXP / "data/splits/locked_test_212/locked_test_212.csv"

DENSE = BASE / "densenet161_v2/per_image_predictions.csv"

FASTER = BASE / "faster_fusion_v4/per_image_predictions.csv"

YOLO = BASE / "yolo_detector_comparison/per_image_predictions.csv"

PIPELINE = BASE / "final_pipeline_fusion_v1_v2/end_to_end_per_image.csv"

OUT = EXP / "results/final_error_analysis_test212_v1"

MODELS = [
    "DenseNet161",
    "YOLOv8s",
    "YOLO11s",
    "YOLO26s",
    "Faster R-CNN",
]

ZONES = ["Proximal", "Shaft", "Distal"]

print("=" * 90)
print("GALUTINE TEST-212 KLAIDU ANALIZE")
print("=" * 90)

if OUT.exists():
    raise RuntimeError(
        f"Rezultatu katalogas jau egzistuoja: {OUT}"
    )

for p in (TEST, DENSE, FASTER, YOLO, PIPELINE):
    if not p.is_file():
        raise FileNotFoundError(p)


def read_csv(path):
    df = pd.read_csv(
        path,
        dtype={"test_id": str, "sha256": str}
    )

    df["sha256"] = df["sha256"].str.lower().str.strip()
    df["test_id"] = df["test_id"].str.strip()

    return df


def check_unique(df, name, expected):
    if len(df) != expected:
        raise RuntimeError(
            f"{name}: tiketasi {expected}, rasta {len(df)}"
        )

    if (
        df["test_id"].duplicated().any()
        or df["sha256"].duplicated().any()
    ):
        raise RuntimeError(
            f"{name}: pasikartojantys ID arba SHA256"
        )


def merge_checked(left, right, name):
    merged = left.merge(
        right,
        on=["test_id", "sha256"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not merged["_merge"].eq("both").all():
        raise RuntimeError(
            f"Nesutampa {name} TEST-212 vaizdai"
        )

    return merged.drop(columns="_merge")


# --------------------------------------------------
# 1. DUOMENU SUJUNGIMAS
# --------------------------------------------------

print("\n[1] DUOMENU SUJUNGIMAS")

test = read_csv(TEST)

check_unique(test, "TEST", 212)

df = test.copy()

df["gt_fracture"] = pd.to_numeric(
    df["gt_fracture"],
    errors="raise"
).astype(int)

if (
    int(df["gt_fracture"].sum()) != 106
    or int((df["gt_fracture"] == 0).sum()) != 106
):
    raise RuntimeError("Neteisinga TEST-212 sudetis")

dense = read_csv(DENSE)
check_unique(dense, "DenseNet", 212)

dense = dense[
    ["test_id", "sha256", "pred_fracture"]
].rename(
    columns={"pred_fracture": "DenseNet161"}
)

df = merge_checked(df, dense, "DenseNet")

faster = read_csv(FASTER)
check_unique(faster, "Faster", 212)

faster = faster[
    [
        "test_id",
        "sha256",
        "fracture_detected",
        "fusion_v2_zone",
    ]
].rename(
    columns={
        "fracture_detected": "Faster R-CNN",
        "fusion_v2_zone": "fusion_v2_standalone",
    }
)

df = merge_checked(df, faster, "Faster")

yolo = read_csv(YOLO)

if len(yolo) != 848:
    raise RuntimeError(
        f"Netiketas YOLO palyginimo dydis: {len(yolo)}"
    )

for model in ["YOLOv8s", "YOLO11s", "YOLO26s"]:

    subset = yolo[yolo["model"] == model].copy()

    check_unique(subset, model, 212)

    subset = subset[
        ["test_id", "sha256", "pred_fracture"]
    ].rename(
        columns={"pred_fracture": model}
    )

    df = merge_checked(df, subset, model)

pipeline = read_csv(PIPELINE)
check_unique(pipeline, "Pipeline", 212)

pipeline = pipeline[
    [
        "test_id",
        "sha256",
        "gt_final",
        "final_v2",
    ]
]

df = merge_checked(df, pipeline, "Pipeline")

for model in MODELS:
    df[model] = pd.to_numeric(
        df[model],
        errors="raise"
    ).astype(int)

    if not df[model].isin([0, 1]).all():
        raise RuntimeError(
            f"Netaisyklingos {model} prognozes"
        )

df["gt_zone"] = df["gt_zone"].fillna("").str.strip()

expected_final = np.where(
    df["gt_fracture"] == 0,
    "No fracture",
    df["gt_zone"]
)

if not np.array_equal(
    expected_final,
    df["gt_final"].to_numpy()
):
    raise RuntimeError(
        "Nesutampa End-to-end tikrosios klases"
    )

print("Sujungta:", len(df))
print("Modeliai:", len(MODELS))

# --------------------------------------------------
# 2. VISU MODELIU KLAIDOS
# --------------------------------------------------

print("\n[2] VISU MODELIU KLAIDOS")

positive = df[df["gt_fracture"] == 1].copy()
negative = df[df["gt_fracture"] == 0].copy()

positive["detected_count"] = positive[MODELS].sum(axis=1)
negative["false_positive_count"] = negative[MODELS].sum(axis=1)

all_missed = positive[
    positive["detected_count"] == 0
].copy()

all_detected = positive[
    positive["detected_count"] == len(MODELS)
].copy()

all_false_positive = negative[
    negative["false_positive_count"] == len(MODELS)
].copy()

print("Tikru luzimu:", len(positive))
print("Visi 5 modeliai praleido:", len(all_missed))
print("Visi 5 modeliai aptiko:", len(all_detected))
print(
    "Visi 5 klaidingai aptiko luzi:",
    len(all_false_positive)
)

print("\nKiek modeliu aptiko tikra luzi:")

print(
    positive["detected_count"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nKiek modeliu klaidingai aptiko luzi:")

print(
    negative["false_positive_count"]
    .value_counts()
    .sort_index()
    .to_string()
)

# --------------------------------------------------
# 3. KLAIDOS PAGAL ANATOMINES ZONAS
# --------------------------------------------------

print("\n[3] APTIKIMAS PAGAL ANATOMINES ZONAS")

zone_rows = []

for zone in ZONES:

    subset = positive[
        positive["gt_zone"] == zone
    ]

    for model in MODELS:

        zone_rows.append({
            "zone": zone,
            "model": model,
            "n": int(len(subset)),
            "detected": int(subset[model].sum()),
            "missed": int(
                (subset[model] == 0).sum()
            ),
            "sensitivity": (
                float(subset[model].mean())
                if len(subset)
                else None
            ),
        })

zone_metrics = pd.DataFrame(zone_rows)

print(
    zone_metrics.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# --------------------------------------------------
# 4. MODELIU NESUTAPIMAI
# --------------------------------------------------

print("\n[4] MODELIU NESUTAPIMAI")

pair_rows = []

for i, model_a in enumerate(MODELS):

    for model_b in MODELS[i + 1:]:

        a = positive[model_a].eq(1)
        b = positive[model_b].eq(1)

        pair_rows.append({
            "model_a": model_a,
            "model_b": model_b,
            "both_detected": int((a & b).sum()),
            "only_a": int((a & ~b).sum()),
            "only_b": int((~a & b).sum()),
            "both_missed": int((~a & ~b).sum()),
        })

pair_metrics = pd.DataFrame(pair_rows)

print(pair_metrics.to_string(index=False))

# --------------------------------------------------
# 5. END-TO-END KLAIDOS
# --------------------------------------------------

print("\n[5] END-TO-END FUSION V2 KLAIDOS")

df["pipeline_correct"] = (
    df["final_v2"] == df["gt_final"]
).astype(int)

positive = df[df["gt_fracture"] == 1].copy()

pipeline_errors = positive[
    positive["pipeline_correct"] == 0
].copy()

print(
    "Teisingi 4 klasiu sprendimai:",
    int(df["pipeline_correct"].sum()),
    "/212"
)

print(
    "Neteisingi tikru luzimu zonu sprendimai:",
    len(pipeline_errors)
)

print("\nKlaidos pagal tikraja zona:")

for zone in ZONES:
    subset = positive[
        positive["gt_zone"] == zone
    ]

    correct = int(
        (subset["final_v2"] == zone).sum()
    )

    print(
        f"{zone:10}: "
        f"teisinga {correct}/{len(subset)}"
    )

print("\nGalutines prognozes tikriems luziams:")

print(
    positive["final_v2"]
    .value_counts()
    .to_string()
)

# --------------------------------------------------
# 6. DUOMENU SALTINIU ANALIZE
# --------------------------------------------------

print("\n[6] DUOMENU SALTINIAI")

source_rows = []

for source, subset in df.groupby(
    "source",
    dropna=False
):

    source_rows.append({
        "source": str(source),
        "n": len(subset),
        "fractures": int(
            subset["gt_fracture"].sum()
        ),
        "pipeline_accuracy": float(
            subset["pipeline_correct"].mean()
        ),
        "dense_accuracy": float(
            (
                subset["DenseNet161"]
                == subset["gt_fracture"]
            ).mean()
        ),
    })

source_metrics = pd.DataFrame(source_rows)

print(source_metrics.to_string(index=False))

# --------------------------------------------------
# 7. BBOX ANOTACIJU INVENTORIZACIJA
# --------------------------------------------------

print("\n[7] TEST-212 BBOX ANOTACIJU PATIKRA")

bbox_columns = [
    c for c in test.columns
    if any(
        key in c.lower()
        for key in [
            "bbox",
            "x_min",
            "xmin",
            "xmax",
            "ymin",
            "ymax",
            "box",
            "annotation",
        ]
    )
]

print("Manifesto BBox/anotaciju stulpeliai:", bbox_columns)

print(
    "Pastaba: stulpeliu nebuvimas neirodo, "
    "kad anotaciju nera kituose kataloguose."
)

# --------------------------------------------------
# 8. REZULTATU ISSAUGOJIMAS
# --------------------------------------------------

OUT.mkdir(parents=True, exist_ok=False)

df.to_csv(
    OUT / "all_models_per_image.csv",
    index=False,
    encoding="utf-8-sig"
)

all_missed.to_csv(
    OUT / "fractures_missed_by_all_models.csv",
    index=False,
    encoding="utf-8-sig"
)

all_detected.to_csv(
    OUT / "fractures_detected_by_all_models.csv",
    index=False,
    encoding="utf-8-sig"
)

all_false_positive.to_csv(
    OUT / "false_positives_by_all_models.csv",
    index=False,
    encoding="utf-8-sig"
)

zone_metrics.to_csv(
    OUT / "detection_by_anatomical_zone.csv",
    index=False,
    encoding="utf-8-sig"
)

pair_metrics.to_csv(
    OUT / "model_disagreement.csv",
    index=False,
    encoding="utf-8-sig"
)

pipeline_errors.to_csv(
    OUT / "pipeline_fracture_errors.csv",
    index=False,
    encoding="utf-8-sig"
)

source_metrics.to_csv(
    OUT / "results_by_source.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "test_images": 212,
    "fractures": 106,
    "no_fractures": 106,
    "models": MODELS,
    "fractures_missed_by_all": int(len(all_missed)),
    "fractures_detected_by_all": int(len(all_detected)),
    "false_positives_by_all": int(len(all_false_positive)),
    "pipeline_correct": int(
        df["pipeline_correct"].sum()
    ),
    "pipeline_accuracy": float(
        df["pipeline_correct"].mean()
    ),
    "bbox_columns_in_test_manifest": bbox_columns,
}

with (OUT / "summary.json").open(
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        summary,
        f,
        indent=2,
        ensure_ascii=False
    )

print("\n" + "=" * 90)
print("KLAIDU ANALIZE BAIGTA")
print("=" * 90)

print("Rezultatai:", OUT)
print("TEST-212 nepakeistas.")
print("Modeliu svoriai nepakeisti.")
print("Ankstesni rezultatai nepakeisti.")
