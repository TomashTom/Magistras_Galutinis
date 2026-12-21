from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

EXP = (
    Path(r"C:\Users\smols\Documents\Magistras_v2")
    / "Magistras_Naujas_Nepriklausomas_Tyrimas"
)

SOURCE = (
    EXP
    / "results/ensemble_v1/ensemble_analysis_v1"
    / "all_model_and_ensemble_predictions.csv"
)

OUT = (
    EXP
    / "results/ensemble_v1/ensemble_threshold_analysis_v1"
)

if OUT.exists():
    raise RuntimeError(
        "Rezultatu katalogas jau egzistuoja. "
        "Nieko neperrasysime."
    )

if not SOURCE.is_file():
    raise FileNotFoundError(SOURCE)

df = pd.read_csv(SOURCE)

MODELS = {
    "ConvNeXt": "prob_ConvNeXtTiny",
    "DenseNet_V3E": "prob_DenseNet_V3E",
    "Ensemble_W3": (
        "prob_W3_DenseC_Efficient_ConvNeXt"
    ),
}

THRESHOLDS = [
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
]

required = {
    "sha256",
    "gt_fracture",
    *MODELS.values(),
}

missing = required - set(df.columns)

if missing:
    raise RuntimeError(
        f"Truksta stulpeliu: {missing}"
    )

if len(df) != 700:
    raise RuntimeError(
        "VALID turi tureti 700 vaizdu."
    )

if df["sha256"].duplicated().any():
    raise RuntimeError(
        "VALID SHA256 dublikatai."
    )

y = df["gt_fracture"].astype(int).to_numpy()

if int(y.sum()) != 340:
    raise RuntimeError(
        "Tikimasi 340 fracture atveju."
    )

if int((y == 0).sum()) != 360:
    raise RuntimeError(
        "Tikimasi 360 no-fracture atveju."
    )

probabilities = {}

for name, column in MODELS.items():

    p = pd.to_numeric(
        df[column],
        errors="raise"
    ).to_numpy(dtype=float)

    if not np.isfinite(p).all():
        raise RuntimeError(
            f"{name}: NaN arba Inf"
        )

    if ((p < 0) | (p > 1)).any():
        raise RuntimeError(
            f"{name}: neteisingos tikimybes."
        )

    probabilities[name] = p


def calculate_metrics(y, p, threshold):

    pred = (p >= threshold).astype(int)

    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    precision = (
        tp / (tp + fp)
        if tp + fp > 0 else 0
    )

    sensitivity = (
        tp / (tp + fn)
        if tp + fn > 0 else 0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0 else 0
    )

    f1 = (
        2 * precision * sensitivity
        / (precision + sensitivity)
        if precision + sensitivity > 0 else 0
    )

    return {
        "threshold": threshold,
        "accuracy": (tp + tn) / len(y),
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


print("=" * 90)
print("ENSEMBLE - SLENKSCIU IR KLAIDU ANALIZE")
print("=" * 90)

print("VALID:", len(df))
print("Fracture:", int(y.sum()))
print("No fracture:", int((y == 0).sum()))
print("TEST-212: NENAUDOJAMAS")

results = []

for name, p in probabilities.items():

    for threshold in THRESHOLDS:

        row = calculate_metrics(
            y,
            p,
            threshold
        )

        row["model"] = name

        results.append(row)

results_df = pd.DataFrame(results)

print("\n" + "=" * 90)
print("ENSEMBLE W3 - SLENKSCIU PALYGINIMAS")
print("=" * 90)

cols = [
    "threshold",
    "accuracy",
    "sensitivity",
    "specificity",
    "f1",
    "fn",
    "fp",
]

w3_results = results_df[
    results_df["model"] == "Ensemble_W3"
]

print(
    w3_results[cols].to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# ============================================================
# KLAIDU ANALIZE PRIE 0.5
# ============================================================

error_rows = []

for name, p in probabilities.items():

    pred = (p >= 0.5).astype(int)

    wrong = pred != y

    subset = df.loc[wrong].copy()

    subset["model"] = name

    subset["model_probability"] = p[wrong]

    subset["model_prediction"] = pred[wrong]

    subset["error_type"] = np.where(
        y[wrong] == 1,
        "FN",
        "FP"
    )

    subset["distance_from_threshold"] = np.abs(
        p[wrong] - 0.5
    )

    error_rows.append(subset)

errors_df = pd.concat(
    error_rows,
    ignore_index=True
)

errors_df = errors_df.sort_values(
    ["model", "error_type", "model_probability"]
)

# ============================================================
# DUOMENU SALTINIU ANALIZE
# ============================================================

source_candidates = [
    "canonical_source",
    "source",
    "dataset_source",
]

source_column = next(
    (
        c for c in source_candidates
        if c in df.columns
    ),
    None
)

source_rows = []

if source_column is not None:

    print("\n" + "=" * 90)
    print("REZULTATAI PAGAL DUOMENU SALTINIUS")
    print("=" * 90)

    sources = (
        df[source_column]
        .fillna("UNKNOWN")
        .astype(str)
    )

    for source in sorted(sources.unique()):

        mask = (
            sources.to_numpy() == source
        )

        yy = y[mask]

        for name, p in probabilities.items():

            mm = calculate_metrics(
                yy,
                p[mask],
                0.5
            )

            source_rows.append({
                "source": source,
                "model": name,
                "n": int(mask.sum()),
                "fracture_n": int(
                    (yy == 1).sum()
                ),
                "no_fracture_n": int(
                    (yy == 0).sum()
                ),
                **mm,
            })

    source_df = pd.DataFrame(
        source_rows
    )

    print(
        source_df[
            [
                "source",
                "model",
                "n",
                "fracture_n",
                "no_fracture_n",
                "tp",
                "fn",
                "tn",
                "fp",
            ]
        ].to_string(index=False)
    )

else:

    source_df = pd.DataFrame()

    print(
        "\nDuomenu saltinio stulpelio nerasta. "
        "Sio pjūvio nevertiname."
    )

# ============================================================
# GRAFIKAS
# ============================================================

fig, ax = plt.subplots(figsize=(11, 6))

for name in MODELS:

    sub = results_df[
        results_df["model"] == name
    ]

    ax.plot(
        sub["threshold"],
        sub["sensitivity"],
        marker="o",
        label=f"{name} sensitivity"
    )

    ax.plot(
        sub["threshold"],
        sub["specificity"],
        linestyle="--",
        label=f"{name} specificity"
    )

ax.set_xlabel(
    "Classification threshold"
)

ax.set_ylabel(
    "Metric value"
)

ax.set_title(
    "Sensitivity and specificity across thresholds (VALID-700)"
)

ax.set_ylim(0, 1.02)

ax.grid(alpha=0.25)

ax.legend(
    fontsize=8,
    ncol=2
)

fig.tight_layout()

# ============================================================
# OUTPUT
# ============================================================

OUT.mkdir(
    parents=True,
    exist_ok=False
)

results_df.to_csv(
    OUT / "threshold_metrics.csv",
    index=False
)

errors_df.to_csv(
    OUT / "classification_errors.csv",
    index=False
)

if not source_df.empty:

    source_df.to_csv(
        OUT / "source_analysis.csv",
        index=False
    )

fig.savefig(
    OUT / "threshold_sensitivity_specificity.png",
    dpi=300
)

plt.close(fig)

print("\n" + "=" * 90)
print("ANALIZE BAIGTA")
print("=" * 90)

print("Rezultatu katalogas:", OUT)

print("\nIssaugota:")
print("threshold_metrics.csv")
print("classification_errors.csv")

if not source_df.empty:
    print("source_analysis.csv")

print("threshold_sensitivity_specificity.png")

print("\nTEST-212 nepanaudotas.")
print("Ankstesni modeliai nepakeisti.")
