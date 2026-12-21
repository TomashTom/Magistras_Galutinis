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
    / "results/ensemble_v1/ensemble_error_analysis_v1"
)

if OUT.exists():
    raise RuntimeError(
        "Rezultatu katalogas jau egzistuoja. "
        "Nieko neperrasysime."
    )

if not SOURCE.is_file():
    raise FileNotFoundError(SOURCE)

df = pd.read_csv(SOURCE)

models = {
    "ConvNeXt": "prob_ConvNeXtTiny",
    "DenseNet_V3C": "prob_DenseNet_V3C",
    "DenseNet_V3E": "prob_DenseNet_V3E",
    "SwinTiny": "prob_SwinTiny",
    "Ensemble_W3": "prob_W3_DenseC_Efficient_ConvNeXt",
}

required = {
    "sha256",
    "gt_fracture",
    *models.values(),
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
        "SHA256 dublikatai."
    )

y = df["gt_fracture"].astype(int).to_numpy()

if set(np.unique(y)) != {0, 1}:
    raise RuntimeError("Neteisingos klases.")

if int(y.sum()) != 340:
    raise RuntimeError("Neteisingas fracture kiekis.")

predictions = {}
probabilities = {}

for name, column in models.items():

    p = pd.to_numeric(
        df[column],
        errors="raise"
    ).to_numpy(dtype=float)

    if not np.isfinite(p).all():
        raise RuntimeError(
            f"{name}: NaN arba Inf"
        )

    if np.any((p < 0) | (p > 1)):
        raise RuntimeError(
            f"{name}: tikimybes uz [0,1]"
        )

    probabilities[name] = p
    predictions[name] = (p >= 0.5).astype(int)


def summary(name):

    pred = predictions[name]

    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    return {
        "model": name,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "accuracy": (tp + tn) / len(y),
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
    }


summary_df = pd.DataFrame(
    [summary(name) for name in models]
)

print("=" * 85)
print("ENSEMBLE V1 - KLAIDU ANALIZE")
print("=" * 85)

print("\nMODELIU PALYGINIMAS")
print(summary_df.to_string(index=False))

conv = predictions["ConvNeXt"]
w3 = predictions["Ensemble_W3"]

w3_rescued = (
    (y == 1)
    & (conv == 0)
    & (w3 == 1)
)

w3_lost = (
    (y == 1)
    & (conv == 1)
    & (w3 == 0)
)

w3_new_fp = (
    (y == 0)
    & (conv == 0)
    & (w3 == 1)
)

w3_removed_fp = (
    (y == 0)
    & (conv == 1)
    & (w3 == 0)
)

print("\n" + "=" * 85)
print("W3 PALYGINIMAS SU CONVNEXT")
print("=" * 85)

print(
    "W3 papildomai aptiko luzimu:",
    int(w3_rescued.sum())
)

print(
    "W3 praleido luzimu, kuriuos aptiko ConvNeXt:",
    int(w3_lost.sum())
)

print(
    "W3 nauji klaidingi teigiami:",
    int(w3_new_fp.sum())
)

print(
    "W3 panaikinti ConvNeXt klaidingi teigiami:",
    int(w3_removed_fp.sum())
)

print("\n" + "=" * 85)
print("W3 KLAIDOS")
print("=" * 85)

w3_fn = (y == 1) & (w3 == 0)
w3_fp = (y == 0) & (w3 == 1)

print("W3 FN:", int(w3_fn.sum()))
print("W3 FP:", int(w3_fp.sum()))

near = np.abs(
    probabilities["Ensemble_W3"] - 0.5
)

for margin in (0.01, 0.025, 0.05, 0.10):

    count = int((near <= margin).sum())

    print(
        f"W3 tikimybe 0.5 +/- {margin:.3f}:",
        count
    )

def save_subset(mask, filename):

    result = df.loc[mask].copy()

    result = result.sort_values(
        "prob_W3_DenseC_Efficient_ConvNeXt"
    )

    result.to_csv(
        OUT / filename,
        index=False
    )


OUT.mkdir(
    parents=True,
    exist_ok=False
)

summary_df.to_csv(
    OUT / "model_comparison.csv",
    index=False
)

save_subset(
    w3_rescued,
    "w3_rescued_fractures.csv"
)

save_subset(
    w3_lost,
    "w3_lost_fractures.csv"
)

save_subset(
    w3_fn,
    "w3_false_negatives.csv"
)

save_subset(
    w3_fp,
    "w3_false_positives.csv"
)

save_subset(
    w3_new_fp,
    "w3_new_false_positives.csv"
)

# ------------------------------------
# GRAFIKAS: FN / FP
# ------------------------------------

names = summary_df["model"].tolist()

fn_values = summary_df["FN"].to_numpy()
fp_values = summary_df["FP"].to_numpy()

x = np.arange(len(names))
width = 0.35

fig, ax = plt.subplots(figsize=(11, 5))

ax.bar(
    x - width / 2,
    fn_values,
    width,
    label="False negatives"
)

ax.bar(
    x + width / 2,
    fp_values,
    width,
    label="False positives"
)

ax.set_xticks(x)
ax.set_xticklabels(
    names,
    rotation=15,
    ha="right"
)

ax.set_ylabel("Number of cases")

ax.set_title(
    "Classification errors on VALID-700"
)

ax.legend()

ax.grid(
    axis="y",
    alpha=0.25
)

fig.tight_layout()

fig.savefig(
    OUT / "classification_errors.png",
    dpi=300
)

plt.close(fig)

print("\n" + "=" * 85)
print("ANALIZE BAIGTA")
print("=" * 85)

print("Rezultatu katalogas:", OUT)

print("\nIssaugota:")
print("model_comparison.csv")
print("w3_rescued_fractures.csv")
print("w3_lost_fractures.csv")
print("w3_false_negatives.csv")
print("w3_false_positives.csv")
print("w3_new_false_positives.csv")
print("classification_errors.png")

print("\nTEST-212 nepanaudotas.")
print("Ankstesni rezultatai nepakeisti.")
