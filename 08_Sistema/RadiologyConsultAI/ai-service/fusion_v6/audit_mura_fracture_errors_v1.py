from pathlib import Path
import numpy as np
import pandas as pd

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
    / "results/ensemble_v1/mura_fracture_error_audit_v1"
)

if not SOURCE.is_file():
    raise FileNotFoundError(SOURCE)

if OUT.exists():
    raise RuntimeError(
        "Rezultatu katalogas jau egzistuoja. "
        "Failu neperrasysime."
    )

df = pd.read_csv(SOURCE)

REQUIRED = {
    "sha256",
    "canonical_source",
    "gt_fracture",
    "prob_DenseNet_V3E",
    "prob_ConvNeXtTiny",
    "prob_SwinTiny",
    "prob_W3_DenseC_Efficient_ConvNeXt",
}

missing = REQUIRED - set(df.columns)

if missing:
    raise RuntimeError(
        f"Truksta stulpeliu: {missing}"
    )

if len(df) != 700:
    raise RuntimeError("Neteisingas VALID dydis")

if df["sha256"].duplicated().any():
    raise RuntimeError("SHA256 dublikatai")

source = (
    df["canonical_source"]
    .astype(str)
    .str.strip()
    .str.upper()
)

mura = df.loc[
    (source == "MURA")
    & (df["gt_fracture"].astype(int) == 1)
].copy()

if len(mura) != 58:
    raise RuntimeError(
        f"Tiketasi 58 MURA luzimu, rasta {len(mura)}"
    )

MODELS = {
    "DenseNet_V3E": "prob_DenseNet_V3E",
    "ConvNeXt": "prob_ConvNeXtTiny",
    "SwinTiny": "prob_SwinTiny",
    "W3": "prob_W3_DenseC_Efficient_ConvNeXt",
}

print("=" * 90)
print("MURA-58 - FRACTURE ERROR AUDIT")
print("=" * 90)

print("Fracture images:", len(mura))
print("TEST-212: NENAUDOJAMAS")

for name, column in MODELS.items():

    p = pd.to_numeric(
        mura[column],
        errors="raise"
    ).to_numpy(dtype=float)

    if not np.isfinite(p).all():
        raise RuntimeError(
            f"{name}: NaN arba Inf"
        )

    if ((p < 0) | (p > 1)).any():
        raise RuntimeError(
            f"{name}: neteisingos tikimybes"
        )

    mura[f"{name}_prob"] = p

    mura[f"{name}_FN"] = (
        p < 0.5
    ).astype(int)

    print(
        f"{name:15s} "
        f"FN={int((p < 0.5).sum())}"
    )

# W3 alternatyvus slenkstis

mura["W3_FN_025"] = (
    mura["W3_prob"] < 0.25
).astype(int)

mura["W3_FN_040"] = (
    mura["W3_prob"] < 0.40
).astype(int)

fn_columns = [
    "DenseNet_V3E_FN",
    "ConvNeXt_FN",
    "SwinTiny_FN",
    "W3_FN",
]

mura["missed_model_count"] = (
    mura[fn_columns].sum(axis=1)
)

mura["all_four_missed"] = (
    mura["missed_model_count"] == 4
)

mura["at_least_three_missed"] = (
    mura["missed_model_count"] >= 3
)

mura["all_four_detected"] = (
    mura["missed_model_count"] == 0
)

mura["ConvNeXt_missed_W3_detected"] = (
    (mura["ConvNeXt_FN"] == 1)
    & (mura["W3_FN"] == 0)
)

mura["W3_missed_DenseE_detected"] = (
    (mura["W3_FN"] == 1)
    & (mura["DenseNet_V3E_FN"] == 0)
)

print("\n" + "=" * 90)
print("BENDRU KLAIDU SUVESTINE")
print("=" * 90)

print(
    "Visi 4 modeliai praleido:",
    int(mura["all_four_missed"].sum())
)

print(
    "Bent 3 modeliai praleido:",
    int(mura["at_least_three_missed"].sum())
)

print(
    "Visi 4 modeliai aptiko:",
    int(mura["all_four_detected"].sum())
)

print(
    "ConvNeXt praleido, W3 aptiko:",
    int(
        mura[
            "ConvNeXt_missed_W3_detected"
        ].sum()
    )
)

print(
    "W3 praleido, DenseNet V3-E aptiko:",
    int(
        mura[
            "W3_missed_DenseE_detected"
        ].sum()
    )
)

print("\nW3 prie skirtingu slenksciu:")

print(
    "W3 threshold 0.25 - FN:",
    int(mura["W3_FN_025"].sum())
)

print(
    "W3 threshold 0.40 - FN:",
    int(mura["W3_FN_040"].sum())
)

print(
    "W3 threshold 0.50 - FN:",
    int(mura["W3_FN"].sum())
)

print("\n" + "=" * 90)
print("PRALEISTU LUZIMU SKAICIAUS PASISKIRSTYMAS")
print("=" * 90)

print(
    mura["missed_model_count"]
    .value_counts()
    .sort_index()
    .to_string()
)

# Anatomines zonas naudojame tik jeigu turime
# tiesiogiai pateiktas zymas.
# Ju nebandome speti is rentgenogramos pavadinimo.

zone_candidates = [
    "gt_zone",
    "anatomical_zone",
    "fracture_zone",
    "zone",
]

zone_column = next(
    (
        c for c in zone_candidates
        if c in mura.columns
    ),
    None
)

if zone_column is not None:

    print("\n" + "=" * 90)
    print("ANATOMINIU ZONU ZYMOS")
    print("=" * 90)

    print(
        mura.groupby(
            zone_column,
            dropna=False
        )[
            [
                "DenseNet_V3E_FN",
                "ConvNeXt_FN",
                "SwinTiny_FN",
                "W3_FN",
            ]
        ].agg(["count", "sum"]).to_string()
    )

    print(
        "\nPastaba: zonu zymu patikimumas "
        "siame etape dar nepatvirtintas."
    )

else:

    print(
        "\nAnatominiu zonu stulpelio nera. "
        "Zonu analizes nekurėme."
    )

# Atrenkame sunkiausius atvejus

difficult = mura.loc[
    mura["at_least_three_missed"]
].copy()

difficult = difficult.sort_values(
    ["missed_model_count", "W3_prob"],
    ascending=[False, True]
)

w3_missed = mura.loc[
    mura["W3_FN"] == 1
].copy()

w3_missed = w3_missed.sort_values(
    "W3_prob"
)

OUT.mkdir(
    parents=True,
    exist_ok=False
)

mura.sort_values(
    ["missed_model_count", "W3_prob"],
    ascending=[False, True]
).to_csv(
    OUT / "mura_all_58_fractures.csv",
    index=False
)

difficult.to_csv(
    OUT / "mura_difficult_fractures.csv",
    index=False
)

w3_missed.to_csv(
    OUT / "mura_w3_missed_fractures.csv",
    index=False
)

mura.loc[
    mura["ConvNeXt_missed_W3_detected"]
].to_csv(
    OUT / "mura_w3_rescued_from_convnext.csv",
    index=False
)

mura.loc[
    mura["W3_missed_DenseE_detected"]
].to_csv(
    OUT / "mura_dense_e_rescued_from_w3.csv",
    index=False
)

print("\n" + "=" * 90)
print("AUDITAS BAIGTAS")
print("=" * 90)

print("Rezultatu katalogas:", OUT)

print("\nIssaugota:")
print("mura_all_58_fractures.csv")
print("mura_difficult_fractures.csv")
print("mura_w3_missed_fractures.csv")
print("mura_w3_rescued_from_convnext.csv")
print("mura_dense_e_rescued_from_w3.csv")

print("\nTEST-212 nepanaudotas.")
print("Originalus modeliai ir rezultatai nepakeisti.")
