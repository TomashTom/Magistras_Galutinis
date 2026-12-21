from pathlib import Path
import pandas as pd

EXP = Path(__file__).resolve().parent

ROOT = EXP / "results/detector_mix_v1"
OUT = ROOT / "protected_visual_audit_final"

pairs = pd.read_csv(
    OUT / "final_protected_visual_pairs.csv"
)

exposure = pd.read_csv(
    OUT / "final_visual_dataset_exposure.csv"
)

print("=" * 90)
print("DETECTOR MIX - FINAL VISUAL RISK SUMMARY")
print("=" * 90)

unresolved = pairs[
    pairs.status.isin([
        "VERY_HIGH_SIMILARITY",
        "IDENTICAL_PERCEPTUAL_HASHES",
        "UNRESOLVED_SIMILARITY"
    ])
].copy()

columns = [
    "final_pair_id",
    "previous_pair_id",
    "phash_distance",
    "dhash_distance",
    "same_dimensions",
    "ssim_512",
    "mae_512",
    "normalized_mae",
    "ncc_512",
    "status"
]

print("\nALL UNRESOLVED PAIRS")

print(
    unresolved.sort_values(
        "ssim_512",
        ascending=False
    )[columns].round(6).to_string(index=False)
)

modern = exposure[
    exposure.dataset_name.isin([
        "detection_v4_mixed_v1",
        "detection_v5_mixed_v1"
    ])
    & exposure.test_set.isin([
        "TEST212",
        "TEST515"
    ])
].copy()

modern = modern.merge(
    pairs[[
        "final_pair_id",
        "phash_distance",
        "dhash_distance",
        "same_dimensions",
        "ssim_512",
        "mae_512",
        "ncc_512"
    ]],
    on="final_pair_id",
    how="left"
)

print("\nV4/V5 - DETAILED TEST EXPOSURE")

print(
    modern[[
        "dataset_name",
        "split",
        "test_set",
        "final_pair_id",
        "previous_pair_id",
        "ssim_512",
        "mae_512",
        "ncc_512",
        "status"
    ]].sort_values([
        "dataset_name",
        "ssim_512"
    ], ascending=[True, False])
    .round(6).to_string(index=False)
)

modern.to_csv(
    OUT / "modern_visual_risk_details.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSIMILARITY DISTRIBUTION")

for threshold in [
    0.999,
    0.995,
    0.990,
    0.950,
    0.900,
    0.800,
    0.700
]:

    count = int(
        (unresolved.ssim_512 >= threshold).sum()
    )

    print(
        f"SSIM >= {threshold:.3f}: {count}"
    )

print("\nFINAL SUMMARY")

print("Unresolved pairs:", len(unresolved))

print(
    "Modern affected TEST515 images:",
    modern.loc[
        modern.test_set == "TEST515",
        "test_sha256"
    ].nunique()
)

print(
    "Modern affected TEST212 images:",
    modern.loc[
        modern.test_set == "TEST212",
        "test_sha256"
    ].nunique()
)

print("New images opened: 0")
print("Original files modified: False")

