from pathlib import Path
import pandas as pd

EXP = Path(__file__).resolve().parent
OUT = EXP / "results/detector_mix_v1/visual_duplicate_audit"

pairs = pd.read_csv(
    OUT / "all_visual_duplicate_candidates.csv",
    dtype=str
).fillna("")

print("=" * 80)
print("DETECTOR MIX - DUPLICATE CANDIDATE DETAILS")
print("=" * 80)

manual = pairs[
    pairs.status == "MANUAL_REVIEW_REQUIRED"
]

protected = pairs[
    pairs.status == "PROTECTED_SUSPECTED_DUPLICATE"
]

print("\nNEW MANUAL REVIEW PAIRS")

for row in manual.itertuples(index=False):

    print("\nPAIR:", row.pair_id)
    print("pHash distance:", row.phash_distance)
    print("dHash distance:", row.dhash_distance)

    print("A:", row.image_a)
    print("TRAIN A:", row.train_datasets_a)
    print("VALID A:", row.valid_datasets_a)

    print("B:", row.image_b)
    print("TRAIN B:", row.train_datasets_b)
    print("VALID B:", row.valid_datasets_b)

print("\nPROTECTED SUSPECTED DUPLICATES")

records = []

for row in protected.itertuples(index=False):

    print("\nPAIR:", row.pair_id)
    print("pHash:", row.phash_distance)
    print("dHash:", row.dhash_distance)

    print("TRAIN A:", row.train_datasets_a)
    print("VALID A:", row.valid_datasets_a)
    print("TEST A:", row.protected_test_sets_a)

    print("TRAIN B:", row.train_datasets_b)
    print("VALID B:", row.valid_datasets_b)
    print("TEST B:", row.protected_test_sets_b)

    for dataset_side, test_side in [
        ("a", "b"),
        ("b", "a")
    ]:

        for split in ["train", "valid"]:

            datasets = getattr(
                row,
                f"{split}_datasets_{dataset_side}"
            )

            tests = getattr(
                row,
                f"protected_test_sets_{test_side}"
            )

            for dataset in datasets.split(";"):

                for test in tests.split(";"):

                    if not dataset or not test:
                        continue

                    records.append({
                        "pair_id": row.pair_id,
                        "dataset": dataset,
                        "split": split.upper(),
                        "test_set": test,
                        "detector_sha256": getattr(
                            row,
                            f"sha256_{dataset_side}"
                        )
                    })

df = pd.DataFrame(
    records,
    columns=[
        "pair_id",
        "dataset",
        "split",
        "test_set",
        "detector_sha256"
    ]
)

df.to_csv(
    OUT / "suspected_duplicate_dataset_exposure.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSUSPECTED DATASET TEST EXPOSURE")

if not df.empty:

    print(
        df.groupby([
            "dataset",
            "split",
            "test_set"
        ]).agg(
            pairs=("pair_id", "nunique"),
            images=("detector_sha256", "nunique")
        ).reset_index().to_string(index=False)
    )

else:
    print("None")

print("\nFINAL SUMMARY")
print("New manual review pairs:", len(manual))
print("Protected suspected pairs:", len(protected))
print(
    "Direct detector-to-TEST suspected pairs:",
    protected.detector_test.str.lower().eq("true").sum()
)
print(
    "Affected detector images:",
    df.detector_sha256.nunique()
)
print("Images opened: 0")
print("Original files modified: False")

