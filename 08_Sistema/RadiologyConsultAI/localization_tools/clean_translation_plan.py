import pandas as pd
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
AUDIT = APP / "localization_tools" / "global_audit"

source = AUDIT / "global_translation_plan.csv"

df = pd.read_csv(
    source,
    encoding="utf-8-sig",
    keep_default_na=False
)

original_count = len(df)

duplicate_columns = [
    c for c in df.columns
    if c.endswith(".1")
]

for column in duplicate_columns:

    base = column[:-2]

    if base in df.columns:

        if not df[column].equals(df[base]):
            raise RuntimeError(
                f"Conflicting duplicate column: {column}"
            )

df = df.drop(columns=duplicate_columns)

excluded_files = {
    "localization.js",
    "localization-extended.js",
    "research-localization.js",
    "index_backup.cshtml",
    "index_v1.cshtml"
}

mask = df["file"].apply(
    lambda value:
        Path(value.replace("\\", "/")).name.lower()
        in excluded_files
)

excluded = int(mask.sum())

df = df.loc[~mask].copy()

df["normalized_text"] = df["text"].apply(
    lambda value: " ".join(str(value).split())
)

df = df[df["normalized_text"] != ""]

output = AUDIT / "final_translation_plan.csv"

df.to_csv(
    output,
    index=False,
    encoding="utf-8-sig"
)

print("\n=== CLEAN TRANSLATION PLAN ===")
print("Original candidates:", original_count)
print("Duplicate columns removed:", len(duplicate_columns))
print("Infrastructure entries excluded:", excluded)
print("Remaining occurrences:", len(df))
print("Unique texts:", df["normalized_text"].nunique())

print("\n=== IMPLEMENTATION GROUPS ===")

for category, group in df.groupby("category"):

    print(
        f"{category}: "
        f"{len(group)} occurrences | "
        f"{group['normalized_text'].nunique()} unique"
    )

print("\n=== TRANSLATION STATUS ===")

for status, count in df["translation_status"].value_counts().items():
    print(f"{status}: {count}")

print("\n=== SUMMARY ===")
print("Source code: UNCHANGED")
print("Database: UNCHANGED")
print("STATUS: READY FOR IMPLEMENTATION")
