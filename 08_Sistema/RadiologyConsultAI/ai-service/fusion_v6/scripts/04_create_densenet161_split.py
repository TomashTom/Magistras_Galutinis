from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# KELIAI
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEVELOPMENT_CSV = PROJECT_ROOT / "data/splits/densenet161_source_filtered/development_filtered.csv"

SECONDARY_EVAL_CSV = PROJECT_ROOT / "data/splits/densenet161_source_filtered/secondary_filtered.csv"

LOCKED_EXCLUSIONS_CSV = PROJECT_ROOT / "data/splits/locked_test_212/locked_test_212.csv"

OUTPUT_DIR = PROJECT_ROOT / "data/splits/densenet161_new_baseline"

TRAIN_CSV = OUTPUT_DIR / "train.csv"
VAL_CSV = OUTPUT_DIR / "val.csv"
TEST_CSV = OUTPUT_DIR / "test.csv"

SECONDARY_OUTPUT_CSV = (
    OUTPUT_DIR
    / "secondary_evaluation.csv"
)

MANIFEST_CSV = (
    OUTPUT_DIR
    / "split_manifest.csv"
)

SUMMARY_CSV = (
    OUTPUT_DIR
    / "split_summary.csv"
)


# ============================================================
# KONFIGŪRACIJA
# ============================================================

SEED = 20261003

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SEARCH_ITERATIONS = 30000

EXPECTED_DEVELOPMENT_IMAGES = 721
EXPECTED_SECONDARY_IMAGES = 102


# ============================================================
# LOAD
# ============================================================

development = pd.read_csv(
    DEVELOPMENT_CSV,
    keep_default_na=False,
)

secondary = pd.read_csv(
    SECONDARY_EVAL_CSV,
    keep_default_na=False,
)

locked = pd.read_csv(
    LOCKED_EXCLUSIONS_CSV,
    keep_default_na=False,
)


print()
print("=" * 110)
print("DENSENET161 FINAL BASELINE PATIENT-LEVEL SPLIT")
print("=" * 110)

print(
    "Development images:",
    len(development),
)

print(
    "Development patients:",
    development["patient_id"].nunique(),
)

print(
    "Secondary evaluation images:",
    len(secondary),
)

print(
    "Secondary evaluation patients:",
    secondary["patient_id"].nunique(),
)


# ============================================================
# PRADINĖS PATIKROS
# ============================================================

if len(development) != EXPECTED_DEVELOPMENT_IMAGES:
    raise RuntimeError(
        f"Tikėtasi {EXPECTED_DEVELOPMENT_IMAGES} development vaizdų, "
        f"bet rasta {len(development)}."
    )

if len(secondary) != EXPECTED_SECONDARY_IMAGES:
    raise RuntimeError(
        f"Tikėtasi {EXPECTED_SECONDARY_IMAGES} secondary vaizdų, "
        f"bet rasta {len(secondary)}."
    )

if development["sha256"].duplicated().any():
    raise RuntimeError(
        "Development rinkinyje yra SHA256 dublikatų."
    )

if secondary["sha256"].duplicated().any():
    raise RuntimeError(
        "Secondary evaluation rinkinyje yra SHA256 dublikatų."
    )

if (
    development["canonical_source_ref"]
    .str.contains(
        "Mano_darbas",
        case=False,
        regex=False,
    )
    .any()
):
    raise RuntimeError(
        "Development rinkinyje liko seno Mano_darbas nuorodų."
    )

if (
    secondary["canonical_source_ref"]
    .str.contains(
        "Mano_darbas",
        case=False,
        regex=False,
    )
    .any()
):
    raise RuntimeError(
        "Secondary evaluation rinkinyje liko seno Mano_darbas nuorodų."
    )


# ============================================================
# SOURCE SPLIT PATIKRA
# ============================================================

if not (
    development["canonical_source_split"]
    == "train"
).all():

    raise RuntimeError(
        "Development rinkinyje yra ne MURA train įrašų."
    )


if not (
    secondary["canonical_source_split"]
    == "valid"
).all():

    raise RuntimeError(
        "Secondary evaluation rinkinyje yra ne MURA valid įrašų."
    )


# ============================================================
# DEVELOPMENT ↔ SECONDARY LEAKAGE
# ============================================================

development_sha = set(
    development["sha256"]
)

secondary_sha = set(
    secondary["sha256"]
)

development_patients = set(
    development["patient_id"]
)

secondary_patients = set(
    secondary["patient_id"]
)


if development_sha & secondary_sha:
    raise RuntimeError(
        "Development ↔ secondary SHA leakage."
    )


if development_patients & secondary_patients:
    raise RuntimeError(
        "Development ↔ secondary patient leakage."
    )


# ============================================================
# LOCKED HOLDOUT APSAUGA
# ============================================================

locked_sha = set(
    locked["sha256"]
)

all_used_sha = (
    development_sha
    | secondary_sha
)

locked_overlap = (
    all_used_sha
    & locked_sha
)

if locked_overlap:
    raise RuntimeError(
        f"Rasta {len(locked_overlap)} "
        f"locked holdout SHA."
    )


# ============================================================
# PACIENTO LYGMENS LENTELĖ
# ============================================================

patient_rows = []

for patient_id, group in development.groupby(
    "patient_id"
):

    fracture_count = int(
        (
            group["class_label"]
            == "Fracture"
        ).sum()
    )

    negative_count = int(
        (
            group["class_label"]
            == "No fracture"
        ).sum()
    )

    if (
        fracture_count > 0
        and negative_count > 0
    ):
        patient_type = "MIXED"

    elif fracture_count > 0:
        patient_type = "FRACTURE_ONLY"

    elif negative_count > 0:
        patient_type = "NO_FRACTURE_ONLY"

    else:
        raise RuntimeError(
            f"Pacientas {patient_id} "
            f"neturi tinkamos klasės."
        )

    patient_rows.append(
        {
            "patient_id": patient_id,
            "patient_type": patient_type,
            "fracture_images": fracture_count,
            "no_fracture_images": negative_count,
            "total_images": len(group),
        }
    )


patients = pd.DataFrame(
    patient_rows
)


print()
print("PACIENTŲ TIPAI")
print("-" * 110)

print(
    patients["patient_type"]
    .value_counts()
    .to_string()
)


# ============================================================
# MIXED PACIENTAI
#
# Pacientas, turintis ir Fracture, ir No fracture studijų,
# visada paliekamas TRAIN.
# ============================================================

mixed_ids = set(
    patients.loc[
        patients["patient_type"] == "MIXED",
        "patient_id",
    ]
)


print()
print(
    "Mixed patients:",
    sorted(mixed_ids),
)


# ============================================================
# PURE PATIENT GROUPS
# ============================================================

fracture_only_ids = np.array(
    sorted(
        patients.loc[
            patients["patient_type"]
            == "FRACTURE_ONLY",
            "patient_id",
        ].tolist()
    ),
    dtype=object,
)


negative_only_ids = np.array(
    sorted(
        patients.loc[
            patients["patient_type"]
            == "NO_FRACTURE_ONLY",
            "patient_id",
        ].tolist()
    ),
    dtype=object,
)


# ============================================================
# KIEK PACIENTŲ SKIRTI VAL / TEST
# ============================================================

n_f_val = int(
    round(
        len(fracture_only_ids)
        * VAL_RATIO
    )
)

n_f_test = int(
    round(
        len(fracture_only_ids)
        * TEST_RATIO
    )
)

n_n_val = int(
    round(
        len(negative_only_ids)
        * VAL_RATIO
    )
)

n_n_test = int(
    round(
        len(negative_only_ids)
        * TEST_RATIO
    )
)


# ============================================================
# LOOKUP
# ============================================================

lookup = (
    patients
    .set_index("patient_id")
    .to_dict(
        orient="index"
    )
)


# ============================================================
# TARGET IMAGE COUNTS
# ============================================================

total_fracture = int(
    (
        development["class_label"]
        == "Fracture"
    ).sum()
)

total_negative = int(
    (
        development["class_label"]
        == "No fracture"
    ).sum()
)

total_images = len(
    development
)


targets = {
    "train": {
        "fracture":
            total_fracture
            * TRAIN_RATIO,

        "negative":
            total_negative
            * TRAIN_RATIO,

        "total":
            total_images
            * TRAIN_RATIO,
    },

    "val": {
        "fracture":
            total_fracture
            * VAL_RATIO,

        "negative":
            total_negative
            * VAL_RATIO,

        "total":
            total_images
            * VAL_RATIO,
    },

    "test": {
        "fracture":
            total_fracture
            * TEST_RATIO,

        "negative":
            total_negative
            * TEST_RATIO,

        "total":
            total_images
            * TEST_RATIO,
    },
}


# ============================================================
# SPLIT STATISTIKOS FUNKCIJA
# ============================================================

def patient_set_stats(ids):

    fracture = sum(
        lookup[x]["fracture_images"]
        for x in ids
    )

    negative = sum(
        lookup[x]["no_fracture_images"]
        for x in ids
    )

    return {
        "fracture": fracture,
        "negative": negative,
        "total": fracture + negative,
    }


# ============================================================
# RANDOM SEARCH
#
# Atsitiktinai generuojame daug patient-level splitų.
# Pasirenkamas tas, kurio image-level klasės ir dydžiai
# geriausiai atitinka 70/15/15 tikslus.
# ============================================================

rng = np.random.default_rng(
    SEED
)

best_score = None
best_sets = None


for _ in range(
    SEARCH_ITERATIONS
):

    f_perm = rng.permutation(
        fracture_only_ids
    )

    n_perm = rng.permutation(
        negative_only_ids
    )


    f_val = set(
        f_perm[
            :n_f_val
        ]
    )

    f_test = set(
        f_perm[
            n_f_val:
            n_f_val + n_f_test
        ]
    )


    n_val = set(
        n_perm[
            :n_n_val
        ]
    )

    n_test = set(
        n_perm[
            n_n_val:
            n_n_val + n_n_test
        ]
    )


    val_ids = (
        f_val
        | n_val
    )

    test_ids = (
        f_test
        | n_test
    )

    train_ids = (
        development_patients
        - val_ids
        - test_ids
    )


    # Mixed pacientas turi likti TRAIN.
    if not mixed_ids.issubset(
        train_ids
    ):
        continue


    stats = {
        "train":
            patient_set_stats(
                train_ids
            ),

        "val":
            patient_set_stats(
                val_ids
            ),

        "test":
            patient_set_stats(
                test_ids
            ),
    }


    score = 0.0


    # Image-level class ir bendro dydžio paklaida.
    for split_name in [
        "train",
        "val",
        "test",
    ]:

        for metric in [
            "fracture",
            "negative",
            "total",
        ]:

            target = (
                targets[
                    split_name
                ][metric]
            )

            actual = (
                stats[
                    split_name
                ][metric]
            )

            relative_error = (
                abs(
                    actual
                    - target
                )
                / max(
                    target,
                    1,
                )
            )

            # VAL ir TEST balansui suteikiame
            # šiek tiek didesnę svarbą.
            if split_name in {
                "val",
                "test",
            }:
                weight = 1.5
            else:
                weight = 1.0

            score += (
                weight
                * relative_error
            )


    # VAL ir TEST tarpusavyje turėtų būti
    # kuo panašesnio dydžio.
    score += (
        0.5
        * abs(
            stats["val"]["total"]
            - stats["test"]["total"]
        )
        / max(
            targets["val"]["total"],
            1,
        )
    )


    if (
        best_score is None
        or score < best_score
    ):

        best_score = score

        best_sets = {
            "train": train_ids,
            "val": val_ids,
            "test": test_ids,
        }


if best_sets is None:
    raise RuntimeError(
        "Nepavyko sukurti split."
    )


# ============================================================
# PRISKIRIAME SPLIT
# ============================================================

def assign_split(patient_id):

    if patient_id in best_sets["train"]:
        return "train"

    if patient_id in best_sets["val"]:
        return "val"

    if patient_id in best_sets["test"]:
        return "test"

    raise RuntimeError(
        f"Pacientui {patient_id} "
        f"nepriskirtas split."
    )


development = development.copy()

development["split"] = (
    development["patient_id"]
    .apply(
        assign_split
    )
)


train = development[
    development["split"] == "train"
].copy()

val = development[
    development["split"] == "val"
].copy()

test = development[
    development["split"] == "test"
].copy()


# ============================================================
# DATASET ROLE
# ============================================================

train["dataset_role"] = (
    "baseline_training"
)

train["training_eligible"] = True


val["dataset_role"] = (
    "baseline_validation"
)

val["training_eligible"] = False


test["dataset_role"] = (
    "baseline_internal_test"
)

test["training_eligible"] = False


secondary = secondary.copy()

secondary["split"] = (
    "secondary_evaluation"
)

secondary["dataset_role"] = (
    "mura_valid_secondary_evaluation"
)

secondary["training_eligible"] = False

secondary["test_label_origin"] = (
    "Mendeley_exact_match"
)


# ============================================================
# GALUTINĖ PATIENT LEAKAGE PATIKRA
# ============================================================

train_patients = set(
    train["patient_id"]
)

val_patients = set(
    val["patient_id"]
)

test_patients = set(
    test["patient_id"]
)


if train_patients & val_patients:
    raise RuntimeError(
        "TRAIN ↔ VAL patient leakage."
    )

if train_patients & test_patients:
    raise RuntimeError(
        "TRAIN ↔ TEST patient leakage."
    )

if val_patients & test_patients:
    raise RuntimeError(
        "VAL ↔ TEST patient leakage."
    )

if train_patients & secondary_patients:
    raise RuntimeError(
        "TRAIN ↔ SECONDARY patient leakage."
    )

if val_patients & secondary_patients:
    raise RuntimeError(
        "VAL ↔ SECONDARY patient leakage."
    )

if test_patients & secondary_patients:
    raise RuntimeError(
        "TEST ↔ SECONDARY patient leakage."
    )


# ============================================================
# SHA LEAKAGE PATIKRA
# ============================================================

train_sha = set(
    train["sha256"]
)

val_sha = set(
    val["sha256"]
)

test_sha = set(
    test["sha256"]
)


sha_sets = {
    "TRAIN": train_sha,
    "VAL": val_sha,
    "TEST": test_sha,
    "SECONDARY": secondary_sha,
}


names = list(
    sha_sets.keys()
)


for i in range(
    len(names)
):

    for j in range(
        i + 1,
        len(names)
    ):

        a = names[i]
        b = names[j]

        overlap = (
            sha_sets[a]
            & sha_sets[b]
        )

        if overlap:
            raise RuntimeError(
                f"{a} ↔ {b} SHA leakage: "
                f"{len(overlap)}"
            )


# ============================================================
# COVERAGE CHECK
# ============================================================

combined_sha = (
    train_sha
    | val_sha
    | test_sha
)

if combined_sha != development_sha:

    raise RuntimeError(
        "TRAIN+VAL+TEST neatitinka "
        "development SHA rinkinio."
    )


# ============================================================
# SAVE
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


train.to_csv(
    TRAIN_CSV,
    index=False,
    encoding="utf-8-sig",
)

val.to_csv(
    VAL_CSV,
    index=False,
    encoding="utf-8-sig",
)

test.to_csv(
    TEST_CSV,
    index=False,
    encoding="utf-8-sig",
)

secondary.to_csv(
    SECONDARY_OUTPUT_CSV,
    index=False,
    encoding="utf-8-sig",
)


manifest = pd.concat(
    [
        train,
        val,
        test,
    ],
    ignore_index=True,
    sort=False,
)


manifest.to_csv(
    MANIFEST_CSV,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# SUMMARY
# ============================================================

summary_rows = []


for split_name, subset in [
    ("train", train),
    ("val", val),
    ("test", test),
    ("secondary_evaluation", secondary),
]:

    fracture = int(
        (
            subset["class_label"]
            == "Fracture"
        ).sum()
    )

    negative = int(
        (
            subset["class_label"]
            == "No fracture"
        ).sum()
    )

    summary_rows.append(
        {
            "split": split_name,
            "images": len(subset),
            "patients":
                subset["patient_id"]
                .nunique(),
            "fracture": fracture,
            "no_fracture": negative,
            "fracture_percent":
                round(
                    fracture
                    / len(subset)
                    * 100,
                    2,
                ),
        }
    )


summary = pd.DataFrame(
    summary_rows
)


summary.to_csv(
    SUMMARY_CSV,
    index=False,
    encoding="utf-8-sig",
)


# ============================================================
# PRINT RESULT
# ============================================================

print()
print("=" * 110)
print("FINAL SPLIT RESULT")
print("=" * 110)


print(
    summary.to_string(
        index=False
    )
)


print()
print("PATIENT LEAKAGE")
print("-" * 110)

print(
    "TRAIN ∩ VAL:",
    len(
        train_patients
        & val_patients
    ),
)

print(
    "TRAIN ∩ TEST:",
    len(
        train_patients
        & test_patients
    ),
)

print(
    "VAL ∩ TEST:",
    len(
        val_patients
        & test_patients
    ),
)

print(
    "TRAIN ∩ SECONDARY:",
    len(
        train_patients
        & secondary_patients
    ),
)

print(
    "VAL ∩ SECONDARY:",
    len(
        val_patients
        & secondary_patients
    ),
)

print(
    "TEST ∩ SECONDARY:",
    len(
        test_patients
        & secondary_patients
    ),
)


print()
print("SHA LEAKAGE")
print("-" * 110)

for i in range(
    len(names)
):

    for j in range(
        i + 1,
        len(names)
    ):

        a = names[i]
        b = names[j]

        print(
            f"{a} ∩ {b}:",
            len(
                sha_sets[a]
                & sha_sets[b]
            ),
        )


print()
print("MIXED PATIENTS")
print("-" * 110)

for patient_id in sorted(
    mixed_ids
):

    group = development[
        development["patient_id"]
        == patient_id
    ]

    print(
        patient_id,
        "->",
        group["split"].iloc[0],
        "| Fracture:",
        int(
            (
                group["class_label"]
                == "Fracture"
            ).sum()
        ),
        "| No fracture:",
        int(
            (
                group["class_label"]
                == "No fracture"
            ).sum()
        ),
    )


print()
print("SEARCH SCORE")
print("-" * 110)

print(
    f"{best_score:.8f}"
)


print()
print("FILES")
print("-" * 110)

print(TRAIN_CSV)
print(VAL_CSV)
print(TEST_CSV)
print(SECONDARY_OUTPUT_CSV)
print(MANIFEST_CSV)
print(SUMMARY_CSV)


print()
print("=" * 110)
print("FINAL BASELINE SPLIT PASSED")
print("=" * 110)