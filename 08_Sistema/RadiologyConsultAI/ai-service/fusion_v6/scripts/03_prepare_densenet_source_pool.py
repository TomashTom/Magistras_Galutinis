from pathlib import Path
import pandas as pd
import json
import re


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parent

assert ROOT.name == "Magistras_v2"
assert EXP.name == "Magistras_Naujas_Nepriklausomas_Tyrimas"


# =====================================================
# ORIGINALUS DUOMENU SALTINIAI
# =====================================================

DEVELOPMENT = ROOT / (
    "reports/tables/"
    "densenet_humerus_train_candidates.csv"
)

SECONDARY = ROOT / (
    "reports/tables/"
    "densenet_humerus_mura_valid_evaluation.csv"
)

LOCKED = EXP / (
    "data/splits/locked_test_212/"
    "locked_test_212.csv"
)


# =====================================================
# NAUJO TYRIMO REZULTATAI
# =====================================================

OUT = EXP / "data/splits/densenet161_source_filtered"

DEV_OUT = OUT / "development_filtered.csv"
SEC_OUT = OUT / "secondary_filtered.csv"
SUMMARY_OUT = OUT / "source_filter_summary.json"


def read(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def clean(value):
    return str(value).strip().lower()


def get_mura_patients(row):

    found = set()

    for field in (
        "canonical_source_ref",
        "all_source_refs",
        "source_ref",
    ):

        value = str(row.get(field, ""))
        value = value.replace("\\", "/")

        matches = re.findall(
            r"MURA-v1\.1/(?:train|valid)/"
            r"XR_[A-Z_]+/(patient\d+)",
            value,
            re.I
        )

        found.update(
            p.lower() for p in matches
        )

    # Originaliuose DenseNet saltiniuose
    # patient_id yra MURA paciento identifikatorius.

    patient = clean(row.get("patient_id", ""))

    if re.fullmatch(r"patient\d+", patient):
        found.add(patient)

    return found


print("\n=== DENSENET161 NAUJAS TYRIMAS ===")


# =====================================================
# 1. REZERVUOTAS TESTAS
# =====================================================

locked = read(LOCKED)

assert len(locked) == 212
assert locked["sha256"].nunique() == 212

locked_sha = set(
    locked["sha256"].map(clean)
)

locked_patients = set()

for value in locked["mura_patient_id"]:

    for patient in str(value).split(";"):

        patient = clean(patient)

        if re.fullmatch(r"patient\d+", patient):
            locked_patients.add(patient)

print("\n=== 1. REZERVUOTAS TESTAS ===")

print("Vaizdai:", len(locked_sha))
print("MURA pacientai:", len(locked_patients))


# =====================================================
# 2. ORIGINALUS SALTINIAI
# =====================================================

development = read(DEVELOPMENT)
secondary = read(SECONDARY)

assert len(development) == 905
assert len(secondary) == 108

required = {
    "sha256",
    "patient_id",
    "class_id",
    "canonical_source_split",
    "canonical_source_ref",
}

for name, df in (
    ("Development", development),
    ("Secondary", secondary),
):

    missing = required - set(df.columns)

    if missing:
        raise RuntimeError(
            f"{name}: truksta stulpeliu {sorted(missing)}"
        )

    if df["sha256"].map(clean).duplicated().any():
        raise RuntimeError(
            f"{name}: pasikartojantys SHA256"
        )

if not development["canonical_source_split"].map(
    clean
).eq("train").all():
    raise RuntimeError(
        "Development turi ne MURA train irasu."
    )

if not secondary["canonical_source_split"].map(
    clean
).eq("valid").all():
    raise RuntimeError(
        "Secondary turi ne MURA valid irasu."
    )

print("\n=== 2. ORIGINALUS DUOMENYS ===")

print("Development:", len(development))
print("Secondary:", len(secondary))


# =====================================================
# 3. FILTRAVIMAS
# =====================================================

def filter_source(df, name):

    keep = []

    blocked_sha = 0
    blocked_patient = 0
    blocked_total = 0

    for _, row in df.iterrows():

        sha_match = (
            clean(row["sha256"])
            in locked_sha
        )

        patient_match = bool(
            get_mura_patients(row)
            & locked_patients
        )

        if sha_match:
            blocked_sha += 1

        if patient_match:
            blocked_patient += 1

        blocked = sha_match or patient_match

        if blocked:
            blocked_total += 1

        keep.append(not blocked)

    filtered = df.loc[keep].copy()

    print(f"\n=== {name} ===")

    print("Pries filtravima:", len(df))
    print("SHA sutapimai:", blocked_sha)
    print("Pacientu sutapimai:", blocked_patient)
    print("Pasalinta is viso:", blocked_total)
    print("Liko:", len(filtered))

    print("\nKlasiu pasiskirstymas:")

    print(
        filtered["class_id"]
        .value_counts(dropna=False)
        .to_string()
    )

    print(
        "\nUnikalus pacientai:",
        filtered["patient_id"].nunique()
    )

    return filtered, {
        "before": len(df),
        "blocked_sha": blocked_sha,
        "blocked_patient": blocked_patient,
        "blocked_total": blocked_total,
        "after": len(filtered),
        "class_counts": (
            filtered["class_id"]
            .value_counts()
            .to_dict()
        ),
    }


dev_filtered, dev_summary = filter_source(
    development,
    "DEVELOPMENT"
)

sec_filtered, sec_summary = filter_source(
    secondary,
    "SECONDARY"
)


# =====================================================
# 4. GALUTINES PATIKROS
# =====================================================

for name, df in (
    ("Development", dev_filtered),
    ("Secondary", sec_filtered),
):

    for _, row in df.iterrows():

        if clean(row["sha256"]) in locked_sha:
            raise RuntimeError(
                f"{name}: test SHA sutapimas"
            )

        if get_mura_patients(row) & locked_patients:
            raise RuntimeError(
                f"{name}: test paciento sutapimas"
            )


dev_sha = set(
    dev_filtered["sha256"].map(clean)
)

sec_sha = set(
    sec_filtered["sha256"].map(clean)
)

dev_patients = set()

for _, row in dev_filtered.iterrows():
    dev_patients.update(get_mura_patients(row))

sec_patients = set()

for _, row in sec_filtered.iterrows():
    sec_patients.update(get_mura_patients(row))


if dev_sha & sec_sha:
    raise RuntimeError(
        "Development ir Secondary SHA sutapimas."
    )

if dev_patients & sec_patients:
    raise RuntimeError(
        "Development ir Secondary pacientu sutapimas."
    )


print("\n=== 3. NEPRIKLAUSOMUMO PATIKROS ===")

print("Development ir Test SHA sutapimai: 0")
print("Secondary ir Test SHA sutapimai: 0")

print("Development ir Test MURA pacientu sutapimai: 0")
print("Secondary ir Test MURA pacientu sutapimai: 0")

print("Development ir Secondary SHA sutapimai: 0")
print("Development ir Secondary pacientu sutapimai: 0")


# =====================================================
# 5. ISSAUGOJIMAS
# =====================================================

for path in (
    DEV_OUT,
    SEC_OUT,
    SUMMARY_OUT
):
    if path.exists():
        raise FileExistsError(
            f"Failas jau egzistuoja: {path}"
        )

OUT.mkdir(
    parents=True,
    exist_ok=True
)

dev_filtered.to_csv(
    DEV_OUT,
    index=False,
    encoding="utf-8-sig"
)

sec_filtered.to_csv(
    SEC_OUT,
    index=False,
    encoding="utf-8-sig"
)


summary = {
    "experiment": "Magistras_Naujas_Nepriklausomas_Tyrimas",
    "original_development": 905,
    "original_secondary": 108,
    "development": dev_summary,
    "secondary": sec_summary,
    "original_split_seed": 20261003,
    "original_split_ratios": {
        "train": 0.70,
        "val": 0.15,
        "test": 0.15,
    },
    "original_search_iterations": 30000,
    "locked_test_size": 212,
    "training_started": False,
    "status": "FILTERED_SOURCE_POOL_PENDING_SPLIT",
}

SUMMARY_OUT.write_text(
    json.dumps(
        summary,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)


print("\n=== 4. ISSAUGOTI FAILAI ===")

print(DEV_OUT)
print(SEC_OUT)
print(SUMMARY_OUT)

print("\n=== BAIGTA ===")

print("Originalus duomenu saltiniai nepakeisti.")
print("Pagrindinio projekto failai nepakeisti.")
print("TRAIN / VALID / TEST dar neperskirstyti.")
print("Modeliai dar nemokyti.")
