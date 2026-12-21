from pathlib import Path
import argparse
import csv
import hashlib
import sys

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

SPLIT = EXP / "data/splits/densenet161_v2_final"

TRAIN = SPLIT / "train.csv"
VAL = SPLIT / "val.csv"
TEST = SPLIT / "test.csv"
SECONDARY = SPLIT / "secondary_evaluation.csv"

LOCKED_TEST = EXP / (
    "data/splits/locked_test_212/locked_test_212.csv"
)

YOLO = EXP / (
    "data/detection_dataset_v1/split_manifest.csv"
)

RUN_NAME = "densenet161_v2_independent"

sys.path.insert(0, str(ROOT))

import src.data.densenet_dataset as dataset_module
import src.training.train_densenet161 as training_module


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm(value):
    return str(value or "").strip().lower()


def check():

    print("=" * 70)
    print("DENSENET161 V2 - NEPRIKLAUSOMO EKSPERIMENTO PATIKRA")
    print("=" * 70)

    train = load(TRAIN)
    val = load(VAL)
    test = load(LOCKED_TEST)
    yolo = load(YOLO)

    train_sha = {norm(r["sha256"]) for r in train}
    val_sha = {norm(r["sha256"]) for r in val}
    test_sha = {norm(r["sha256"]) for r in test}

    yolo_val = {
        norm(r["sha256"])
        for r in yolo
        if norm(r["split"]) == "val"
    }

    assert len(train) == 4088
    assert len(val) == 700

    assert len(train_sha) == 4088
    assert len(val_sha) == 700

    assert not (train_sha & val_sha)
    assert not (train_sha & test_sha)
    assert not (val_sha & test_sha)

    assert val_sha == yolo_val

    for r in train + val:
        path = Path(r["canonical_source_ref"])

        if not path.is_file():
            raise FileNotFoundError(path)

    for path in [TEST, SECONDARY]:
        rows = load(path)

        if rows:
            raise RuntimeError(
                "Techninis TEST arba SECONDARY manifestas "
                "neturi buti uzpildytas: " + str(path)
            )

    print("\nTRAIN:", len(train))
    print("VAL:", len(val))
    print("TEST-212:", len(test))

    print("\nTRAIN / VAL / TEST SHA konfliktai: 0")
    print("DenseNet VAL = YOLO VAL: TAIP")
    print("Fiziniai failai: OK")

    print("\nOriginali DenseNet161 metodika:")
    print("Image size:", dataset_module.IMAGE_SIZE)
    print("Batch:", training_module.BATCH_SIZE)
    print("Epochs:", training_module.MAX_EPOCHS)
    print("Patience:", training_module.EARLY_STOPPING_PATIENCE)
    print("Backbone LR:", training_module.BACKBONE_LR)
    print("Classifier LR:", training_module.CLASSIFIER_LR)

    print("\nTEST-212 nebus naudojamas mokymo metu.")

    print("\nPATIKRA SEK MINGA")


def configure_original_modules():

    # Originalaus Dataset modulio TRAIN/VAL keliai.
    dataset_module.SPLIT_DIR = SPLIT

    dataset_module.SPLIT_FILES = {
        "train": TRAIN,
        "val": VAL,
        "test": TEST,
        "secondary_evaluation": SECONDARY
    }

    # Originalaus mokymo modulio keliai.
    training_module.SPLIT_DIR = SPLIT
    training_module.TRAIN_CSV = TRAIN
    training_module.VAL_CSV = VAL
    training_module.TEST_CSV = TEST
    training_module.SECONDARY_CSV = SECONDARY

    # Keiciame tik rezultatu saugojimo vieta.
    training_module.PROJECT_ROOT = EXP

    training_module.RUN_NAME = RUN_NAME


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--train",
        action="store_true"
    )

    args = parser.parse_args()

    check()

    if not args.train:
        print("\nMokymas dar nepradetas.")
        return

    configure_original_modules()

    model_dir = (
        EXP / "models/densenet161" / RUN_NAME
    )

    result_dir = (
        EXP / "results/classification" / RUN_NAME
    )

    if model_dir.exists() or result_dir.exists():
        raise RuntimeError(
            "Rezultatu katalogas jau egzistuoja. "
            "Nenorime perrasyti ankstesnio mokymo."
        )

    print("\n" + "=" * 70)
    print("PRADEDAMAS DENSENET161 V2 MOKYMAS")
    print("=" * 70)

    # Originalaus main() argparse gauna tik
    # originaliam kodui suprantamus argumentus.
    sys.argv = [
        sys.argv[0],
        "--epochs",
        "40"
    ]

    training_module.main()


if __name__ == "__main__":
    main()



