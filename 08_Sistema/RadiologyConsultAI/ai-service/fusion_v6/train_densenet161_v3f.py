from pathlib import Path
import csv
import json
import sys
import importlib.util
import inspect
import hashlib

import numpy as np
import torch

from torch.utils.data import DataLoader, WeightedRandomSampler


ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

WRAPPER = EXP / "train_densenet161_v2.py"

TRAIN_CSV = EXP / "data/splits/densenet161_v2_final/train.csv"

YOLO_CSV = EXP / "data/detection_dataset_v1/split_manifest.csv"

RUN_NAME = "densenet161_v3f_weighted_sampling"

MODEL_DIR = EXP / "models/densenet161" / RUN_NAME
RESULT_DIR = EXP / "results/classification" / RUN_NAME

PROXIMAL_WEIGHT = 2.0
SHAFT_WEIGHT = 2.0

TRUSTED_METHODS = {
    "V3_MANUAL",
    "MENDELEY_METADATA",
}

SEED = 20261003


def import_file(name, path):

    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Nepavyko importuoti: {path}")

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module
    spec.loader.exec_module(module)

    return module


def load_csv(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    with path.open(
        encoding="utf-8-sig",
        newline=""
    ) as f:
        return list(csv.DictReader(f))


def norm(value):
    return str(value or "").strip().lower()


def normalize_path(value):
    return str(Path(str(value))).replace("\\", "/").lower()


def prepare_weights():

    train = load_csv(TRAIN_CSV)
    yolo = load_csv(YOLO_CSV)

    if len(train) != 4088:
        raise RuntimeError("TRAIN dydis neatitinka")

    yolo_by_sha = {}

    for row in yolo:

        sha = norm(row["sha256"])

        if sha in yolo_by_sha:
            raise RuntimeError(
                "YOLO manifeste pasikartojantis SHA256"
            )

        yolo_by_sha[sha] = row

    weights = []
    audit = []

    for row in train:

        sha = norm(row["sha256"])
        class_id = int(row["class_id"])

        yolo_row = yolo_by_sha.get(sha)

        zone = ""
        method = ""

        if yolo_row is not None:

            if norm(yolo_row["split"]) != "train":
                raise RuntimeError(
                    f"TRAIN/VAL neatitikimas: {sha}"
                )

            zone = str(yolo_row["zone"]).strip()
            method = str(
                yolo_row["zone_method"]
            ).strip()

        weight = 1.0

        if class_id == 1 and method in TRUSTED_METHODS:

            if zone == "Proximal":
                weight = PROXIMAL_WEIGHT

            elif zone == "Shaft":
                weight = SHAFT_WEIGHT

        weights.append(weight)

        audit.append({
            "sha256": sha,
            "class_id": class_id,
            "zone": zone,
            "zone_method": method,
            "weight_before_normalization": weight,
            "canonical_source_ref": row["canonical_source_ref"],
        })

    weights = np.asarray(weights, dtype=np.float64)

    labels = np.asarray(
        [x["class_id"] for x in audit],
        dtype=int
    )

    positives = labels == 1
    negatives = labels == 0

    if positives.sum() != 2048 or negatives.sum() != 2040:
        raise RuntimeError("Netiketas TRAIN klasiu balansas")

    # Teigiamu vaizdu svoriu vidurkis = 1.
    # Taip nepadidiname bendros Fracture klases dalies.
    positive_mean = weights[positives].mean()

    weights[positives] /= positive_mean

    for record, weight in zip(audit, weights):
        record["final_weight"] = float(weight)

    expected_positive_fraction = (
        weights[positives].sum() / weights.sum()
    )

    print("\n" + "=" * 85)
    print("V3-F SVORIU SUVESTINE")
    print("=" * 85)

    print("TRAIN:", len(train))

    print(
        "Proximal su papildomu svoriu:",
        sum(
            r["zone"] == "Proximal"
            and r["zone_method"] in TRUSTED_METHODS
            and r["class_id"] == 1
            for r in audit
        )
    )

    print(
        "Shaft su papildomu svoriu:",
        sum(
            r["zone"] == "Shaft"
            and r["zone_method"] in TRUSTED_METHODS
            and r["class_id"] == 1
            for r in audit
        )
    )

    print(
        "Tiketina Fracture dalis:",
        round(expected_positive_fraction, 6)
    )

    if not 0.49 <= expected_positive_fraction <= 0.51:
        raise RuntimeError(
            "Netiketas klasiu balanso pokytis"
        )

    return weights, audit


def extract_dataset_identity(dataset_obj):

    """
    Randame duomenu rinkinio metaduomenis,
    kad patikrintume ar eiluciu tvarka atitinka CSV.

    Nespejame ir nepasikliaujame vien ilgiu.
    """

    expected_length = len(dataset_obj)

    candidate_names = (
        "records",
        "samples",
        "rows",
        "data",
        "df",
        "dataframe",
    )

    for name in candidate_names:

        if not hasattr(dataset_obj, name):
            continue

        value = getattr(dataset_obj, name)

        if len(value) != expected_length:
            continue

        if hasattr(value, "to_dict"):
            try:
                value = value.to_dict("records")
            except Exception:
                continue

        if not isinstance(value, (list, tuple)):
            continue

        if not value:
            continue

        if isinstance(value[0], dict):
            return value, name

    return None, None


def verify_dataset_order(dataset_obj, audit):

    if len(dataset_obj) != len(audit):
        raise RuntimeError(
            "Dataset ir TRAIN manifesto dydziai nesutampa"
        )

    records, attribute = extract_dataset_identity(
        dataset_obj
    )

    if records is None:
        raise RuntimeError(
            "Nepavyko patvirtinti Dataset eiluciu tvarkos.\n"
            "Saugumo sumetimais V3-F mokymas nestartuoja.\n"
            "Reikes patikrinti Dataset klases struktura."
        )

    for i, record in enumerate(records):

        if "sha256" in record:

            if norm(record["sha256"]) != audit[i]["sha256"]:
                raise RuntimeError(
                    f"Dataset SHA256 tvarkos neatitikimas: {i}"
                )

        elif "canonical_source_ref" in record:

            actual = normalize_path(
                record["canonical_source_ref"]
            )

            expected = normalize_path(
                audit[i]["canonical_source_ref"]
            )

            if actual != expected:
                raise RuntimeError(
                    f"Dataset keliu tvarkos neatitikimas: {i}"
                )

        else:
            raise RuntimeError(
                "Dataset metaduomenyse nerasta SHA256 "
                "ar canonical_source_ref. "
                "Negalima saugiai taikyti svoriu."
            )

    print(
        "Dataset eiluciu tvarka patvirtinta:",
        attribute,
        len(records),
    )


def main():

    print("=" * 85)
    print("DENSENET161 V3-F - WEIGHTED SAMPLING")
    print("=" * 85)

    if MODEL_DIR.exists() or RESULT_DIR.exists():
        raise RuntimeError(
            "V3-F katalogas jau egzistuoja. "
            "Ankstesniu rezultatu neperrasysime."
        )

    weights, audit = prepare_weights()

    wrapper = import_file(
        "densenet_v2_wrapper_for_v3f",
        WRAPPER
    )

    wrapper.check()
    wrapper.configure_original_modules()

    training = wrapper.training_module
    dataset_module = wrapper.dataset_module

    training.RUN_NAME = RUN_NAME
    training.PROJECT_ROOT = EXP

    # V2 metodikos parametrai.
    training.BATCH_SIZE = 8

    training.BACKBONE_LR = 1e-5
    training.CLASSIFIER_LR = 1e-4

    training.WEIGHT_DECAY = 1e-4

    training.IMAGE_SIZE = 320
    dataset_module.IMAGE_SIZE = 320

    original_create = (
        dataset_module.create_dataloaders
    )

    class AuditedSampler(WeightedRandomSampler):

        def __init__(self, weights, num_samples, generator, records):

            super().__init__(
                weights=weights,
                num_samples=num_samples,
                replacement=True,
                generator=generator,
            )

            self.audit_records = records
            self.epoch_number = 0

        def __iter__(self):

            indices = list(super().__iter__())

            self.epoch_number += 1

            labels = np.array([
                self.audit_records[i]["class_id"]
                for i in indices
            ])

            proximal = sum(
                self.audit_records[i]["zone"] == "Proximal"
                and self.audit_records[i]["zone_method"] in TRUSTED_METHODS
                for i in indices
            )

            shaft = sum(
                self.audit_records[i]["zone"] == "Shaft"
                and self.audit_records[i]["zone_method"] in TRUSTED_METHODS
                for i in indices
            )

            print(
                f"\nV3-F sampler epoch {self.epoch_number}: "
                f"Fracture={int((labels == 1).sum())}, "
                f"No fracture={int((labels == 0).sum())}, "
                f"Trusted proximal draws={proximal}, "
                f"Trusted shaft draws={shaft}"
            )

            return iter(indices)

    def create_dataloaders_v3f(*args, **kwargs):

        datasets, loaders = original_create(
            *args,
            **kwargs
        )

        train_dataset = datasets["train"]
        old_loader = loaders["train"]

        verify_dataset_order(
            train_dataset,
            audit
        )

        generator = torch.Generator()
        generator.manual_seed(SEED)

        sampler = AuditedSampler(
            weights=torch.as_tensor(
                weights,
                dtype=torch.double,
            ),
            num_samples=len(train_dataset),
            generator=generator,
            records=audit,
        )

        new_loader = DataLoader(
            train_dataset,
            batch_size=old_loader.batch_size,
            sampler=sampler,
            shuffle=False,
            num_workers=old_loader.num_workers,
            pin_memory=old_loader.pin_memory,
            collate_fn=old_loader.collate_fn,
            worker_init_fn=old_loader.worker_init_fn,
            drop_last=False,
            persistent_workers=old_loader.persistent_workers,
        )

        loaders["train"] = new_loader

        return datasets, loaders

    dataset_module.create_dataloaders = (
        create_dataloaders_v3f
    )

    # Originalus train modulis gali tureti
    # atskirai importuota funkcijos nuoroda.
    training.create_dataloaders = (
        create_dataloaders_v3f
    )

    print("\nTRAIN sampler: WeightedRandomSampler")
    print("VALID sampler: nepakeistas")
    print("Image size:", training.IMAGE_SIZE)
    print("Batch size:", training.BATCH_SIZE)
    print("Backbone LR:", training.BACKBONE_LR)
    print("Classifier LR:", training.CLASSIFIER_LR)
    print("Weight decay:", training.WEIGHT_DECAY)

    sys.argv = [
        sys.argv[0],
        "--epochs",
        "40"
    ]

    print("\nPRADEDAMAS V3-F MOKYMAS")

    training.main()

    print("\nV3-F MOKYMAS BAIGTAS")
    print("Modelio katalogas:", MODEL_DIR)
    print("Rezultatu katalogas:", RESULT_DIR)

    print("TEST-212 nepanaudotas.")
    print("Ankstesni modeliai nepakeisti.")


if __name__ == "__main__":
    main()
