from pathlib import Path
import argparse
import importlib.util
import sys

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")

EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

WRAPPER = EXP / "train_densenet161_v2.py"

EXPERIMENTS = {

    "v3b": {
        "run_name": "densenet161_v3b_384",
        "image_size": 384,
        "batch_size": 4,
        "backbone_lr": 1e-5,
        "classifier_lr": 1e-4,
        "weight_decay": 1e-4,
    },

    "v3c": {
        "run_name": "densenet161_v3c_weight_decay",
        "image_size": 320,
        "batch_size": 8,
        "backbone_lr": 1e-5,
        "classifier_lr": 1e-4,
        "weight_decay": 1e-3,
    },

    "v3d": {
        "run_name": "densenet161_v3d_higher_lr",
        "image_size": 320,
        "batch_size": 8,
        "backbone_lr": 2e-5,
        "classifier_lr": 2e-4,
        "weight_decay": 1e-4,
    },
}


def import_file(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Nepavyko importuoti: {path}"
        )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--variant",
        choices=list(EXPERIMENTS),
        required=True
    )

    args = parser.parse_args()

    config = EXPERIMENTS[args.variant]

    run_name = config["run_name"]

    model_dir = (
        EXP / "models/densenet161" / run_name
    )

    result_dir = (
        EXP / "results/classification" / run_name
    )

    print("=" * 85)
    print("DENSENET161 TOBULINIMO EKSPERIMENTAS")
    print("=" * 85)

    print("Variantas:", args.variant)
    print("Run name:", run_name)

    if not WRAPPER.is_file():
        raise FileNotFoundError(WRAPPER)

    if model_dir.exists() or result_dir.exists():
        raise RuntimeError(
            "Eksperimento katalogas jau egzistuoja. "
            "Ankstesniu rezultatu neperrasysime."
        )

    wrapper = import_file(
        "densenet_v2_wrapper",
        WRAPPER
    )

    # Pakartojame visas V2 duomenu patikras.
    wrapper.check()

    # Prijungiame originalia mokymo metodika.
    wrapper.configure_original_modules()

    training = wrapper.training_module
    dataset = wrapper.dataset_module

    # Naujas eksperimento katalogas.
    training.RUN_NAME = run_name
    training.PROJECT_ROOT = EXP

    # Mokymo parametrai.
    training.BATCH_SIZE = config["batch_size"]

    training.BACKBONE_LR = config["backbone_lr"]
    training.CLASSIFIER_LR = config["classifier_lr"]

    training.WEIGHT_DECAY = config["weight_decay"]

    # Svarbu pakeisti abu IMAGE_SIZE:
    # ir Dataset transformacijose,
    # ir originaliame mokymo modulyje.
    dataset.IMAGE_SIZE = config["image_size"]
    training.IMAGE_SIZE = config["image_size"]

    # Apsaugos nuo netycinio duomenu pakeitimo.
    assert training.TRAIN_CSV == wrapper.TRAIN
    assert training.VAL_CSV == wrapper.VAL

    assert training.PROJECT_ROOT == EXP
    assert training.RUN_NAME == run_name

    assert dataset.IMAGE_SIZE == config["image_size"]
    assert training.IMAGE_SIZE == config["image_size"]

    assert training.BATCH_SIZE == config["batch_size"]

    print("\n" + "=" * 85)
    print("GALUTINE MOKYMO KONFIGURACIJA")
    print("=" * 85)

    print("TRAIN:", wrapper.TRAIN)
    print("VALID:", wrapper.VAL)

    print("Image size:", training.IMAGE_SIZE)
    print("Batch size:", training.BATCH_SIZE)

    print("Backbone LR:", training.BACKBONE_LR)
    print("Classifier LR:", training.CLASSIFIER_LR)

    print("Weight decay:", training.WEIGHT_DECAY)

    print("Epochs:", 40)
    print("Patience:", training.EARLY_STOPPING_PATIENCE)

    print("\nModelio katalogas:")
    print(model_dir)

    print("\nRezultatu katalogas:")
    print(result_dir)

    print("\nTEST-212 mokymui nenaudojamas.")
    print("V2 ir V3-A modeliai nebus keiciami.")

    # Originalus train_densenet161.py priima --epochs.
    sys.argv = [
        sys.argv[0],
        "--epochs",
        "40"
    ]

    print("\n" + "=" * 85)
    print("PRADEDAMAS MOKYMAS")
    print("=" * 85)

    training.main()

    print("\n" + "=" * 85)
    print("EKSPERIMENTAS BAIGTAS")
    print("=" * 85)

    print("Variantas:", args.variant)
    print("Modelio katalogas:", model_dir)
    print("Rezultatu katalogas:", result_dir)

    print("\nOriginalus projektas nepakeistas.")
    print("TEST-212 nepanaudotas.")


if __name__ == "__main__":
    main()
