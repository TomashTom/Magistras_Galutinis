from pathlib import Path
import sys
import importlib.util

from torchvision import transforms


ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")

EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

WRAPPER = EXP / "train_densenet161_v2.py"

RUN_NAME = "densenet161_v3e_augmentations"

MODEL_DIR = EXP / "models/densenet161" / RUN_NAME

RESULT_DIR = EXP / "results/classification" / RUN_NAME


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

    print("=" * 85)
    print("DENSENET161 V3-E")
    print("PAPILDOMOS TRAIN AUGMENTACIJOS")
    print("=" * 85)

    if not WRAPPER.is_file():
        raise FileNotFoundError(WRAPPER)

    if MODEL_DIR.exists() or RESULT_DIR.exists():
        raise RuntimeError(
            "V3-E rezultatu katalogas jau egzistuoja. "
            "Ankstesniu rezultatu neperrasysime."
        )

    wrapper = import_file(
        "densenet_v2_wrapper_for_v3e",
        WRAPPER
    )

    # Tos pacios V2 duomenu patikros.
    wrapper.check()

    wrapper.configure_original_modules()

    training = wrapper.training_module

    dataset = wrapper.dataset_module

    # Originali V2 konfiguracija.
    training.RUN_NAME = RUN_NAME
    training.PROJECT_ROOT = EXP

    training.BATCH_SIZE = 8

    training.BACKBONE_LR = 1e-5
    training.CLASSIFIER_LR = 1e-4

    training.WEIGHT_DECAY = 1e-4

    dataset.IMAGE_SIZE = 320
    training.IMAGE_SIZE = 320

    # Issaugome originalia TRAIN transformacija.
    original_get_train_transform = (
        dataset.get_train_transform
    )

    def get_train_transform_v3e():

        original = original_get_train_transform()

        operations = list(original.transforms)

        # Patikriname originalios metodikos struktura.
        if len(operations) != 5:
            raise RuntimeError(
                "Pasikeite originaliu TRAIN "
                "transformaciju skaicius."
            )

        if not isinstance(
            operations[0],
            transforms.RandomHorizontalFlip
        ):
            raise RuntimeError(
                "Netiketa pirma TRAIN transformacija."
            )

        if not isinstance(
            operations[1],
            transforms.RandomRotation
        ):
            raise RuntimeError(
                "Netiketa antra TRAIN transformacija."
            )

        # Pridedame tik viena papildoma operacija
        # pries ResizeWithPadding.
        operations.insert(
            2,
            transforms.RandomApply(
                [
                    transforms.ColorJitter(
                        brightness=0.10,
                        contrast=0.15
                    )
                ],
                p=0.5
            )
        )

        return transforms.Compose(operations)

    # Pakeiciame TRAIN transformacijos funkcija
    # abiejuose importuotuose moduliuose.
    dataset.get_train_transform = (
        get_train_transform_v3e
    )

    training.get_train_transform = (
        get_train_transform_v3e
    )

    # VALID transformaciju nelieciame.
    train_transform = dataset.get_train_transform()

    val_transform = dataset.get_eval_transform()

    print("\n" + "=" * 85)
    print("TRAIN TRANSFORMACIJOS")
    print("=" * 85)

    print(train_transform)

    print("\nVALID TRANSFORMACIJOS")
    print(val_transform)

    if len(train_transform.transforms) != 6:
        raise RuntimeError(
            "V3-E TRAIN transformacijos nepritaikytos."
        )

    # Patikriname, kad VALID neturi augmentaciju.
    if any(
        isinstance(
            operation,
            (
                transforms.ColorJitter,
                transforms.RandomApply,
                transforms.RandomRotation,
                transforms.RandomHorizontalFlip,
            )
        )
        for operation in val_transform.transforms
    ):
        raise RuntimeError(
            "VALID transformacijose aptiktos augmentacijos."
        )

    assert training.TRAIN_CSV == wrapper.TRAIN
    assert training.VAL_CSV == wrapper.VAL

    assert training.RUN_NAME == RUN_NAME
    assert training.PROJECT_ROOT == EXP

    print("\n" + "=" * 85)
    print("V3-E MOKYMO KONFIGURACIJA")
    print("=" * 85)

    print("TRAIN:", wrapper.TRAIN)
    print("VALID:", wrapper.VAL)

    print("Image size:", training.IMAGE_SIZE)
    print("Batch size:", training.BATCH_SIZE)

    print("Backbone LR:", training.BACKBONE_LR)
    print("Classifier LR:", training.CLASSIFIER_LR)

    print("Weight decay:", training.WEIGHT_DECAY)

    print("Brightness: 0.10")
    print("Contrast: 0.15")
    print("Augmentation probability: 0.5")

    print("\nModelio katalogas:", MODEL_DIR)
    print("Rezultatu katalogas:", RESULT_DIR)

    # Originalus train_densenet161.py priima --epochs.
    sys.argv = [
        sys.argv[0],
        "--epochs",
        "40"
    ]

    print("\n" + "=" * 85)
    print("PRADEDAMAS V3-E MOKYMAS")
    print("=" * 85)

    training.main()

    print("\n" + "=" * 85)
    print("V3-E MOKYMAS BAIGTAS")
    print("=" * 85)

    print("Modelio katalogas:", MODEL_DIR)
    print("Rezultatu katalogas:", RESULT_DIR)

    print("TEST-212 nepanaudotas.")
    print("Ankstesni modeliai nepakeisti.")


if __name__ == "__main__":
    main()
