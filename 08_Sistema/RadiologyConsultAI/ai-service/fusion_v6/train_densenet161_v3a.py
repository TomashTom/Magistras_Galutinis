from pathlib import Path
import sys
import importlib.util

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

ORIGINAL_WRAPPER = EXP / "train_densenet161_v2.py"

RUN_NAME = "densenet161_v3a_lower_lr"

BACKBONE_LR = 5e-6
CLASSIFIER_LR = 5e-5

MODEL_DIR = EXP / "models/densenet161" / RUN_NAME
RESULT_DIR = EXP / "results/classification" / RUN_NAME


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"Nepavyko importuoti: {path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)

    return module


def main():

    print("=" * 80)
    print("DENSENET161 V3-A - MAZESNIS LEARNING RATE")
    print("=" * 80)

    if not ORIGINAL_WRAPPER.is_file():
        raise FileNotFoundError(ORIGINAL_WRAPPER)

    if MODEL_DIR.exists() or RESULT_DIR.exists():
        raise RuntimeError(
            "V3-A rezultatu katalogas jau egzistuoja. "
            "Ankstesniu rezultatu neperrasysime."
        )

    wrapper = load_module(
        "densenet161_v2_wrapper_for_v3a",
        ORIGINAL_WRAPPER,
    )

    # Ta pati duomenu vientisumo ir nepriklausomumo patikra.
    wrapper.check()

    # Ta pati veikianti DenseNet161 mokymo infrastruktura.
    wrapper.configure_original_modules()

    training = wrapper.training_module

    # Keiciame tik naujo eksperimento pavadinima
    # ir du learning rate parametrus.
    training.RUN_NAME = RUN_NAME
    training.PROJECT_ROOT = EXP

    training.BACKBONE_LR = BACKBONE_LR
    training.CLASSIFIER_LR = CLASSIFIER_LR

    print("\n" + "=" * 80)
    print("V3-A MOKYMO KONFIGURACIJA")
    print("=" * 80)

    print("TRAIN:", wrapper.TRAIN)
    print("VALID:", wrapper.VAL)

    print("RUN_NAME:", RUN_NAME)

    print("Backbone LR:", training.BACKBONE_LR)
    print("Classifier LR:", training.CLASSIFIER_LR)

    print("Batch:", training.BATCH_SIZE)
    print("Epochs:", 40)
    print("Patience:", training.EARLY_STOPPING_PATIENCE)
    print("Weight decay:", training.WEIGHT_DECAY)

    print("Modelio katalogas:", MODEL_DIR)
    print("Rezultatu katalogas:", RESULT_DIR)

    # Patikriname, kad tikrai naudojamos numatytos reiksmes.
    assert training.BACKBONE_LR == 5e-6
    assert training.CLASSIFIER_LR == 5e-5

    assert training.TRAIN_CSV == wrapper.TRAIN
    assert training.VAL_CSV == wrapper.VAL

    assert training.PROJECT_ROOT == EXP
    assert training.RUN_NAME == RUN_NAME

    # Originalus mokymo skriptas priima --epochs.
    sys.argv = [
        sys.argv[0],
        "--epochs",
        "40",
    ]

    print("\n" + "=" * 80)
    print("PRADEDAMAS DENSENET161 V3-A MOKYMAS")
    print("=" * 80)

    training.main()

    print("\n" + "=" * 80)
    print("DENSENET161 V3-A MOKYMAS BAIGTAS")
    print("=" * 80)

    print("Modelio katalogas:", MODEL_DIR)
    print("Rezultatu katalogas:", RESULT_DIR)

    print("\nTEST-212 nepanaudotas.")
    print("DenseNet161 V2 nepakeistas.")
    print("Originalus mokymo kodas nepakeistas.")


if __name__ == "__main__":
    main()
