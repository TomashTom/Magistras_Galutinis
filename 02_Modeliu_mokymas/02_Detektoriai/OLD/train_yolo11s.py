from pathlib import Path
import multiprocessing

import torch
from ultralytics import YOLO


# ============================================================
# PROJEKTO NUSTATYMAI
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_YAML = (
    ROOT
    / "data"
    / "derived"
    / "fracture_yolo_v3"
    / "data.yaml"
)

MODEL_WEIGHTS = ROOT / "yolo11s.pt"

PROJECT_DIR = (
    ROOT
    / "models"
    / "fracture_yolo11"
)

RUN_NAME = "fracture_yolo11s_v2"

OUTPUT_DIR = PROJECT_DIR / RUN_NAME


# ============================================================
# MOKYMO FUNKCIJA
# ============================================================

def main():

    print("=" * 65)
    print("YOLO11s – ŽASTIKAULIO LŪŽIŲ APTIKIMO EKSPERIMENTAS")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Failų patikrinimas
    # --------------------------------------------------------

    if not DATA_YAML.is_file():
        raise FileNotFoundError(
            f"Duomenų konfigūracija nerasta: {DATA_YAML}"
        )

    if not MODEL_WEIGHTS.is_file():
        raise FileNotFoundError(
            f"YOLO11s pradiniai svoriai nerasti: {MODEL_WEIGHTS}"
        )

    # --------------------------------------------------------
    # 2. Rezultatų apsauga
    # --------------------------------------------------------

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Eksperimento katalogas jau egzistuoja:\n"
            f"{OUTPUT_DIR}\n\n"
            "Esamų rezultatų neperrašome. "
            "Pasirink kitą RUN_NAME."
        )

    # --------------------------------------------------------
    # 3. GPU patikrinimas
    # --------------------------------------------------------

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU neaptiktas. "
            "YOLO11s mokymui reikalingas NVIDIA GPU."
        )

    gpu_name = torch.cuda.get_device_name(0)

    gpu_memory = (
        torch.cuda.get_device_properties(0).total_memory
        / (1024 ** 3)
    )

    print(f"Projektas: {ROOT}")
    print(f"Duomenų rinkinys: {DATA_YAML}")
    print(f"Pradiniai svoriai: {MODEL_WEIGHTS}")
    print(f"Rezultatų katalogas: {OUTPUT_DIR}")
    print(f"GPU: {gpu_name}")
    print(f"GPU atmintis: {gpu_memory:.2f} GB")

    print("=" * 65)
    print("MOKYMO PARAMETRAI")
    print("=" * 65)

    print("Modelis: YOLO11s")
    print("Epochų skaičius: 120")
    print("Early stopping: 20")
    print("Batch size: 8")
    print("Vaizdo dydis: 640 x 640")
    print("Optimizatorius: AdamW")
    print("Learning rate: 0.001")
    print("Seed: 0")
    print("Workers: 8")
    print("AMP: True")

    print("=" * 65)

    # --------------------------------------------------------
    # 4. Modelio įkėlimas
    # --------------------------------------------------------

    print("\nĮkeliamas YOLO11s modelis...")

    model = YOLO(str(MODEL_WEIGHTS))

    # --------------------------------------------------------
    # 5. Modelio mokymas
    # --------------------------------------------------------

    print("\nPradedamas YOLO11s mokymas...\n")

    model.train(

        # Duomenys
        data=str(DATA_YAML),

        # Mokymo trukmė
        epochs=120,
        patience=20,

        # Vaizdai
        batch=8,
        imgsz=640,

        # Optimizavimas
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,

        # Warmup
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,

        # Loss funkcijos
        box=7.5,
        cls=0.5,
        dfl=1.5,

        # Duomenų papildymas
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,

        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,

        flipud=0.0,
        fliplr=0.5,

        mosaic=1.0,
        mixup=0.0,
        close_mosaic=10,

        # Atkuriamumas
        seed=0,
        deterministic=True,
        pretrained=True,

        # GPU
        device=0,
        workers=8,
        amp=True,
        cache=False,

        # Validacija
        val=True,

        # Rezultatų išsaugojimas
        save=True,
        save_period=-1,
        plots=True,

        # Eksperimento katalogas
        project=str(PROJECT_DIR),
        name=RUN_NAME,

        exist_ok=False,
    )

    # --------------------------------------------------------
    # 6. Baigimo pranešimas
    # --------------------------------------------------------

    print("\n" + "=" * 65)
    print("YOLO11s MOKYMAS BAIGTAS")
    print("=" * 65)

    print(f"Rezultatai: {OUTPUT_DIR}")
    print(f"Geriausi svoriai: {OUTPUT_DIR / 'weights' / 'best.pt'}")
    print(f"Mokymo istorija: {OUTPUT_DIR / 'results.csv'}")

    print("=" * 65)


# ============================================================
# WINDOWS MULTIPROCESSING APSAUGA
# ============================================================

if __name__ == "__main__":

    multiprocessing.freeze_support()

    main()