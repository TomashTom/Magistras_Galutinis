from __future__ import annotations

import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = (
    PROJECT_ROOT
    / "data"
    / "derived"
    / "fracture_yolo_v3"
    / "data.yaml"
)

RUNS_DIR = (
    PROJECT_ROOT
    / "models"
    / "fracture_yolo"
)

RUN_NAME = "fracture_yolov8s_v3_1024"
RUN_DIR = RUNS_DIR / RUN_NAME

IMGSZ = 1024
PRIMARY_BATCH = 8
FALLBACK_BATCH = 4


def train_once(batch: int):
    model = YOLO("yolov8s.pt")

    return model.train(
        data=str(DATA_YAML),
        imgsz=IMGSZ,
        batch=batch,
        epochs=120,
        patience=20,
        optimizer="AdamW",
        lr0=0.001,
        seed=0,
        device=0,
        project=str(RUNS_DIR),
        name=RUN_NAME,
        pretrained=True,
        plots=True,
        save=True,
        val=True,
        exist_ok=False,
    )


def cleanup_failed_run() -> None:
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)

    torch.cuda.empty_cache()


def main() -> None:
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Nerastas dataset YAML:\n{DATA_YAML}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA nepasiekiama. Šį eksperimentą vykdome su GPU."
        )

    if RUN_DIR.exists():
        raise RuntimeError(
            "Eksperimento katalogas jau egzistuoja:\n"
            f"{RUN_DIR}\n"
            "Jo automatiškai neperrašome."
        )

    print("=" * 105)
    print("FRACTURE YOLOV8S V3-1024 – RAIŠKOS EKSPERIMENTAS")
    print("=" * 105)
    print(f"Dataset: {DATA_YAML}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()
    print("Lyginame su V3-640.")
    print("Keičiama pagrindinė eksperimento sąlyga:")
    print(f"- imgsz: 640 -> {IMGSZ}")
    print()
    print("Kiti pagrindiniai parametrai paliekami tokie patys:")
    print("- modelis: yolov8s.pt")
    print("- epochs: 120")
    print("- patience: 20")
    print("- optimizer: AdamW")
    print("- lr0: 0.001")
    print("- seed: 0")
    print()
    print(
        f"Pirmiausia bandomas batch={PRIMARY_BATCH}. "
        f"Jei RTX 4060 8 GB neužteks VRAM, skriptas automatiškai kartos su batch={FALLBACK_BATCH}."
    )
    print()
    print("VALID naudojamas modelio parinkimui. TEST šiame eksperimente NENAUDOJAMAS.")
    print("=" * 105)

    used_batch = PRIMARY_BATCH

    try:
        train_once(PRIMARY_BATCH)

    except RuntimeError as exc:
        message = str(exc).lower()

        if (
            "out of memory" not in message
            and "cuda" not in message
        ):
            raise

        print()
        print("=" * 105)
        print(
            f"GPU atminties neužteko su batch={PRIMARY_BATCH}. "
            f"Bandome batch={FALLBACK_BATCH}."
        )
        print("=" * 105)

        cleanup_failed_run()

        used_batch = FALLBACK_BATCH
        train_once(FALLBACK_BATCH)

    best_pt = RUN_DIR / "weights" / "best.pt"
    last_pt = RUN_DIR / "weights" / "last.pt"

    print()
    print("=" * 105)
    print("FRACTURE YOLOV8S V3-1024 – MOKYMAS BAIGTAS")
    print("=" * 105)
    print(f"Naudota raiška: {IMGSZ}")
    print(f"Naudotas batch: {used_batch}")
    print(f"Run katalogas: {RUN_DIR}")
    print(f"Best modelis:   {best_pt}")
    print(f"Last modelis:   {last_pt}")
    print()
    print("SVARBU: TEST šiame etape NELIESTAS.")
    print("=" * 105)


if __name__ == "__main__":
    main()
