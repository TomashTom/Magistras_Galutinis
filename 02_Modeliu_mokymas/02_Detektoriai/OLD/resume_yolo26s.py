from pathlib import Path
import multiprocessing

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent

CHECKPOINT = (
    ROOT
    / "models"
    / "fracture_yolo26"
    / "fracture_yolo26s_v1"
    / "weights"
    / "last.pt"
)


def main():

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Kontrolinis taškas nerastas: {CHECKPOINT}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU neaptiktas."
        )

    print("=" * 65)
    print("YOLO26s – MOKYMO PRATĘSIMAS")
    print("=" * 65)

    print(f"Kontrolinis taškas: {CHECKPOINT}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("Duomenų įkėlimo procesai: 2")
    print("Mokymo tikslas: 120 epochų")

    print("=" * 65)

    model = YOLO(str(CHECKPOINT))

    model.train(
        resume=True,
        workers=2,
    )

    print("\n" + "=" * 65)
    print("YOLO26s MOKYMAS BAIGTAS")
    print("=" * 65)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
