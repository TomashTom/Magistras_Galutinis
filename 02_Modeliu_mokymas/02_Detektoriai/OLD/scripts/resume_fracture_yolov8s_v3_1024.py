from __future__ import annotations

from pathlib import Path

import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RUN_DIR = (
    PROJECT_ROOT
    / "models"
    / "fracture_yolo"
    / "fracture_yolov8s_v3_1024"
)

LAST_PT = RUN_DIR / "weights" / "last.pt"
BEST_PT = RUN_DIR / "weights" / "best.pt"


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA nepasiekiama.")

    if not LAST_PT.exists():
        raise FileNotFoundError(
            "Nerastas last.pt, todėl nėra ko tęsti:\n"
            f"{LAST_PT}"
        )

    print("=" * 105)
    print("FRACTURE YOLOV8S V3-1024 – TĘSIAMAS NUTRŪKĘS MOKYMAS")
    print("=" * 105)
    print(f"Checkpoint: {LAST_PT}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()
    print("Ankstesnis mokymas nutrūko dėl sisteminės RAM / OpenCV atminties klaidos.")
    print("Tęsiame nuo last.pt su saugesniais nustatymais:")
    print("- imgsz = 1024")
    print("- batch = 4")
    print("- workers = 0")
    print("- resume = True")
    print()
    print("TEST NENAUDOJAMAS.")
    print("=" * 105)

    torch.cuda.empty_cache()

    model = YOLO(str(LAST_PT))

    model.train(
        resume=True,
        imgsz=1024,
        batch=4,
        workers=0,
        device=0,
    )

    print()
    print("=" * 105)
    print("FRACTURE YOLOV8S V3-1024 – TĘSIMAS BAIGTAS")
    print("=" * 105)
    print(f"Run katalogas: {RUN_DIR}")
    print(f"Best modelis:   {BEST_PT}")
    print(f"Last modelis:   {LAST_PT}")
    print()
    print("TEST vis dar NELIESTAS.")
    print("=" * 105)


if __name__ == "__main__":
    main()
