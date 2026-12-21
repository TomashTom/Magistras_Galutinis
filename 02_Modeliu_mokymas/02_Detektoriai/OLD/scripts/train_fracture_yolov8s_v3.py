from __future__ import annotations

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

RUN_NAME = "fracture_yolov8s_v3"


def main() -> None:
    if not DATA_YAML.exists():
        raise FileNotFoundError(
            f"Nerastas dataset YAML:\n{DATA_YAML}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA nepasiekiama. Šį V3 mokymą planuojame vykdyti su GPU."
        )

    print("=" * 100)
    print("FRACTURE YOLOV8S V3 – MOKYMAS")
    print("=" * 100)
    print(f"Dataset: {DATA_YAML}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print()
    print("Parametrai tokie patys kaip V1/V2 palyginimui:")
    print("- modelis: yolov8s.pt")
    print("- imgsz: 640")
    print("- batch: 8")
    print("- epochs: 120")
    print("- patience: 20")
    print("- optimizer: AdamW")
    print("- lr0: 0.001")
    print("- seed: 0")
    print()
    print("TEST šiame etape NENAUDOJAMAS.")
    print("=" * 100)

    model = YOLO("yolov8s.pt")

    results = model.train(
        data=str(DATA_YAML),
        imgsz=640,
        batch=8,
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

    run_dir = RUNS_DIR / RUN_NAME
    best_pt = run_dir / "weights" / "best.pt"
    last_pt = run_dir / "weights" / "last.pt"

    print()
    print("=" * 100)
    print("FRACTURE YOLOV8S V3 – MOKYMAS BAIGTAS")
    print("=" * 100)
    print(f"Run katalogas: {run_dir}")
    print(f"Best modelis:   {best_pt}")
    print(f"Last modelis:   {last_pt}")
    print()
    print("Svarbu: TEST dar nevertintas.")
    print("=" * 100)


if __name__ == "__main__":
    main()
