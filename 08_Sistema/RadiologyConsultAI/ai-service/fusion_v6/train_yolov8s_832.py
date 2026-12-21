from pathlib import Path
from ultralytics import YOLO
import torch

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")

EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

DATA = EXP / "data/detection_dataset_v1/dataset.yaml"

PROJECT = EXP / "results/model_training"

NAME = "yolov8s_v3_832_independent"

OUTPUT = PROJECT / NAME

if not DATA.is_file():
    raise FileNotFoundError(DATA)

if OUTPUT.exists():
    raise RuntimeError(
        f"Rezultatu katalogas jau egzistuoja: {OUTPUT}"
    )

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU nerastas.")

print("=" * 70)
print("YOLOv8s - PAPILDOMAS 832 PX EKSPERIMENTAS")
print("=" * 70)

print("GPU:", torch.cuda.get_device_name(0))
print("Duomenys:", DATA)
print("Modelis: yolov8s.pt")
print("Raiska: 832")
print("Batch: 8")
print("Epochs: 120")
print("Patience: 20")
print("Optimizer: AdamW")
print("LR: 0.001")

model = YOLO("yolov8s.pt")

model.train(
    data=str(DATA),
    imgsz=832,
    batch=8,
    epochs=120,
    patience=20,
    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,
    warmup_epochs=3.0,
    mosaic=1.0,
    mixup=0.0,
    scale=0.5,
    degrees=0.0,
    translate=0.1,
    fliplr=0.5,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4,
    seed=0,
    deterministic=True,
    device=0,
    workers=0,
    project=str(PROJECT),
    name=NAME,
    exist_ok=False,
    plots=True,
)

print("\nMOKYMAS BAIGTAS")
print("Rezultatai:", OUTPUT)
