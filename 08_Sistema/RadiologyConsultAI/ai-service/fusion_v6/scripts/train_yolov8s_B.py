from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

DATA = (
    EXP / "data" / "derived"
    / "fracture_detection_B_500pedia_v1"
    / "data.yaml"
)

WEIGHTS = ROOT / "yolov8s.pt"

PROJECT = EXP / "models" / "fracture_yolo"
RUN_NAME = "yolov8s_B_v1"
RUN_DIR = PROJECT / RUN_NAME

if RUN_DIR.exists():
    raise FileExistsError(
        f"Mokymo katalogas jau egzistuoja: {RUN_DIR}"
    )

assert DATA.is_file(), f"Nerastas data.yaml: {DATA}"
assert WEIGHTS.is_file(), f"Nerasti svoriai: {WEIGHTS}"
assert torch.cuda.is_available(), "CUDA GPU nepasiekiamas"

print("=" * 75)
print("YOLOV8S B - NAUJAS NEPRIKLAUSOMAS MOKYMAS")
print("=" * 75)

print("TRAIN: 943")
print("VAL: 107")
print("GPU:", torch.cuda.get_device_name(0))
print("Duomenys:", DATA)
print("Pradiniai svoriai:", WEIGHTS)
print("Rezultatai:", RUN_DIR)

model = YOLO(str(WEIGHTS))

model.train(
    data=str(DATA),

    epochs=120,
    patience=20,
    batch=8,
    imgsz=640,

    optimizer="AdamW",
    lr0=0.001,
    lrf=0.01,
    momentum=0.937,
    weight_decay=0.0005,

    warmup_epochs=3.0,
    warmup_momentum=0.8,
    warmup_bias_lr=0.1,

    box=7.5,
    cls=0.5,
    dfl=1.5,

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

    seed=0,
    deterministic=True,
    pretrained=True,

    device=0,
    workers=0,
    amp=True,
    cos_lr=False,

    project=str(PROJECT),
    name=RUN_NAME,
    exist_ok=False,

    plots=True,
    save=True,
    verbose=True,
)

print("\n" + "=" * 75)
print("YOLOV8S B MOKYMAS BAIGTAS")
print("=" * 75)
print("Rezultatai:", RUN_DIR)
print("Geriausi svoriai:", RUN_DIR / "weights" / "best.pt")
print("Mokymo istorija:", RUN_DIR / "results.csv")
