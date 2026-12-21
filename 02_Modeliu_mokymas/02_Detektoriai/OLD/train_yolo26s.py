from pathlib import Path
import multiprocessing
import io
import os
import tempfile

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent

DATA_YAML = (
    ROOT / "data" / "derived"
    / "fracture_yolo_v3" / "data.yaml"
)

MODEL_WEIGHTS = ROOT / "yolo26s.pt"

PROJECT_DIR = (
    ROOT / "models" / "fracture_yolo26"
)

RUN_NAME = "fracture_yolo26s_v1"

OUTPUT_DIR = PROJECT_DIR / RUN_NAME


# ============================================================
# KONTROLINIO TAŠKO SERIALIZAVIMAS
# ============================================================

original_torch_save = torch.save


def safer_torch_save(obj, f, *args, **kwargs):
    """
    Kai Ultralytics naudoja BytesIO, modelis pirmiausia
    serializuojamas į laikiną failą.
    """

    if isinstance(f, io.BytesIO):
        fd, temp_path = tempfile.mkstemp(suffix=".pt")
        os.close(fd)

        try:
            original_torch_save(obj, temp_path, *args, **kwargs)

            with open(temp_path, "rb") as source:
                data = source.read()

            f.seek(0)
            f.truncate(0)
            f.write(data)

            return None

        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    return original_torch_save(obj, f, *args, **kwargs)


# ============================================================
# MOKYMAS
# ============================================================

def main():

    if not DATA_YAML.is_file():
        raise FileNotFoundError(DATA_YAML)

    if not MODEL_WEIGHTS.is_file():
        raise FileNotFoundError(MODEL_WEIGHTS)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Eksperimento katalogas jau egzistuoja: {OUTPUT_DIR}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU neaptiktas.")

    print("=" * 65)
    print("YOLO26s – ŽASTIKAULIO LŪŽIŲ APTIKIMO EKSPERIMENTAS")
    print("=" * 65)
    print(f"Duomenys: {DATA_YAML}")
    print(f"Modelis: {MODEL_WEIGHTS}")
    print(f"Rezultatai: {OUTPUT_DIR}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 65)

    # Pritaikomas išsaugojimo mechanizmas tik šiam procesui.
    torch.save = safer_torch_save

    model = YOLO(str(MODEL_WEIGHTS))

    model.train(
        data=str(DATA_YAML),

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
        workers=8,
        amp=True,
        cache=False,

        val=True,
        plots=True,
        save=True,
        save_period=-1,

        project=str(PROJECT_DIR),
        name=RUN_NAME,
        exist_ok=False,
    )

    print("\n" + "=" * 65)
    print("YOLO26s MOKYMAS BAIGTAS")
    print("=" * 65)
    print(f"Geriausi svoriai: {OUTPUT_DIR / 'weights' / 'best.pt'}")
    print(f"Mokymo istorija: {OUTPUT_DIR / 'results.csv'}")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
