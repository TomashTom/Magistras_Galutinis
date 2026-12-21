from pathlib import Path
import multiprocessing
import io
import os
import tempfile

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent

CHECKPOINT = (
    ROOT
    / "models"
    / "fracture_yolo11"
    / "fracture_yolo11s_v2"
    / "weights"
    / "last.pt"
)


# ============================================================
# PATIKIMESNIS KONTROLINIO TAŠKO SERIALIZAVIMAS
# ============================================================

original_torch_save = torch.save


def safer_torch_save(obj, f, *args, **kwargs):
    """
    Išsaugo objektą į laikiną failą, tada nukopijuoja
    duomenis į Ultralytics naudojamą buferį.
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
# MOKYMO PRATĘSIMAS
# ============================================================

def main():

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Kontrolinis taškas nerastas: {CHECKPOINT}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU neaptiktas.")

    print("=" * 65)
    print("YOLO11s – MOKYMO PRATĘSIMAS SU SAUGESNIU IŠSAUGOJIMU")
    print("=" * 65)
    print(f"Kontrolinis taškas: {CHECKPOINT}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=" * 65)

    torch.save = safer_torch_save

    model = YOLO(str(CHECKPOINT))

    model.train(resume=True)

    print("\nYOLO11s mokymas baigtas.")


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
