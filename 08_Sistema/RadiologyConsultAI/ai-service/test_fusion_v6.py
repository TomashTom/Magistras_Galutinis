from tkinter import Tk, filedialog
from pathlib import Path
from fusion_v6_adapter import FusionV6Pipeline

root = Tk()
root.withdraw()

image = filedialog.askopenfilename(
    title="Pasirinkite rentgenograma",
    filetypes=[("X-ray", "*.jpg *.jpeg *.png")]
)

root.destroy()

if not image:
    raise SystemExit("Image not selected")

p = FusionV6Pipeline()

try:
    print("Image:", Path(image).name)
    print("Loading models...")

    p.engine.load_models()

    print("Analyzing image...")

    result = p.analyze(image)

    print("\n=== FUSION V6 RESULT ===")

    for key, value in result.items():
        if key != "arrays":
            print(f"{key}: {value}")

    print("\n=== VISUALIZATION ARRAYS ===")

    for key, value in result.get("arrays", {}).items():
        if isinstance(value, dict):
            for name, array in value.items():
                print(
                    key, name,
                    getattr(array, "shape", type(array).__name__)
                )
        else:
            print(
                key,
                getattr(value, "shape", type(value).__name__)
            )

    print("\nSTATUS: SUCCESS")

finally:
    p.close()

