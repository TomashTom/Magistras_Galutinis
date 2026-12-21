from pathlib import Path
import argparse
import csv
import json
import sys
import platform
from datetime import datetime

import torch
import ultralytics
from ultralytics import YOLO

ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")
EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

DATASET = EXP / "data/detection_dataset_v1"
DATA_YAML = DATASET / "dataset.yaml"
MANIFEST = DATASET / "split_manifest.csv"

RUNS = EXP / "results/model_training"
RUN_NAME = "yolov8s_v3_640_independent"

CONFIG = {
    "model": "yolov8s.pt",
    "data": str(DATA_YAML),
    "imgsz": 640,
    "batch": 8,
    "epochs": 120,
    "patience": 20,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "seed": 0,
    "device": 0,
    "workers": 0,
    "project": str(RUNS),
    "name": RUN_NAME,
    "exist_ok": False,
}

EXPECTED = {
    ("train", "fracture"): 1926,
    ("train", "no_fracture"): 2040,
    ("val", "fracture"): 340,
    ("val", "no_fracture"): 360,
}

def preflight():
    print("=" * 70)
    print("YOLOV8S V3 - NAUJAS NEPRIKLAUSOMAS EKSPERIMENTAS")
    print("=" * 70)

    if not DATA_YAML.is_file():
        raise FileNotFoundError(DATA_YAML)

    if not MANIFEST.is_file():
        raise FileNotFoundError(MANIFEST)

    with MANIFEST.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 4666:
        raise RuntimeError(
            f"Netiketas duomenu kiekis: {len(rows)}"
        )

    counts = {}

    for row in rows:
        key = (row["split"], row["class"])
        counts[key] = counts.get(key, 0) + 1

    if counts != EXPECTED:
        raise RuntimeError(
            f"Nesutampa klasiu kiekiai: {counts}"
        )

    for row in rows:
        image = Path(row["dataset_image"])
        label = Path(row["dataset_label"])

        if not image.is_file():
            raise FileNotFoundError(image)

        if not label.is_file():
            raise FileNotFoundError(label)

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA nepasiekiama. GPU mokymas nepradedamas."
        )

    print("\nGPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("Ultralytics:", ultralytics.__version__)
    print("Python:", platform.python_version())

    print("\nTRAIN:")
    print("  Fracture:", counts[("train", "fracture")])
    print("  No fracture:", counts[("train", "no_fracture")])

    print("\nVAL:")
    print("  Fracture:", counts[("val", "fracture")])
    print("  No fracture:", counts[("val", "no_fracture")])

    print("\nPARAMETRAI:")
    for key in [
        "model", "imgsz", "batch", "epochs",
        "patience", "optimizer", "lr0", "seed"
    ]:
        print(f"  {key}: {CONFIG[key]}")

    print("\nTEST-212 mokymo metu nenaudojamas.")

    return {
        "timestamp": datetime.now().isoformat(),
        "status": "PREFLIGHT_OK",
        "config": CONFIG,
        "torch_version": torch.__version__,
        "ultralytics_version": ultralytics.__version__,
        "python_version": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0),
        "dataset_counts": {
            f"{split}_{cls}": n
            for (split, cls), n in counts.items()
        }
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train",
        action="store_true",
        help="Pradeti tikra modelio mokyma"
    )

    args = parser.parse_args()

    info = preflight()

    if not args.train:
        print("\nPATIKRA SEK MINGA.")
        print("Mokymas dar nepradetas.")
        print("Mokymui paleisti naudok --train.")
        return

    run_dir = RUNS / RUN_NAME

    if run_dir.exists():
        raise RuntimeError(
            "Rezultatu katalogas jau egzistuoja. "
            "Naujo mokymo ant virsaus nepradedame: "
            + str(run_dir)
        )

    RUNS.mkdir(parents=True, exist_ok=True)

    audit_path = RUNS / (
        RUN_NAME + "_experiment_config.json"
    )

    if audit_path.exists():
        raise RuntimeError(
            "Eksperimento konfiguracija jau egzistuoja: "
            + str(audit_path)
        )

    audit_path.write_text(
        json.dumps(info, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 70)
    print("PRADEDAMAS YOLOV8S MOKYMAS")
    print("=" * 70)

    model = YOLO(CONFIG["model"])

    train_args = {
        key: value
        for key, value in CONFIG.items()
        if key != "model"
    }

    model.train(**train_args)

    best = run_dir / "weights" / "best.pt"

    print("\nMOKYMAS BAIGTAS.")
    print("Rezultatai:", run_dir)
    print("Best model:", best)
    print("Best egzistuoja:", best.is_file())

if __name__ == "__main__":
    main()
