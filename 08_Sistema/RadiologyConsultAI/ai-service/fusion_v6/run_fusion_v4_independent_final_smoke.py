from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from PIL import Image


ROOT = Path(r"C:\Users\smols\Documents\Magistras_v2")

EXP = ROOT / "Magistras_Naujas_Nepriklausomas_Tyrimas"

ORIGINAL_FUSION = (
    ROOT / "scripts" / "08_run_fusion_dev_v1.py"
)

ORIGINAL_FUSION_V2 = (
    ROOT / "scripts" / "09_calibrate_fusion_rule_v2.py"
)

FASTER_SCRIPT = (
    EXP / "train_faster_rcnn_independent.py"
)

FASTER_WEIGHTS = (
    EXP / "models" / "faster_rcnn"
    / "faster_rcnn_independent_v1"
    / "best.pt"
)

ANATOMY_WEIGHTS = (
    EXP / "models" / "anatomy_yolo"
    / "anatomy_yolov8s_seg_v4_expanded"
    / "weights" / "best.pt"
)

VALID_IMAGES = (
    EXP / "data"
    / "anatomy_segmentation_v4_expanded"
    / "images" / "val"
)

FROZEN_JSON = (
    ROOT / "results" / "fusion"
    / "fusion_rule_v2_calibration"
    / "fusion_rule_v2_frozen.json"
)

OUT = (
    EXP / "results"
    / "fusion"
    / "fusion_v4_independent_final_smoke_test"
)

FASTER_THRESHOLD = 0.66
ANATOMY_CONF = 0.25
ANATOMY_IMGSZ = 640

MAX_IMAGES = 3


def import_module(name, path):

    spec = importlib.util.spec_from_file_location(
        name,
        path
    )

    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Nepavyko importuoti: {path}"
        )

    module = importlib.util.module_from_spec(spec)

    sys.modules[name] = module

    spec.loader.exec_module(module)

    return module


def main():

    print("=" * 95)
    print("FUSION V4 - NEPRIKLAUSOMO EKSPERIMENTO INTEGRAVIMAS")
    print("=" * 95)

    required = [
        ORIGINAL_FUSION,
        ORIGINAL_FUSION_V2,
        FASTER_SCRIPT,
        FASTER_WEIGHTS,
        ANATOMY_WEIGHTS,
        FROZEN_JSON,
    ]

    for path in required:
        if not path.is_file():
            raise FileNotFoundError(path)

    if not VALID_IMAGES.is_dir():
        raise FileNotFoundError(VALID_IMAGES)

    if OUT.exists():
        raise RuntimeError(
            f"Rezultatu katalogas jau egzistuoja: {OUT}"
        )

    frozen = json.loads(
        FROZEN_JSON.read_text(
            encoding="utf-8"
        )
    )

    shaft_margin = float(
        frozen["shaft_margin"]
    )

    if not np.isclose(shaft_margin, 0.27):
        raise RuntimeError(
            f"Netiketas Fusion V2 margin: {shaft_margin}"
        )

    print("\nNAUDOJAMI MODELIAI")

    print("Faster R-CNN:")
    print(FASTER_WEIGHTS)

    print("\nAnatomy V4:")
    print(ANATOMY_WEIGHTS)

    print("\nPARAMETRAI")
    print("Faster threshold:", FASTER_THRESHOLD)
    print("Anatomy confidence:", ANATOMY_CONF)
    print("Anatomy image size:", ANATOMY_IMGSZ)
    print("Fusion V2 shaft margin:", shaft_margin)

    print("\nIKELIAMOS ORIGINALIOS FUSION FUNKCIJOS")

    fusion = import_module(
        "original_fusion_v1_for_v4",
        ORIGINAL_FUSION
    )

    fusion_v2 = import_module(
        "original_fusion_rule_v2_for_v4",
        ORIGINAL_FUSION_V2
    )

    # Pakeiciame tik modeliu kelius ir fiksuotus
    # parametrus. Originaliu failu nekeiciame.

    fusion.FASTER_SCRIPT = FASTER_SCRIPT

    fusion.ANATOMY_MODEL_PATH = ANATOMY_WEIGHTS

    fusion.FASTER_THRESHOLD = FASTER_THRESHOLD

    fusion.ANATOMY_CONF = ANATOMY_CONF

    fusion.ANATOMY_IMGSZ = ANATOMY_IMGSZ

    print("\nIKELIAMAS FASTER R-CNN")

    faster_model, device = fusion.load_faster()

    print("\nIKELIAMAS ANATOMY V4")

    anatomy_model = fusion.load_anatomy()

    image_paths = sorted(
        p for p in VALID_IMAGES.iterdir()
        if p.suffix.lower() in (
            ".jpg",
            ".jpeg",
            ".png",
        )
    )

    if len(image_paths) != 57:
        raise RuntimeError(
            f"Tiketasi 57 VALID vaizdu, rasta {len(image_paths)}"
        )

    selected = image_paths[:MAX_IMAGES]

    rows = []

    print("\n" + "=" * 95)
    print("TECHNINIS FUSION V4 BANDYMAS")
    print("=" * 95)

    for index, image_path in enumerate(
        selected,
        start=1,
    ):

        print(
            f"\n[{index}/{len(selected)}] "
            f"{image_path.name}"
        )

        with Image.open(image_path) as im:
            image = im.convert("RGB")

        width, height = image.size

        with torch.inference_mode():

            boxes, scores = fusion.predict_fracture_boxes(
                faster_model,
                device,
                image,
            )

        zone_masks, anatomy_instances = (
            fusion.predict_anatomy_masks(
                anatomy_model,
                image_path,
                width,
                height,
            )
        )

        result_v1 = fusion.fuse(
            boxes,
            zone_masks,
            width,
            height,
        )

        # V2: originali uzfiksuota taisykle.
        rule_input = pd.DataFrame(
            [{
                "determined": result_v1["determined"],
                "proximal_overlap": result_v1[
                    "proximal_overlap"
                ],
                "shaft_overlap": result_v1[
                    "shaft_overlap"
                ],
                "distal_overlap": result_v1[
                    "distal_overlap"
                ],
            }]
        )

        predicted_v2 = fusion_v2.apply_rule(
            rule_input,
            shaft_margin,
        ).iloc[0]

        record = {
            "image": image_path.name,
            "fracture_box_count": int(len(boxes)),
            "max_fracture_confidence": (
                float(np.max(scores))
                if len(scores) else None
            ),
            "anatomy_instance_count": int(
                anatomy_instances
            ),
            "proximal_overlap": float(
                result_v1["proximal_overlap"]
            ),
            "shaft_overlap": float(
                result_v1["shaft_overlap"]
            ),
            "distal_overlap": float(
                result_v1["distal_overlap"]
            ),
            "fusion_v1_zone": result_v1[
                "predicted_zone"
            ],
            "fusion_v2_zone": str(
                predicted_v2
            ),
            "reason": result_v1["reason"],
        }

        rows.append(record)

        print(
            "Fracture boxes:",
            record["fracture_box_count"]
        )

        print(
            "Anatomy instances:",
            record["anatomy_instance_count"]
        )

        print(
            "Overlap P/S/D:",
            f"{record['proximal_overlap']:.4f}",
            f"{record['shaft_overlap']:.4f}",
            f"{record['distal_overlap']:.4f}"
        )

        print(
            "Fusion V1:",
            record["fusion_v1_zone"]
        )

        print(
            "Fusion V2:",
            record["fusion_v2_zone"]
        )

        print(
            "Reason:",
            record["reason"]
        )

    # Rezultatus issaugome tik po sekmingo
    # visu bandymo vaizdu apdorojimo.

    OUT.mkdir(
        parents=True,
        exist_ok=False,
    )

    results = pd.DataFrame(rows)

    results.to_csv(
        OUT / "fusion_v4_smoke_test.csv",
        index=False,
        encoding="utf-8-sig",
    )

    config = {
        "purpose": "technical_integration_smoke_test",
        "faster_model": str(FASTER_WEIGHTS),
        "anatomy_model": str(ANATOMY_WEIGHTS),
        "faster_threshold": FASTER_THRESHOLD,
        "anatomy_conf": ANATOMY_CONF,
        "anatomy_imgsz": ANATOMY_IMGSZ,
        "shaft_margin": shaft_margin,
        "images_processed": len(rows),
        "accuracy_evaluated": False,
        "locked_test_212_used": False,
        "original_fusion_logic_reused": True,
    }

    (
        OUT / "integration_config.json"
    ).write_text(
        json.dumps(
            config,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 95)
    print("FUSION V4 TECHNINIS BANDYMAS BAIGTAS")
    print("=" * 95)

    print(
        results[
            [
                "image",
                "fracture_box_count",
                "anatomy_instance_count",
                "fusion_v1_zone",
                "fusion_v2_zone",
                "reason",
            ]
        ].to_string(index=False)
    )

    print("\nRezultatai:")
    print(OUT)

    print("\nOriginalus Fusion kodas nepakeistas.")
    print("Modeliu svoriai nepakeisti.")
    print("TEST-212 nepanaudotas.")
    print("Tikslumas neskaiciuotas.")
    print("=" * 95)


if __name__ == "__main__":
    main()
