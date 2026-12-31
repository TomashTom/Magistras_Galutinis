
# Portable experiment workspace paths
import os as _v7_os
from pathlib import Path as _V7Path

_v7_script = _V7Path(__file__).resolve()

_v7_default_root = (
    _v7_script.parents[4]
    if _v7_script.parents[1].name == "14_Full_Fusion_V7"
    else _v7_script.parents[3]
)

_V7_ROOT = _V7Path(
    _v7_os.environ.get(
        "MAGISTRAS_ROOT",
        str(_v7_default_root)
    )
).resolve()

_V7_HISTORY = _V7Path(
    _v7_os.environ.get(
        "MAGISTRAS_HISTORY",
        str(_V7_ROOT.parent / "Magistras_Galutinis")
    )
).resolve()


from pathlib import Path
from collections import Counter
import hashlib
import json
import re
import xml.etree.ElementTree as ET
import importlib.util
import shutil
import subprocess

V7 = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental'))

SRC = V7 / "results/final_scientific_results/figures"
OUT = V7 / "results/standardized_scientific_results/figures/V7"
TERM = V7 / "results/scientific_terminology/universal/final"

OUT.mkdir(parents=True, exist_ok=True)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

report = json.loads(
    (TERM / "final_report.json").read_text(encoding="utf-8-sig")
)

for name, digest in report["artifacts"].items():
    assert sha(TERM / name) == digest, name

lock = V7 / "results/final_method_selection/full_fusion_v7_final_method_lock.json"
assert sha(lock) == report["final_method_lock_sha256"]

# Short labels suitable for figure axes.
LABELS = {
    "LT": {
        "V6": "V6 – tinklų derinimas",
        "MIX_G": "MIX-G – 2 klasifikatoriai",
        "K1": "K1 – adaptyvusis svėrimas",
        "K2": "K2 – detektoriai + LR (L1)",
        "K3": "K3 – klasif. ir aptik. + LR (L2)",
        "K4": "K4 – klasif., aptik., anat. + HGB",
        "K5": "K5 – visi požymiai + HGB",
        "K6": "K6 – visi požymiai + RF"
    },
    "EN": {
        "V6": "V6 – network fusion",
        "MIX_G": "MIX-G – 2 classifiers",
        "K1": "K1 – adaptive weighting",
        "K2": "K2 – detectors + LR (L1)",
        "K3": "K3 – class. and det. + LR (L2)",
        "K4": "K4 – class., det., anat. + HGB",
        "K5": "K5 – all features + HGB",
        "K6": "K6 – all features + RF"
    }
}

ALIASES = {
    "V6_STANDARD": "V6",
    "CONTROL_MIX_G": "MIX_G",
    "MIX-G": "MIX_G",
    "V7_K1_ADAPTIVE": "K1",
    "V7_K2_DETECTOR_L1": "K2",
    "V7_K3_AB_L2": "K3",
    "V7_K4_ABC_HGB": "K4",
    "V7_K5_ABCD_HGB": "K5",
    "V7_K6_ABCD_RF": "K6"
}

def replace_label(value, lang):
    key = ALIASES.get(value.strip(), value.strip())
    return LABELS[lang].get(key, value)

def geometry_signature(root):
    # All plotted paths, shapes and image data must remain unchanged.
    result = []
    for element in root.iter():
        tag = element.tag.split("}")[-1]
        if tag in {
            "path", "rect", "circle", "ellipse",
            "polygon", "polyline", "line", "image"
        }:
            result.append((
                tag,
                tuple(sorted(element.attrib.items()))
            ))
    return result

original_hashes = {
    p: sha(p)
    for p in SRC.rglob("*")
    if p.is_file()
}

inkscape = shutil.which("inkscape")

if inkscape is None:
    for candidate in [
        Path(r"C:\Program Files\Inkscape\bin\inkscape.exe"),
        Path(r"C:\Program Files\Inkscape\inkscape.exe")
    ]:
        if candidate.exists():
            inkscape = str(candidate)
            break

catalog = []
issues = []
stats = Counter()

for lang in ("LT", "EN"):
    destination = OUT / lang
    destination.mkdir(exist_ok=True)

    for path in sorted((SRC / lang).glob("*.svg")):
        stats["source_svg"] += 1

        tree = ET.parse(path)
        root = tree.getroot()
        before = geometry_signature(root)

        changed = 0

        for element in root.iter():
            tag = element.tag.split("}")[-1]

            if tag not in {"text", "tspan"}:
                continue

            if element.text:
                old = element.text
                new = replace_label(old, lang)

                if old != new:
                    element.text = new
                    changed += 1

        if changed == 0:
            issues.append({
                "language": lang,
                "figure": path.name,
                "issue": "NO_EDITABLE_CANDIDATE_LABEL_MATCH"
            })
            continue

        assert geometry_signature(root) == before

        svg = destination / path.name

        tree.write(
            svg,
            encoding="utf-8",
            xml_declaration=True
        )

        assert geometry_signature(
            ET.parse(svg).getroot()
        ) == before

        stats["updated_svg"] += 1
        stats["changed_labels"] += changed

        catalog.append({
            "language": lang,
            "figure": path.name,
            "format": "svg",
            "path": str(svg),
            "changed_labels": changed,
            "geometry_verified": True,
            "sha256": sha(svg)
        })

        if inkscape:
            for fmt in ("png", "pdf"):
                target = svg.with_suffix("." + fmt)

                command = [
                    inkscape,
                    str(svg),
                    f"--export-type={fmt}",
                    f"--export-filename={target}"
                ]

                if fmt == "png":
                    command.append("--export-dpi=600")

                run = subprocess.run(
                    command,
                    capture_output=True,
                    text=True
                )

                if run.returncode != 0 or not target.exists():
                    issues.append({
                        "language": lang,
                        "figure": path.name,
                        "issue": f"EXPORT_FAILED_{fmt.upper()}"
                    })
                    continue

                stats[f"exported_{fmt}"] += 1

                catalog.append({
                    "language": lang,
                    "figure": path.name,
                    "format": fmt,
                    "path": str(target),
                    "changed_labels": changed,
                    "geometry_verified": True,
                    "sha256": sha(target)
                })

for path, digest in original_hashes.items():
    assert sha(path) == digest, path

assert sha(lock) == report["final_method_lock_sha256"]

import pandas as pd

pd.DataFrame(
    catalog,
    columns=[
        "language", "figure", "format", "path",
        "changed_labels", "geometry_verified", "sha256"
    ]
).to_csv(
    OUT / "figure_catalog.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    issues,
    columns=["language", "figure", "issue"]
).to_csv(
    OUT / "figure_issues.csv",
    index=False,
    encoding="utf-8-sig"
)

summary = {
    "statistics": dict(stats),
    "inkscape_available": bool(inkscape),
    "issues": len(issues),
    "original_figures_modified": False,
    "geometry_verified_for_updated_svg": True,
    "visual_review_completed": False,
    "final_method_lock_sha256": sha(lock)
}

(OUT / "figure_update_report.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("=" * 65)
print("V7.51.7 - FIGURE LABEL STANDARDIZATION")
print("=" * 65)
print("Source SVG files:", stats["source_svg"])
print("Updated SVG files:", stats["updated_svg"])
print("Changed labels:", stats["changed_labels"])
print("Exported PNG files:", stats["exported_png"])
print("Exported PDF files:", stats["exported_pdf"])
print("Inkscape available:", bool(inkscape))
print("Issues:", len(issues))

if issues:
    print(pd.DataFrame(issues).issue.value_counts().to_string())

print("\nOriginal figure integrity: PASS")
print("Final V7 method lock: PASS")
print("Output:", OUT)
print("=" * 65)
