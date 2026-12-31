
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
import xml.etree.ElementTree as ET
import pandas as pd
import hashlib
import json
import shutil
import subprocess
import re
import html
import webbrowser
from PIL import Image

V7 = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental'))
SRC = Path(str(_V7_HISTORY / 'results/final_scientific_results'))
OUT = V7 / "results/publication_quality/standardized_LT_EN_v1/V2_V6_figures"
TERM = V7 / "results/scientific_terminology/universal/publication_registry_v1"
INK = Path(r"C:\Program Files\Inkscape\bin\inkscape.exe")

OUT.mkdir(parents=True, exist_ok=True)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

assert SRC.exists(), SRC
assert INK.exists(), INK

report = json.loads(
    (TERM / "final_report.json").read_text(encoding="utf-8-sig")
)

lock = V7 / "results/final_method_selection/full_fusion_v7_final_method_lock.json"

assert sha(lock) == report["final_method_lock_sha256"]

for name, digest in report["artifacts"].items():
    assert sha(TERM / name) == digest, name

original_hashes = {
    p: sha(p)
    for p in SRC.rglob("*")
    if p.is_file()
}

registry = pd.read_csv(
    TERM / "terminology_registry.csv",
    dtype=str
).fillna("")

registry = registry[registry.scope.eq("V2_V6")]

ARCH = {
    "ConvNeXtTiny": "ConvNeXt-Tiny",
    "EfficientNetV2S": "EfficientNetV2-S",
    "SwinTiny": "Swin-Tiny",
    "FasterRCNN": "Faster R-CNN",
    "faster_rcnn": "Faster R-CNN",
    "GRADCAM": "Grad-CAM",
    "GRADCAM_PLUS_PLUS": "Grad-CAM++",
    "LAYERCAM": "LayerCAM",
    "HIRESCAM": "HiResCAM",
    "EIGENCAM": "EigenCAM"
}

COMMON = {
    **ARCH,
    "LOGISTIC_L1": "LR (L1)",
    "LOGISTIC_L2": "LR (L2)",
    "HIST_GRADIENT_BOOSTING": "HGB",
    "GRADIENT_BOOSTING": "GB",
    "RANDOM_FOREST": "RF",
    "EXTRA_TREES": "ET",
    "A_CLASSIFIER": "A",
    "B_DETECTOR": "B",
    "AB_CLASSIFIER_DETECTOR": "AB",
    "ABC_ANATOMY": "ABC",
    "ABCD_FULL": "ABCD",
    "Fusion_V2": "V2",
    "Fusion_V6": "V6",
    "V6_STANDARD": "V6",
    "CONTROL_MIX_G": "MIX-G",
    "MIX_FULL_HYBRID": "MIX-Hybrid",
    "A5_V5_Original": "A5",
    "A6_V5_Refined": "A6",
    "A7_V5_Refined_V2": "A7",
    "FIXED_THRESHOLD_050": "T = 0.50"
}

UNIQUE = {"LT": {}, "EN": {}}

for key, group in registry.groupby("technical_id"):
    for lang in ("LT", "EN"):
        values = set(
            group[f"plot_label_{lang.lower()}"]
        ) - {""}

        if len(values) == 1:
            value = next(iter(values))

            if len(value) <= 24 and len(value) <= len(key):
                UNIQUE[lang][key] = value

def compact(value, lang):

    s = value.strip()

    if s in COMMON:
        return COMMON[s]

    m = re.fullmatch(r"(MIX|CAM)_([A-Z]\d*)", s)

    if m:
        return f"{m[1]}-{m[2]}"

    m = re.fullmatch(r"(Z\d{2})_.+", s)

    if m:
        return m[1]

    m = re.fullmatch(r"(A[1-7])_V\d+.*", s)

    if m:
        return m[1]

    m = re.fullmatch(
        r"(V\d+[A-Za-z]?)_(DenseNet161|ConvNeXtTiny|EfficientNetV2S|ResNet50|SwinTiny)(?:_([A-Z]))?",
        s
    )

    if m:
        version, architecture, variant = m.groups()
        architecture = ARCH.get(architecture, architecture)
        suffix = f"-{variant}" if variant else ""
        return f"{architecture} ({version}{suffix})"

    m = re.fullmatch(
        r"(YOLOv8s|YOLO11s|YOLO26s|FasterRCNN)_(V\d+)(?:_([A-Z]))?",
        s
    )

    if m:
        architecture, version, variant = m.groups()
        architecture = ARCH.get(architecture, architecture)
        suffix = f"-{variant}" if variant else ""
        return f"{architecture} ({version}{suffix})"

    return UNIQUE[lang].get(s, value)

def geometry(root):
    return [
        (e.tag, tuple(sorted(e.attrib.items())))
        for e in root.iter()
        if e.tag.split("}")[-1] in {
            "path", "rect", "circle", "ellipse",
            "polygon", "polyline", "line", "image"
        }
    ]

files = sorted(SRC.rglob("*.svg"))

stats = Counter()
catalog = []
issues = []
mapping = []

print("=" * 65)
print("V7.51.8 - HISTORICAL FIGURES")
print("=" * 65)
print("Inkscape: FOUND")
print("Terminology integrity: PASS")
print("Source SVG files:", len(files), flush=True)

for i, source in enumerate(files, 1):

    relative = source.relative_to(SRC)
    parts = {p.upper() for p in relative.parts}

    if "LT" in parts or source.stem.upper().endswith("_LT"):
        lang = "LT"
    elif "EN" in parts or source.stem.upper().endswith("_EN"):
        lang = "EN"
    else:
        issues.append((str(relative), "UNKNOWN_LANGUAGE"))
        continue

    destination = OUT / relative
    destination.parent.mkdir(parents=True, exist_ok=True)

    tree = ET.parse(source)
    root = tree.getroot()
    before = geometry(root)

    changed = 0
    editable = 0

    for element in root.iter():

        if element.tag.split("}")[-1] not in {"text", "tspan"}:
            continue

        if not element.text:
            continue

        editable += 1
        old = element.text
        new = compact(old, lang)

        if old != new:
            element.text = new
            changed += 1

            mapping.append({
                "language": lang,
                "figure": str(relative),
                "original": old,
                "compact": new
            })

    assert geometry(root) == before

    if changed:
        tree.write(
            destination,
            encoding="utf-8",
            xml_declaration=True
        )
        stats["updated_svg"] += 1
    else:
        shutil.copy2(source, destination)
        stats["unchanged_svg"] += 1

    assert geometry(ET.parse(destination).getroot()) == before

    if editable == 0:
        issues.append((str(relative), "TEXT_NOT_EDITABLE"))

    stats["changed_labels"] += changed

    for fmt in ("svg", "png", "pdf"):

        target = destination.with_suffix("." + fmt)
        original = source.with_suffix("." + fmt)

        if fmt != "svg":

            if changed == 0 and original.exists():
                shutil.copy2(original, target)

            else:
                target.unlink(missing_ok=True)

                command = [
                    str(INK),
                    str(destination),
                    f"--export-type={fmt}",
                    f"--export-filename={target}"
                ]

                if fmt == "png":
                    command.append("--export-dpi=600")

                run = subprocess.run(
                    command,
                    capture_output=True,
                    timeout=120
                )

                if run.returncode != 0 or not target.exists():
                    issues.append((
                        str(relative),
                        f"EXPORT_FAILED_{fmt.upper()}"
                    ))
                    continue

        if fmt == "png":
            with Image.open(target) as im:
                dpi = im.info.get("dpi", (0, 0))

                if any(abs(x - 600) > 2 for x in dpi):
                    issues.append((
                        str(relative),
                        "PNG_DPI_REVIEW"
                    ))

                im.verify()

        elif fmt == "pdf":
            assert target.read_bytes().startswith(b"%PDF-")

        stats[fmt] += 1

        catalog.append({
            "language": lang,
            "figure": str(relative),
            "format": fmt,
            "path": str(target),
            "changed_labels": changed,
            "sha256": sha(target)
        })

    if i % 25 == 0:
        print(f"Processed: {i}/{len(files)}", flush=True)

df = pd.DataFrame(catalog)

df.to_csv(
    OUT / "figure_catalog.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    mapping,
    columns=["language", "figure", "original", "compact"]
).to_csv(
    OUT / "figure_label_mapping.csv",
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(
    issues,
    columns=["figure", "issue"]
).to_csv(
    OUT / "figure_issues.csv",
    index=False,
    encoding="utf-8-sig"
)

for lang in ("LT", "EN"):

    cards = []

    for row in catalog:

        if row["language"] != lang or row["format"] != "png":
            continue

        p = Path(row["path"])
        title = html.escape(row["figure"])

        cards.append(
            f'<section><h3>{title}</h3>'
            f'<a href="{p.as_uri()}">'
            f'<img src="{p.as_uri()}" loading="lazy">'
            f'</a></section>'
        )

    page = """
    <!DOCTYPE html>
    <html>
    <head>
    <meta charset="UTF-8">
    <style>
    body {font-family:Arial;background:#f1f5f9;padding:24px;}
    main {display:grid;grid-template-columns:repeat(auto-fit,minmax(500px,1fr));gap:20px;}
    section {background:white;padding:20px;border-radius:8px;}
    img {width:100%;height:auto;}
    h3 {font-size:15px;overflow-wrap:anywhere;}
    </style>
    </head>
    <body>
    """

    page += f"<h1>V2-V6 | {lang} | {len(cards)}</h1>"
    page += '<a href="gallery_LT.html">LT</a> | '
    page += '<a href="gallery_EN.html">EN</a>'
    page += "<main>" + "".join(cards) + "</main></body></html>"

    (OUT / f"gallery_{lang}.html").write_text(
        page,
        encoding="utf-8"
    )

for p, digest in original_hashes.items():
    assert sha(p) == digest, p

for name, digest in report["artifacts"].items():
    assert sha(TERM / name) == digest, name

assert sha(lock) == report["final_method_lock_sha256"]

summary = {
    "source_svg_files": len(files),
    "statistics": dict(stats),
    "total_output_files": len(catalog),
    "issues": len(issues),
    "original_results_preserved": True,
    "visual_review_completed": False,
    "formula_semantics_verified": False
}

(OUT / "historical_figure_report.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

print("\n[RESULTS]")
print("Updated SVG:", stats["updated_svg"])
print("Unchanged SVG:", stats["unchanged_svg"])
print("Changed labels:", stats["changed_labels"])
print("SVG:", stats["svg"])
print("PNG:", stats["png"])
print("PDF:", stats["pdf"])
print("Total files:", len(catalog))
print("Issues:", len(issues))

if issues:
    print(Counter(issue for _, issue in issues))

print("\nOriginal results: PASS")
print("Terminology integrity: PASS")
print("Final V7 method lock: PASS")
print("Visual review: PENDING")
print("Output:", OUT)
print("=" * 65)

webbrowser.open((OUT / "gallery_LT.html").as_uri())
