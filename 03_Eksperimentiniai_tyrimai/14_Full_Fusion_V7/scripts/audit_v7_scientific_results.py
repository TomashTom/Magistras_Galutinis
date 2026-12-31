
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
import hashlib
import json
import html
import pandas as pd
from PIL import Image
import xml.etree.ElementTree as ET

P = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
V7 = P/"Full_Fusion_V7_Experimental"
R = V7/"results"
OUT = R/"final_scientific_results"
QA = OUT/"quality_audit"

QA.mkdir(parents=True,exist_ok=True)

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

print("="*70)
print("V7.51.4 - SCIENTIFIC RESULTS QUALITY AUDIT")
print("="*70)

# 1. Verify original scientific catalogs

report = read_json(
    OUT/"final_scientific_results_report.json"
)

fig_path = OUT/"final_figure_catalog.csv"
table_path = OUT/"final_table_catalog.csv"

assert sha(fig_path)==report["figure_catalog_sha256"]
assert sha(table_path)==report["table_catalog_sha256"]

figures = pd.read_csv(fig_path)
tables = pd.read_csv(table_path)

assert len(figures)==150
assert len(tables)==24
assert figures.figure.nunique()==25

lock_path = (
    R/"final_method_selection/"
    "full_fusion_v7_final_method_lock.json"
)

LOCK_SHA = (
    "500dc9154c7537947fccb5913141fefb7b50a7e5f7d88da35a406940b4cd16bd"
)

assert sha(lock_path)==LOCK_SHA

lock = read_json(lock_path)

print("Scientific catalogs: PASS")
print("Final method lock: PASS")

# 2. Verify all original source tables

inventory = read_json(
    OUT/"scientific_inventory_report.json"
)

source_path = OUT/"scientific_source_catalog.csv"

assert sha(source_path)==inventory["source_catalog_sha256"]

sources = pd.read_csv(source_path)

assert len(sources)==106

for row in sources.itertuples(index=False):
    assert sha(V7/row.relative_path)==row.sha256

print("Original source tables: 106/106 PASS")

# 3. Technical figure audit

records = []

for row in figures.itertuples(index=False):

    path = OUT/row.path

    assert path.is_file(),str(path)
    assert sha(path)==row.sha256,str(path)
    assert path.stat().st_size==row.bytes

    record = {
        "figure":row.figure,
        "language":row.language,
        "format":row.format,
        "path":row.path,
        "bytes":row.bytes,
        "sha256_verified":True,
        "width_px":None,
        "height_px":None,
        "dpi_x":None,
        "dpi_y":None,
        "structure_valid":False
    }

    if row.format=="png":

        with Image.open(path) as im:

            assert im.format=="PNG"

            width,height = im.size
            dpi = im.info.get("dpi",(0,0))

            assert width>=2000
            assert height>=1500

            assert abs(dpi[0]-600)<1
            assert abs(dpi[1]-600)<1

            record.update({
                "width_px":width,
                "height_px":height,
                "dpi_x":dpi[0],
                "dpi_y":dpi[1]
            })

            im.verify()

    elif row.format=="svg":

        root = ET.parse(path).getroot()

        assert root.tag.endswith("svg")

    elif row.format=="pdf":

        raw = path.read_bytes()

        assert raw.startswith(b"%PDF-")
        assert b"%%EOF" in raw[-1024:]

    else:
        raise ValueError(row.format)

    record["structure_valid"] = True

    records.append(record)

audit = pd.DataFrame(records)

assert len(audit)==150
assert audit.structure_valid.all()

for name,group in audit.groupby("figure"):

    expected = {
        (lang,fmt)
        for lang in ["LT","EN"]
        for fmt in ["png","svg","pdf"]
    }

    actual = set(zip(group.language,group.format))

    assert actual==expected,name
    assert len(group)==6

print("\n[1] FIGURE TECHNICAL AUDIT")

for fmt,group in audit.groupby("format"):
    print(fmt.upper(),":",len(group),"/ 50 PASS")

png = audit[audit.format.eq("png")]

print("PNG minimum width:",int(png.width_px.min()))
print("PNG minimum height:",int(png.height_px.min()))
print("PNG DPI: 600 PASS")
print("Bilingual format completeness: PASS")

# 4. Scientific table integrity

for row in tables.itertuples(index=False):

    path = OUT/row.path

    assert sha(path)==row.sha256

    df = pd.read_csv(path)

    assert len(df)==row.rows
    assert len(df.columns)==row.columns

print("\n[2] SCIENTIFIC TABLE AUDIT")
print("Scientific tables: 24/24 PASS")

# 5. Final comparison numerical consistency

comparison = pd.read_csv(
    OUT/"tables/24_final_V6_V7_comparison.csv"
).set_index("metric")

metrics = lock["diagnostic_metrics_TEST1016"]

for metric in [
    "accuracy","sensitivity","specificity",
    "precision","f1","roc_auc",
    "TP","TN","FP","FN"
]:

    assert abs(
        comparison.loc[metric,"V7_K5"]-metrics[metric]
    )<1e-10,metric

for row in comparison.itertuples():

    assert abs(
        row.V7_K5-row.V6-row.difference
    )<1e-10

assert comparison.loc["FP","V7_K5"]==62
assert comparison.loc["FN","V7_K5"]==63

print("Final diagnostic metrics: PASS")
print("V6-V7 differences: PASS")

# 6. Generate visual review galleries

print("\n[3] VISUAL REVIEW GALLERIES")

for lang in ["LT","EN"]:

    selected = figures[
        figures.language.eq(lang)
        &figures.format.eq("png")
    ].sort_values("figure")

    cards = []

    for row in selected.itertuples(index=False):

        image_path = "../"+Path(row.path).as_posix()
        title = html.escape(row.figure)

        cards.append(f"""
        <article>
          <h2>{title}</h2>
          <a href="{image_path}" target="_blank">
            <img src="{image_path}" loading="lazy"
                 alt="{title}">
          </a>
        </article>
        """)

    title = (
        "Full Fusion V7 – moksliniai grafikai"
        if lang=="LT" else
        "Full Fusion V7 – scientific figures"
    )

    note = (
        "25 grafikai. Paspauskite paveikslą, "
        "norėdami atidaryti originalų failą."
        if lang=="LT" else
        "25 figures. Click an image to open "
        "the original file."
    )

    document = f"""
    <!DOCTYPE html>
    <html lang="{lang.lower()}">
    <head>
      <meta charset="utf-8">
      <meta name="viewport"
            content="width=device-width, initial-scale=1">
      <title>{title}</title>
      <style>
        body {{
          font-family: Arial, sans-serif;
          background: #f1f5f9;
          color: #172033;
          margin: 32px;
        }}
        main {{
          display: grid;
          grid-template-columns:
            repeat(auto-fit,minmax(520px,1fr));
          gap: 24px;
        }}
        article {{
          background: white;
          padding: 18px;
          border: 1px solid #dbe2ea;
          border-radius: 8px;
        }}
        h2 {{font-size: 15px;}}
        img {{width:100%;height:auto;}}
        @media(max-width:600px) {{
          main {{grid-template-columns:1fr;}}
          body {{margin:12px;}}
        }}
      </style>
    </head>
    <body>
      <h1>{title}</h1>
      <p>{note}</p>
      <main>
        {''.join(cards)}
      </main>
    </body>
    </html>
    """

    path = QA/f"scientific_gallery_{lang}.html"

    path.write_text(document,encoding="utf-8")

    print(lang,"gallery:",len(selected),"figures")

# 7. Save audit

audit_path = QA/"figure_quality_audit.csv"

audit.to_csv(audit_path,index=False)

assert sha(lock_path)==LOCK_SHA

result = {
    "status":"TECHNICAL_QUALITY_AUDIT_COMPLETE",
    "final_method_lock_sha256":LOCK_SHA,
    "original_source_tables_verified":106,
    "scientific_tables_verified":24,
    "distinct_figures":25,
    "figure_files_verified":150,
    "png_files_verified":50,
    "svg_files_verified":50,
    "pdf_header_eof_checks":50,
    "png_dpi_verified":600,
    "final_diagnostic_metrics_verified":True,
    "comparison_differences_verified":True,
    "visual_galleries":2,
    "human_visual_review_completed":False,
    "source_files_modified":False,
    "model_parameters_modified":False,
    "artifacts":{
        p.name:sha(p)
        for p in [
            audit_path,
            QA/"scientific_gallery_LT.html",
            QA/"scientific_gallery_EN.html"
        ]
    }
}

(QA/"scientific_quality_audit_report.json").write_text(
    json.dumps(result,indent=2),
    encoding="utf-8"
)

print("\n"+"="*70)
print("TECHNICAL QUALITY AUDIT COMPLETE")
print("150 FIGURE FILES VERIFIED")
print("24 SCIENTIFIC TABLES VERIFIED")
print("VISUAL REVIEW GALLERIES READY")
print("HUMAN VISUAL REVIEW PENDING")
print("FINAL V7 METHOD LOCK PRESERVED")
print("="*70)
