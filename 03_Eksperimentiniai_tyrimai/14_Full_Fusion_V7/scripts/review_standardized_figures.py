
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
from PIL import Image
import pandas as pd
import html
import json
import webbrowser

V7 = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental'))
ROOT = V7 / "results/standardized_scientific_results/V7_regenerated"
FIG = ROOT / "figures"

report = json.loads(
    (ROOT / "regeneration_report.json").read_text(
        encoding="utf-8-sig"
    )
)

assert report["status"] == "V7_FIGURES_REGENERATED"

css = """
body {
    font-family: Arial, sans-serif;
    background: #f1f5f9;
    color: #172033;
    margin: 0;
    padding: 32px;
}
header {
    max-width: 1500px;
    margin: auto;
}
h1 {
    font-size: 30px;
}
.subtitle {
    color: #64748b;
    margin-bottom: 24px;
}
.grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(520px, 1fr));
    gap: 24px;
    max-width: 1600px;
    margin: 24px auto;
}
.card {
    background: white;
    padding: 22px;
    border-radius: 12px;
    border: 1px solid #dce3eb;
}
.card h3 {
    font-size: 17px;
    margin: 0 0 18px;
}
.card img {
    width: 100%;
    height: auto;
    object-fit: contain;
}
.meta {
    font-size: 12px;
    color: #64748b;
    margin-top: 15px;
}
table {
    border-collapse: collapse;
    background: white;
    width: 100%;
}
td, th {
    padding: 10px 15px;
    border-bottom: 1px solid #e2e8f0;
    text-align: left;
}
th {
    background: #e2e8f0;
}
a {
    color: #1d4ed8;
    text-decoration: none;
}
nav {
    margin: 20px 0;
}
nav a {
    padding: 10px 18px;
    background: white;
    border-radius: 6px;
    margin-right: 12px;
}
"""

rows = []
total = 0

for lang in ("LT", "EN"):

    files = sorted((FIG / lang).glob("*.png"))
    assert len(files) == 25

    definitions = pd.read_csv(
        ROOT / f"method_abbreviations_{lang}.csv"
    )

    cards = []

    for i, p in enumerate(files, 1):

        with Image.open(p) as im:
            w, h = im.size
            dpi = im.info.get("dpi", (0, 0))

        assert abs(dpi[0] - 600) < 2

        svg = p.with_suffix(".svg")
        pdf = p.with_suffix(".pdf")

        assert svg.exists()
        assert pdf.exists()

        title = p.stem.replace("_", " ")
        title = html.escape(title)

        cards.append(f"""
        <section class="card">
            <h3>{title}</h3>
            <a href="{p.as_uri()}" target="_blank">
                <img src="{p.as_uri()}" loading="lazy">
            </a>
            <div class="meta">
                {w} x {h} px | 600 DPI |
                <a href="{svg.as_uri()}">SVG</a> |
                <a href="{pdf.as_uri()}">PDF</a>
            </div>
        </section>
        """)

        rows.append({
            "language": lang,
            "figure": p.name,
            "width_px": w,
            "height_px": h,
            "dpi": round(dpi[0]),
            "visual_review": "PENDING"
        })

        total += 1

    title = (
        "V7 moksliniu grafiku galerija"
        if lang == "LT"
        else "V7 scientific figure gallery"
    )

    page = f"""
    <!DOCTYPE html>
    <html lang="{lang.lower()}">
    <head>
        <meta charset="UTF-8">
        <title>{title}</title>
        <style>{css}</style>
    </head>
    <body>
        <header>
            <h1>{title}</h1>
            <p class="subtitle">
                25 figures | PNG 600 DPI | SVG | PDF
            </p>
            <nav>
                <a href="gallery_LT.html">Lietuviu</a>
                <a href="gallery_EN.html">English</a>
            </nav>
            {definitions.to_html(index=False, escape=True)}
        </header>
        <main class="grid">
            {''.join(cards)}
        </main>
    </body>
    </html>
    """

    page = page.replace(
        "moksliniu grafiku", "mokslinių grafikų"
    ).replace("Lietuviu", "Lietuvių")

    (ROOT / f"gallery_{lang}.html").write_text(
        page,
        encoding="utf-8"
    )

pd.DataFrame(rows).to_csv(
    ROOT / "visual_review_checklist.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 60)
print("V7 SCIENTIFIC FIGURE GALLERY")
print("=" * 60)
print("LT figures: 25")
print("EN figures: 25")
print("Total reviewed technically:", total)
print("PNG resolution: PASS")
print("SVG and PDF availability: PASS")
print("Visual review: PENDING")
print("Gallery:", ROOT / "gallery_LT.html")
print("=" * 60)

webbrowser.open(
    (ROOT / "gallery_LT.html").as_uri()
)
