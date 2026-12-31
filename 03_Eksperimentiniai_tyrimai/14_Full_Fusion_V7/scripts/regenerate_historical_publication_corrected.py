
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
import ast
import json
import hashlib
import subprocess
import sys
import time
import html
import pandas as pd
START = time.time()
V7 = Path(__file__).resolve().parents[1]
OUT = V7 / 'results/publication_quality/V2_V6'
WORK = OUT / 'workspace'
LOGS = OUT / 'logs'
LOGS.mkdir(parents=True, exist_ok=True)
PLAN = json.loads((OUT / 'historical_regeneration_plan.json').read_text(encoding='utf-8-sig'))
REPORT = json.loads((OUT / 'historical_workspace_report.json').read_text(encoding='utf-8-sig'))
SRC = Path(PLAN['source'])

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify_originals():
    for path, digest in PLAN['protected_files'].items():
        p = Path(path)
        assert p.is_file() and sha(p) == digest, str(p)
    for item in PLAN['generators']:
        assert sha(Path(item['path'])) == item['sha256']
verify_originals()
STYLE = V7 / 'scripts/scientific_plot_style.py'
assert STYLE.is_file(), STYLE
WORKER = OUT / 'historical_plot_worker.py'
worker_code = '\nfrom pathlib import Path\nimport sys\nimport os\nimport runpy\nimport json\nimport re\nimport textwrap\n\nimport matplotlib\nmatplotlib.use("Agg")\n\nimport matplotlib.pyplot as plt\nfrom matplotlib.figure import Figure\nfrom matplotlib.text import Text\nfrom matplotlib.ticker import FixedLocator, FixedFormatter\nfrom matplotlib.ticker import ScalarFormatter, FuncFormatter\nfrom matplotlib.container import BarContainer\nfrom matplotlib.lines import Line2D\n\nimport numpy as np\nimport pandas as pd\n\nWORK = Path(sys.argv[1]).resolve()\nGENERATOR = Path(sys.argv[2]).resolve()\nV7 = Path(sys.argv[3]).resolve()\nMANIFEST = Path(sys.argv[4]).resolve()\n\nsys.path.insert(0, str(V7 / "scripts"))\n\nfrom scientific_plot_style import compact_model\n\nplt.rcParams.update({\n    "font.family": "DejaVu Sans",\n    "font.size": 10,\n    "axes.titlesize": 13,\n    "axes.titleweight": "bold",\n    "axes.labelsize": 11,\n    "xtick.labelsize": 10,\n    "ytick.labelsize": 10,\n    "legend.fontsize": 9,\n    "legend.frameon": False,\n    "figure.facecolor": "white",\n    "savefig.facecolor": "white",\n    "savefig.dpi": 600,\n    "pdf.fonttype": 42,\n    "svg.fonttype": "none"\n})\n\nregistry = pd.read_csv(\n    V7 / "results/scientific_terminology/universal/final/terminology_registry.csv",\n    dtype=str\n).fillna("")\n\nmaps = {"LT": {}, "EN": {}}\n\nfor lang in maps:\n\n    col = "plot_label_" + lang.lower()\n\n    for technical_id, rows in registry.groupby("technical_id"):\n\n        values = {\n            x.strip()\n            for x in rows[col]\n            if x.strip()\n        }\n\n        if len(values) == 1:\n            maps[lang][technical_id] = next(iter(values))\n\nCOMMON = {\n    "FUSION_V6_STANDARD": "V6",\n    "MIX_G_CONTROL": "MIX-G",\n    "MIX_G": "MIX-G"\n}\n\nMETRICS = {\n    "accuracy": ("Tikslumas", "Accuracy", "#0072B2"),\n    "sensitivity": ("Jautrumas", "Sensitivity", "#009E73"),\n    "specificity": ("Specifiškumas", "Specificity", "#E69F00"),\n    "f1": ("F1", "F1", "#A65E9A"),\n    "roc_auc": ("ROC-AUC", "ROC-AUC", "#56B4E9"),\n    "balanced_accuracy": ("Subalansuotas tikslumas", "Balanced accuracy", "#344E80"),\n    "precision": ("PPV", "Precision", "#64748B"),\n    "fp": ("FP", "FP", "#E69F00"),\n    "fn": ("FN", "FN", "#C43C39")\n}\n\ndef metric_key(value):\n\n    s = str(value).strip().lower()\n\n    aliases = {\n        "acc.": "accuracy",\n        "acc": "accuracy",\n        "sens.": "sensitivity",\n        "sens": "sensitivity",\n        "spec.": "specificity",\n        "spec": "specificity",\n        "f1 score": "f1",\n        "f1 rodiklis": "f1",\n        "roc-auc": "roc_auc",\n        "ba": "balanced_accuracy",\n        "ppv": "precision"\n    }\n\n    if s in aliases:\n        return aliases[s]\n\n    for key, values in METRICS.items():\n\n        if s in {\n            key,\n            values[0].lower(),\n            values[1].lower()\n        }:\n            return key\n\n    return None\n\ndef label(value, lang):\n\n    s = str(value).strip()\n\n    if not s:\n        return s\n\n    if s in COMMON:\n        return COMMON[s]\n\n    key = metric_key(s)\n\n    if key:\n        return METRICS[key][0 if lang == "LT" else 1]\n\n    compact = compact_model(s)\n\n    if compact != s:\n        return compact\n\n    m = re.fullmatch(\n        r"(K[1-6])(?:\\s*[-–—:]\\s*.+)?",\n        s\n    )\n\n    if m:\n        return m.group(1)\n\n    m = re.fullmatch(r"V6\\s*[-–—:].+", s)\n\n    if m:\n        return "V6"\n\n    mapped = maps[lang].get(s, s)\n\n    return mapped\n\ndef title_text(value, lang):\n\n    s = label(value, lang)\n\n    replacements = {\n        "evaluation_group=":\n            "Vertinimo grupė: " if lang == "LT" else "Evaluation group: ",\n        "evaluation_type=":\n            "Vertinimo tipas: " if lang == "LT" else "Evaluation type: ",\n        "positive=":\n            "Teigiami: " if lang == "LT" else "Positive: ",\n        "negative=":\n            "Neigiami: " if lang == "LT" else "Negative: ",\n        "threshold=":\n            "Slenkstis: " if lang == "LT" else "Threshold: "\n    }\n\n    for old, new in replacements.items():\n        s = s.replace(old, new)\n\n    s = s.replace(" | ", " · ")\n\n    return "\\n".join(\n        textwrap.wrap(\n            s,\n            width=75,\n            break_long_words=False,\n            break_on_hyphens=False\n        )\n    )\n\n# =====================================================\n# 2. PYTHON-LEVEL WRITE GUARD\n# =====================================================\n\ndef allowed(path):\n\n    if isinstance(path, int):\n        return True\n\n    try:\n        p = Path(os.fsdecode(path)).resolve()\n    except (TypeError, ValueError):\n        return False\n\n    return (\n        p == WORK\n        or WORK in p.parents\n        or p == MANIFEST\n    )\n\ndef guard(event, args):\n\n    if event == "open":\n\n        path, mode, flags = args\n\n        mode = mode or ""\n        flags = flags or 0\n\n        writing = (\n            any(x in mode for x in "wax+")\n            or bool(flags & (\n                os.O_WRONLY |\n                os.O_RDWR |\n                os.O_CREAT |\n                os.O_TRUNC |\n                os.O_APPEND\n            ))\n        )\n\n        if writing and not allowed(path):\n            raise PermissionError(\n                "Blocked external write: " + str(path)\n            )\n\n    elif event in {\n        "os.remove", "os.rmdir", "os.mkdir",\n        "os.chmod", "os.utime", "os.truncate"\n    }:\n\n        if not allowed(args[0]):\n            raise PermissionError(\n                "Blocked external modification: " + str(args[0])\n            )\n\n    elif event in {"os.rename", "os.replace"}:\n\n        if not all(allowed(x) for x in args[:2]):\n            raise PermissionError("Blocked external rename")\n\n    elif event in {\n        "subprocess.Popen", "os.system",\n        "os.link", "os.symlink"\n    }:\n        raise PermissionError("Blocked operation: " + event)\n\n# Initialize font rendering before enabling the guard.\n\nfig = plt.figure()\nfig.text(0.5, 0.5, "Font initialization")\nfig.canvas.draw()\nplt.close(fig)\n\nsys.dont_write_bytecode = True\nsys.addaudithook(guard)\n\n# =====================================================\n# 3. FIGURE DESIGN\n# =====================================================\n\ndef prepare(fig, lang):\n\n    fig.canvas.draw()\n\n    for ax in fig.axes:\n\n        if not ax.get_visible():\n            continue\n\n        for axis in [ax.xaxis, ax.yaxis]:\n\n            ticks = axis.get_ticklabels()\n\n            old = [t.get_text() for t in ticks]\n            new = [label(s, lang) for s in old]\n\n            if old != new and len(old) == len(axis.get_ticklocs()):\n\n                axis.set_major_locator(\n                    FixedLocator(axis.get_ticklocs())\n                )\n\n                axis.set_major_formatter(\n                    FixedFormatter(new)\n                )\n\n            elif (\n                lang == "LT"\n                and isinstance(\n                    axis.get_major_formatter(),\n                    ScalarFormatter\n                )\n                and axis.get_scale() == "linear"\n            ):\n\n                axis.set_major_formatter(\n                    FuncFormatter(\n                        lambda x, pos:\n                            f"{x:g}".replace(".", ",")\n                    )\n                )\n\n        ax.set_title(\n            title_text(ax.get_title(), lang),\n            fontsize=12,\n            fontweight="bold",\n            pad=12\n        )\n\n        ax.set_xlabel(\n            label(ax.get_xlabel(), lang),\n            labelpad=10\n        )\n\n        ax.set_ylabel(\n            label(ax.get_ylabel(), lang),\n            labelpad=10\n        )\n\n        ax.tick_params(\n            axis="both",\n            labelsize=10,\n            pad=5\n        )\n\n        for container in ax.containers:\n\n            if isinstance(container, BarContainer):\n\n                key = metric_key(container.get_label())\n\n                if key:\n                    for p in container.patches:\n                        p.set_facecolor(METRICS[key][2])\n\n        for line in ax.lines:\n\n            key = metric_key(line.get_label())\n\n            if key:\n                line.set_color(METRICS[key][2])\n\n        legend = ax.get_legend()\n\n        if legend is not None:\n\n            handles = getattr(\n                legend,\n                "legend_handles",\n                getattr(legend, "legendHandles", [])\n            )\n\n            labels = [\n                label(t.get_text(), lang)\n                for t in legend.get_texts()\n            ]\n\n            if len(handles) == len(labels) and labels:\n\n                for handle, text in zip(handles, labels):\n\n                    key = metric_key(text)\n\n                    if key:\n\n                        color = METRICS[key][2]\n\n                        if hasattr(handle, "set_facecolor"):\n                            handle.set_facecolor(color)\n\n                        if isinstance(handle, Line2D):\n                            handle.set_color(color)\n\n                legend_title = legend.get_title().get_text()\n\n                legend.remove()\n\n                ax.legend(\n                    handles,\n                    labels,\n                    title=label(legend_title, lang) or None,\n                    loc="upper center",\n                    bbox_to_anchor=(0.5, -0.22),\n                    ncol=min(3, len(labels)),\n                    fontsize=9,\n                    frameon=False\n                )\n\n        ax.spines["top"].set_visible(False)\n        ax.spines["right"].set_visible(False)\n\n    for t in fig.findobj(match=Text):\n\n        if t.get_visible():\n\n            t.set_text(label(t.get_text(), lang))\n\n            if t.get_fontweight() == "semibold":\n                t.set_fontweight("bold")\n\n    if fig._suptitle is not None:\n\n        fig._suptitle.set_text(\n            title_text(\n                fig._suptitle.get_text(),\n                lang\n            )\n        )\n\n        fig._suptitle.set_fontsize(14)\n        fig._suptitle.set_fontweight("bold")\n\n    width, height = fig.get_size_inches()\n\n    width = max(width, 8.0)\n    height = max(height, 4.5)\n\n    for ax in fig.axes:\n\n        labels = [\n            t.get_text()\n            for t in ax.get_yticklabels()\n            if t.get_text()\n        ]\n\n        if len(labels) >= 8:\n\n            height = max(\n                height,\n                2.5 + len(labels) * 0.36\n            )\n\n    fig.set_size_inches(width, height)\n\n    try:\n        fig.set_layout_engine("constrained")\n    except Exception:\n        fig.tight_layout(pad=1.5)\n\n    fig.canvas.draw()\n\n# =====================================================\n# 4. AUTOMATIC LAYOUT CHECK\n# =====================================================\n\ndef inspect(fig):\n\n    fig.canvas.draw()\n\n    renderer = fig.canvas.get_renderer()\n\n    items = []\n    issues = []\n\n    for t in fig.findobj(match=Text):\n\n        if not t.get_visible():\n            continue\n\n        if not t.get_text().strip():\n            continue\n\n        if t.axes is not None and not t.axes.get_visible():\n            continue\n\n        b = t.get_window_extent(renderer)\n\n        if b.width > 0 and b.height > 0:\n            items.append((t.get_text(), b))\n\n    for i, (a, ba) in enumerate(items):\n\n        for b, bb in items[i + 1:]:\n\n            w = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)\n            h = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)\n\n            if w <= 2 or h <= 2:\n                continue\n\n            smaller = min(\n                ba.width * ba.height,\n                bb.width * bb.height\n            )\n\n            if smaller and w * h / smaller > 0.15:\n\n                issues.append({\n                    "a": a,\n                    "b": b\n                })\n\n    return issues\n\n# =====================================================\n# 5. EXPORT HOOK\n# =====================================================\n\noriginal_savefig = Figure.savefig\nexports = []\n\ndef savefig(fig, fname, *args, **kwargs):\n\n    target = Path(fname).resolve()\n\n    if not allowed(target):\n        raise PermissionError(\n            "Blocked figure export: " + str(target)\n        )\n\n    parts = [x.upper() for x in target.parts]\n\n    lang = (\n        "LT"\n        if "LT" in parts or "_LT" in target.stem.upper()\n        else "EN"\n    )\n\n    key = (lang, target.stem)\n\n    if getattr(fig, "_historical_style_key", None) != key:\n\n        prepare(fig, lang)\n\n        fig._historical_style_key = key\n\n    issues = inspect(fig)\n\n    kwargs["dpi"] = 600\n    kwargs["bbox_inches"] = "tight"\n    kwargs["pad_inches"] = 0.22\n\n    result = original_savefig(\n        fig, fname, *args, **kwargs\n    )\n\n    exports.append({\n        "path": str(target),\n        "language": lang,\n        "issues": issues\n    })\n\n    return result\n\nFigure.savefig = savefig\n\ntry:\n\n    sys.argv = [str(GENERATOR)]\n\n    runpy.run_path(\n        str(GENERATOR),\n        run_name="__main__"\n    )\n\nfinally:\n\n    Figure.savefig = original_savefig\n\n    MANIFEST.write_text(\n        json.dumps(\n            exports,\n            indent=2,\n            ensure_ascii=False\n        ),\n        encoding="utf-8"\n    )\n'
WORKER.write_text(worker_code, encoding='utf-8')
ORDER = ['generate_dataset_results.py', 'generate_training_dataset_results.py', 'generate_individual_model_results.py', 'generate_mix_scientific_results.py', 'generate_full_fusion_v6_results.py', 'generate_whole_test212_comparison.py', 'generate_paired_statistical_results.py', 'generate_final_paired_statistics.py', 'generate_error_sensitivity_results.py']
records = {r['generator']: r for r in REPORT['generators']}
runs = []
exports = []
print('=' * 65)
print('V7.51.9.4 - HISTORICAL FIGURE REGENERATION')
print('=' * 65)
for name in ORDER:
    item = records[name]
    generator = Path(item['copy'])
    assert sha(generator) == item['copy_sha256']
    log = LOGS / (generator.stem + '.txt')
    manifest = LOGS / (generator.stem + '_exports.json')
    if manifest.exists():
        manifest.unlink()
    start = time.time()
    with log.open('w', encoding='utf-8') as handle:
        result = subprocess.run([sys.executable, str(WORKER), str(WORK), str(generator), str(V7), str(manifest)], cwd=str(_V7_HISTORY), stdout=handle, stderr=subprocess.STDOUT)
    generated = []
    if manifest.exists():
        generated = json.loads(manifest.read_text(encoding='utf-8'))
    exports.extend(generated)
    status = 'PASS' if result.returncode == 0 else 'FAILED'
    runs.append({'generator': name, 'status': status, 'exports': len(generated), 'log': str(log), 'seconds': round(time.time() - start, 2)})
    print(name, '|', status, '| Exports:', len(generated))
    if result.returncode != 0:
        lines = log.read_text(encoding='utf-8', errors='replace').splitlines()
        for line in lines[-3:]:
            print(' ', line[:180])
    verify_originals()
tables = []
for p in SRC.rglob('*.csv'):
    if 'tables' not in p.relative_to(SRC).parts:
        continue
    target = WORK / p.relative_to(SRC)
    status = 'MISSING'
    if target.exists():
        status = 'IDENTICAL' if sha(p) == sha(target) else 'DIFFERENT_REVIEW_REQUIRED'
    tables.append({'table': str(p.relative_to(SRC)), 'status': status})
pd.DataFrame(tables).to_csv(OUT / 'historical_table_regression.csv', index=False, encoding='utf-8-sig')
exported = {str(Path(r['path']).resolve()) for r in exports}
figures = []
for p in SRC.rglob('*'):
    if not p.is_file():
        continue
    if p.suffix.lower() not in {'.png', '.svg', '.pdf'}:
        continue
    target = WORK / p.relative_to(SRC)
    if not target.exists():
        status = 'MISSING'
    elif str(target.resolve()) in exported:
        status = 'REGENERATED'
    else:
        status = 'ORIGINAL_COPY_NOT_REGENERATED'
    figures.append({'figure': str(p.relative_to(SRC)), 'format': p.suffix.lower(), 'status': status})
pd.DataFrame(figures).to_csv(OUT / 'historical_figure_coverage.csv', index=False, encoding='utf-8-sig')
issues = set()
for r in exports:
    p = Path(r['path'])
    for issue in r['issues']:
        issues.add((str(p.relative_to(WORK).with_suffix('')), *sorted([issue['a'], issue['b']])))
pd.DataFrame(sorted(issues), columns=['figure', 'text_a', 'text_b']).to_csv(OUT / 'historical_layout_issues.csv', index=False, encoding='utf-8-sig')
for lang in ['LT', 'EN']:
    cards = []
    for r in figures:
        if r['format'] != '.png':
            continue
        p = WORK / r['figure']
        if not p.exists():
            continue
        is_lt = 'LT' in [x.upper() for x in p.parts] or '_LT' in p.stem.upper()
        if is_lt != (lang == 'LT'):
            continue
        relative = p.relative_to(OUT).as_posix()
        cards.append('<section><h2>' + html.escape(r['figure']) + '</h2><p>' + html.escape(r['status']) + '</p><img loading="lazy" src="' + html.escape(relative, quote=True) + '"></section>')
    page = '\n<!doctype html>\n<html>\n<meta charset="utf-8">\n<style>\nbody {\n    font-family: Arial, sans-serif;\n    background: #edf0f3;\n    margin: 30px;\n}\nsection {\n    background: white;\n    padding: 25px;\n    margin: 25px auto;\n    max-width: 1200px;\n}\nimg {\n    width: 100%;\n    height: auto;\n}\nh2 {\n    font-size: 16px;\n}\np {\n    color: #64748b;\n    font-size: 13px;\n}\n</style>\n<body>\n<h1>Historical scientific figure review</h1>\n' + '\n'.join(cards) + '</body></html>'
    (OUT / f'gallery_{lang}.html').write_text(page, encoding='utf-8')
verify_originals()
coverage = Counter((r['status'] for r in figures))
table_status = Counter((r['status'] for r in tables))
summary = {'generator_runs': runs, 'figure_coverage': dict(coverage), 'table_regression': dict(table_status), 'unique_layout_flags': len(issues), 'original_integrity': 'PASS', 'visual_review': 'PENDING', 'semantic_review': 'PARTIAL'}
(OUT / 'historical_publication_report.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding='utf-8')
print('-' * 65)
print('Generators passed:', sum((r['status'] == 'PASS' for r in runs)))
print('Generators failed:', sum((r['status'] == 'FAILED' for r in runs)))
print('Original figure files:', len(figures))
print('Regenerated:', coverage['REGENERATED'])
print('Original copies:', coverage['ORIGINAL_COPY_NOT_REGENERATED'])
print('Missing figures:', coverage['MISSING'])
print('Identical tables:', table_status['IDENTICAL'])
print('Different tables:', table_status['DIFFERENT_REVIEW_REQUIRED'])
print('Missing tables:', table_status['MISSING'])
print('Unique layout flags:', len(issues))
print('Original integrity: PASS')
print('Visual review: PENDING')
print('Elapsed seconds:', round(time.time() - START, 2))
print('Output:', OUT)
print('=' * 65)