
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
from collections import defaultdict
import hashlib
import json
import ast
import re
import runpy
import sys
import time
import textwrap
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.text import Text
from matplotlib.ticker import FixedLocator, FixedFormatter
from matplotlib.ticker import FuncFormatter, ScalarFormatter
import pandas as pd
START = time.time()
V7 = Path(__file__).resolve().parents[1]
ORIGINAL = V7 / 'results/final_scientific_results'
OUT = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas/Full_Fusion_V7_Experimental/results/publication_quality/V7_professional'))
TERM = V7 / 'results/scientific_terminology/universal/final'
SOURCE = V7 / 'scripts/generate_v7_final_scientific_results.py'
LOCK = V7 / 'results/final_method_selection/full_fusion_v7_final_method_lock.json'
OUT.mkdir(parents=True, exist_ok=True)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
protected = {p: sha(p) for p in ORIGINAL.rglob('*') if p.is_file()}
for p in TERM.rglob('*'):
    if p.is_file():
        protected[p] = sha(p)
protected[SOURCE] = sha(SOURCE)
protected[LOCK] = sha(LOCK)
print('=' * 65)
print('V7.51.8.4 - PUBLICATION QUALITY FIGURES')
print('=' * 65)
print('Protected files:', len(protected))
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 13, 'axes.titleweight': 'bold', 'axes.labelsize': 11, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9, 'legend.frameon': False, 'axes.linewidth': 0.8, 'axes.axisbelow': True, 'figure.facecolor': 'white', 'savefig.facecolor': 'white', 'savefig.dpi': 600, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
registry = pd.read_csv(TERM / 'terminology_registry.csv', dtype=str).fillna('')
maps = {'LT': {}, 'EN': {}}
ambiguous = []
for lang in ['LT', 'EN']:
    col = 'plot_label_' + lang.lower()
    for technical_id, rows in registry.groupby('technical_id'):
        values = {x.strip() for x in rows[col] if x.strip()}
        if len(values) == 1:
            maps[lang][technical_id] = next(iter(values))
        elif len(values) > 1:
            ambiguous.append({'language': lang, 'technical_id': technical_id, 'possible_labels': sorted(values)})
COMMON = {'FUSION_V6_STANDARD': 'V6', 'MIX_G': 'MIX-G', 'MIX_G_CONTROL': 'MIX-G', 'A_CLASSIFIER': 'A', 'B_DETECTOR': 'B', 'AB_CLASSIFIER_DETECTOR': 'AB', 'ABC_ANATOMY': 'ABC', 'ABCD_FULL': 'ABCD', 'LOGISTIC_L1': 'LR (L1)', 'LOGISTIC_L2': 'LR (L2)', 'HIST_GRADIENT_BOOSTING': 'HGB', 'GRADIENT_BOOSTING': 'GB', 'RANDOM_FOREST': 'RF', 'EXTRA_TREES': 'ET'}
METRICS = {'accuracy': ('Tikslumas', 'Accuracy'), 'sensitivity': ('Jautrumas', 'Sensitivity'), 'specificity': ('Specifiškumas', 'Specificity'), 'precision': ('PPV', 'Precision'), 'balanced_accuracy': ('BA', 'BA'), 'f1': ('F1', 'F1'), 'roc_auc': ('ROC-AUC', 'ROC-AUC'), 'pr_auc': ('PR-AUC', 'PR-AUC'), 'source_macro_f1': ('Šaltinių F1 vidurkis', 'Mean source-level F1')}

def standardize(value, lang):
    s = str(value).strip()
    if not s:
        return s
    candidate = re.fullmatch('(K[1-6])(?:\\\\s*[-–—:]\\\\s*.+)?', s)
    if candidate:
        return candidate.group(1)
    extra = {'Lūžių nepraleidimo prioritetas': 'Lūžių aptikimo\\nprioritetas', 'Vienodi kriterijų svoriai': 'Vienodi\\nsvoriai', 'Visos sistemos veiksmingumo prioritetas': 'Visos sistemos\\nprioritetas', 'Diagnostinio balanso prioritetas': 'Diagnostinis\\nbalansas', 'Fracture detection safety priority': 'Fracture detection\\npriority', 'Equal criterion weights': 'Equal\\nweights', 'Full-system performance priority': 'Full-system\\npriority', 'Diagnostic balance priority': 'Diagnostic\\nbalance', 'CONTROL / MIX_G_CONTROL': 'MIX-G', 'Control / MIX-G': 'MIX-G'}
    if s in extra:
        return extra[s]
    if s in COMMON:
        return COMMON[s]
    if s.lower() in METRICS:
        return METRICS[s.lower()][0 if lang == 'LT' else 1]
    if lang == 'LT':
        short_metrics = {'Acc.': 'Tikslumas', 'Sens.': 'Jautrumas', 'Spec.': 'Specifiškumas', 'Source Macro F1': 'Šaltinių F1 vidurkis'}
        if s in short_metrics:
            return short_metrics[s]
    candidate = re.fullmatch('V7_K([1-6])(?:_.*)?', s)
    if candidate:
        return 'K' + candidate.group(1)
    parts = re.split('\\s+(?:/|\\+)\\s+', s)
    if len(parts) == 2 and all((p in COMMON for p in parts)):
        return ' + '.join((COMMON[p] for p in parts))
    model = re.fullmatch('(V[2-7][A-Za-z]?)_(DenseNet161|DenseNet|ConvNeXtTiny|EfficientNetV2S|ResNet50|SwinTiny)(?:_([A-Z]))?', s)
    if model:
        version, architecture, variant = model.groups()
        architecture = {'DenseNet161': 'DenseNet161', 'DenseNet': 'DenseNet', 'ConvNeXtTiny': 'ConvNeXt-T', 'EfficientNetV2S': 'EffNetV2-S', 'ResNet50': 'ResNet50', 'SwinTiny': 'Swin-T'}[architecture]
        suffix = version + ('-' + variant if variant else '')
        return f'{architecture} ({suffix})'
    mapped = maps[lang].get(s, s)
    final_labels = {'Lūžių nepraleidimo prioritetas': 'Lūžių aptikimas', 'Lūžių aptikimo prioritetas': 'Lūžių aptikimas', 'Vienodi kriterijų svoriai': 'Vienodi svoriai', 'Visos sistemos veiksmingumo prioritetas': 'Visa sistema', 'Diagnostinio balanso prioritetas': 'Diagnostinis balansas', 'Fracture detection safety priority': 'Fracture safety', 'Equal criterion weights': 'Equal weights', 'Full-system performance priority': 'Full system', 'Diagnostic balance priority': 'Diagnostic balance'}
    normalized = ' '.join(mapped.split())
    return final_labels.get(normalized, mapped)

def active_texts(fig):
    texts = []
    seen = set()
    for t in fig.findobj(match=Text):
        if id(t) in seen:
            continue
        seen.add(id(t))
        if not t.get_visible() or not t.get_text().strip():
            continue
        if t.axes is not None and (not t.axes.get_visible()):
            continue
        texts.append(t)
    return texts

def inspect(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    issues = []
    items = []
    for t in active_texts(fig):
        b = t.get_window_extent(renderer)
        if b.width <= 0 or b.height <= 0:
            continue
        items.append((t.get_text(), b))
    for i, (a, ba) in enumerate(items):
        for b, bb in items[i + 1:]:
            w = min(ba.x1, bb.x1) - max(ba.x0, bb.x0)
            h = min(ba.y1, bb.y1) - max(ba.y0, bb.y0)
            if w <= 2 or h <= 2:
                continue
            smaller = min(ba.width * ba.height, bb.width * bb.height)
            if smaller and w * h / smaller > 0.15:
                issues.append({'type': 'POSSIBLE_TEXT_OVERLAP', 'a': a, 'b': b})
    return issues

def prepare(fig, lang):
    fig.canvas.draw()
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for axis in [ax.xaxis, ax.yaxis]:
            labels = axis.get_ticklabels()
            old = [t.get_text() for t in labels]
            new = [standardize(s, lang) for s in old]
            if old != new and len(old) == len(axis.get_ticklocs()):
                axis.set_major_locator(FixedLocator(axis.get_ticklocs()))
                axis.set_major_formatter(FixedFormatter(new))
            elif lang == 'LT':
                formatter = axis.get_major_formatter()
                if isinstance(formatter, ScalarFormatter) and (not axis.get_scale() == 'log'):
                    axis.set_major_formatter(FuncFormatter(lambda x, pos: f'{x:g}'.replace('.', ',')))
        ax.xaxis.labelpad = 9
        ax.yaxis.labelpad = 9
        ax.tick_params(axis='both', labelsize=9, pad=4)
        title = ax.get_title()
        if title:
            title = standardize(title, lang)
            title = '\n'.join(textwrap.wrap(title, width=65, break_long_words=False, break_on_hyphens=False))
            ax.set_title(title, fontsize=12, fontweight='bold', pad=12)
    for t in active_texts(fig):
        old = t.get_text()
        new = standardize(old, lang)
        if new != old:
            t.set_text(new)
        if t.get_fontweight() == 'semibold':
            t.set_fontweight('bold')
    if fig._suptitle is not None:
        title = fig._suptitle.get_text()
        fig._suptitle.set_text('\n'.join(textwrap.wrap(title, width=75, break_long_words=False, break_on_hyphens=False)))
        fig._suptitle.set_fontsize(14)
        fig._suptitle.set_fontweight('bold')
    width, height = fig.get_size_inches()
    if width < 7:
        width = 7
    if height < 4:
        height = 4
    for ax in fig.axes:
        labels = [t.get_text() for t in ax.get_yticklabels() if t.get_text()]
        if len(labels) >= 8:
            height = max(height, 2.0 + len(labels) * 0.34)
    fig.set_size_inches(width, height)
    try:
        fig.set_layout_engine('constrained')
    except Exception:
        fig.tight_layout(pad=1.5)
    fig.canvas.draw()
source = SOURCE.read_text(encoding='utf-8-sig')
tree = ast.parse(source)

class RedirectOutput(ast.NodeTransformer):

    def __init__(self):
        self.changed = 0

    def visit_Assign(self, node):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == 'OUT':
                node.value = ast.Call(func=ast.Name(id='Path', ctx=ast.Load()), args=[ast.Constant(str(OUT))], keywords=[])
                self.changed += 1
                break
        return node
redirect = RedirectOutput()
tree = redirect.visit(tree)
ast.fix_missing_locations(tree)
assert redirect.changed == 1, ('Unexpected number of OUT assignments:', redirect.changed)
copy = V7 / 'scripts/generate_v7_publication_copy.py'
copy.write_text(ast.unparse(tree), encoding='utf-8')
import shutil
for p in ORIGINAL.iterdir():
    if p.is_file() and p.suffix.lower() in {'.csv', '.json'}:
        shutil.copy2(p, OUT / p.name)
original_savefig = Figure.savefig
reports = []
prepared = set()
import numpy as np
from matplotlib.container import BarContainer
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
METRIC_COLORS = {'accuracy': '#0072B2', 'sensitivity': '#009E73', 'specificity': '#E69F00', 'f1': '#A65E9A', 'roc_auc': '#56B4E9', 'balanced_accuracy': '#344E80', 'precision': '#64748B', 'positive_e2e': '#D55E00', 'fp': '#E69F00', 'fn': '#C43C39', 'tp': '#009E73', 'tn': '#0072B2'}

def identify_metric(label):
    s = str(label).lower().strip()
    s = s.replace('-', ' ').replace('_', ' ')
    if s in {'fp', 'fn', 'tp', 'tn'}:
        return s
    if 'klaidingai teigiam' in s or 'false positive' in s:
        return 'fp'
    if 'klaidingai neigiam' in s or 'false negative' in s:
        return 'fn'
    if 'teigiam' in s and 'e2e' in s:
        return 'positive_e2e'
    if 'positive' in s and 'e2e' in s:
        return 'positive_e2e'
    if 'subalansuot' in s or 'balanced accuracy' in s:
        return 'balanced_accuracy'
    if s == 'ba':
        return 'balanced_accuracy'
    if 'jautrum' in s or 'sensitivity' in s:
        return 'sensitivity'
    if 'specifi' in s:
        return 'specificity'
    if 'roc' in s and 'auc' in s:
        return 'roc_auc'
    if 'f1' in s:
        return 'f1'
    if 'precision' in s or s == 'ppv':
        return 'precision'
    if 'tikslum' in s or 'accuracy' in s:
        return 'accuracy'
    return None

def format_number(value, lang, decimals=2):
    result = f'{value:.{decimals}f}'
    if lang == 'LT':
        result = result.replace('.', ',')
    return result

def compact_final_label(value, lang):
    s = str(value).strip()
    if re.fullmatch('V6\\\\s*[-–—:].+', s):
        return 'V6'
    replacements = {'E2E Macro F1': 'E2E makro F1', 'E2E tikslumas': 'Tikslumas', 'E2E subalansuotas tikslumas': 'Subalansuotas tikslumas', 'Teigiamų atvejų E2E': 'Teigiamų atvejų tikslumas'}
    if lang == 'LT':
        return replacements.get(s, s)
    return s

def convert_ranked_bars(ax, lang):
    containers = [c for c in ax.containers if isinstance(c, BarContainer)]
    if len(containers) != 1:
        return False
    container = containers[0]
    if getattr(container, 'orientation', None) != 'horizontal':
        return False
    if getattr(container, 'errorbar', None) is not None:
        return False
    bars = list(container.patches)
    if len(bars) < 4:
        return False
    values = np.asarray([p.get_width() for p in bars], dtype=float)
    if not np.all(np.isfinite(values)):
        return False
    if not all((abs(p.get_x()) < 1e-10 for p in bars)):
        return False
    positions = np.asarray([p.get_y() + p.get_height() / 2 for p in bars])
    if len(np.unique(positions)) != len(positions):
        return False
    minimum = float(values.min())
    maximum = float(values.max())
    spread = maximum - minimum
    if minimum < 0:
        return False
    if maximum > 1.001 and maximum <= 100.001:
        unit = 100.0
        decimals = 2
    elif maximum <= 1.001:
        unit = 1.0
        decimals = 4
    else:
        return False
    if spread > 0.12 * unit:
        return False
    if minimum < 0.5 * unit:
        return False
    for p in bars:
        p.set_visible(False)
    margin = max(spread * 0.12, unit * 0.002)
    left = max(0.0, minimum - margin)
    right = maximum + margin * 4
    ax.set_xlim(left, right)
    ax.scatter(values, positions, s=38, color='#0072B2', edgecolors='white', linewidths=0.65, zorder=5)
    ax.grid(axis='x', linestyle='--', linewidth=0.65, alpha=0.25)
    ax.grid(axis='y', linestyle='-', linewidth=0.4, alpha=0.12)
    for value, y in zip(values, positions):
        ax.annotate(format_number(value, lang, decimals), xy=(value, y), xytext=(7, 0), textcoords='offset points', ha='left', va='center', fontsize=9, color='#263746', annotation_clip=False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, pos: format_number(x, lang, 2 if unit == 100 else 3)))
    xlabel = ax.get_xlabel()
    note = 'Padidintas ašies intervalas' if lang == 'LT' else 'Expanded view of score differences'
    ax.set_xlabel(xlabel + '\\n' + note, labelpad=9)
    fig = ax.figure
    w, h = fig.get_size_inches()
    fig.set_size_inches(max(w, 9.0), max(h, 2.0 + len(values) * 0.3))
    return True

def move_legend(ax):
    legend = ax.get_legend()
    if legend is None:
        return
    labels = [t.get_text() for t in legend.get_texts()]
    handles = getattr(legend, 'legend_handles', None)
    if handles is None:
        handles = getattr(legend, 'legendHandles', None)
    if handles is None:
        return
    handles = list(handles)
    if len(handles) != len(labels):
        return
    title = legend.get_title().get_text()
    legend.remove()
    columns = min(3, max(1, len(labels)))
    ax.legend(handles, labels, title=title or None, loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=columns, fontsize=9, frameon=False, borderaxespad=0, columnspacing=1.3, handletextpad=0.5, handlelength=1.7, labelspacing=0.8)

def apply_professional_design(fig, lang, target):
    key = (lang, Path(target).stem)
    if getattr(fig, '_professional_design_key', None) == key:
        return
    fig._professional_design_key = key
    name = Path(target).stem.lower()
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for axis in [ax.xaxis, ax.yaxis]:
            labels = axis.get_ticklabels()
            old = [t.get_text() for t in labels]
            new = [compact_final_label(x, lang) for x in old]
            if old != new and len(old) == len(axis.get_ticklocs()):
                axis.set_major_locator(FixedLocator(axis.get_ticklocs()))
                axis.set_major_formatter(FixedFormatter(new))
        for c in ax.containers:
            if not isinstance(c, BarContainer):
                continue
            metric = identify_metric(c.get_label())
            if metric in METRIC_COLORS:
                for p in c.patches:
                    p.set_facecolor(METRIC_COLORS[metric])
        for line in ax.lines:
            metric = identify_metric(line.get_label())
            if metric in METRIC_COLORS:
                line.set_color(METRIC_COLORS[metric])
        if name.startswith(('01_', '02_')):
            convert_ranked_bars(ax, lang)
        if name.startswith('03_'):
            containers = [c for c in ax.containers if isinstance(c, BarContainer)]
            count = sum((len(c.patches) for c in containers))
            if 0 < count <= 24:
                maximum = max((p.get_height() for c in containers for p in c.patches))
                if maximum > 0:
                    low, high = ax.get_ylim()
                    ax.set_ylim(low, max(high, maximum * 1.12))
                    for c in containers:
                        for p in c.patches:
                            value = p.get_height()
                            if not np.isfinite(value):
                                continue
                            ax.annotate(format_number(value, lang, 2), xy=(p.get_x() + p.get_width() / 2, value), xytext=(0, 4), textcoords='offset points', ha='center', va='bottom', fontsize=8, rotation=90)
                    w, h = fig.get_size_inches()
                    fig.set_size_inches(max(w, 10.5), max(h, 5.5))
        legend = ax.get_legend()
        if legend is not None:
            handles = getattr(legend, 'legend_handles', getattr(legend, 'legendHandles', []))
            for handle, label in zip(handles, legend.get_texts()):
                original = label.get_text()
                metric = identify_metric(original)
                label.set_text(compact_final_label(original, lang))
                if metric in METRIC_COLORS:
                    color = METRIC_COLORS[metric]
                    if hasattr(handle, 'set_facecolor'):
                        handle.set_facecolor(color)
                    if isinstance(handle, Line2D):
                        handle.set_color(color)
            move_legend(ax)
        ax.tick_params(axis='both', labelsize=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    try:
        fig.set_layout_engine('constrained')
    except Exception:
        pass
    fig.canvas.draw()

def publication_savefig(fig, fname, *args, **kwargs):
    target = Path(fname)
    lang = 'LT' if 'LT' in target.parts or '_LT' in target.stem.upper() else 'EN'
    key = (id(fig), lang)
    prepare(fig, lang)
    apply_professional_design(fig, lang, target)
    issues = inspect(fig)
    kwargs['dpi'] = 600
    kwargs['bbox_inches'] = 'tight'
    kwargs['pad_inches'] = 0.2
    target.parent.mkdir(parents=True, exist_ok=True)
    result = original_savefig(fig, fname, *args, **kwargs)
    reports.append({'file': str(target), 'language': lang, 'format': target.suffix.lower(), 'layout_issues': len(issues), 'issues': issues})
    return result
Figure.savefig = publication_savefig
try:
    runpy.run_path(str(copy), run_name='__main__')
finally:
    Figure.savefig = original_savefig
table_checks = []
for p in (ORIGINAL / 'tables').rglob('*.csv'):
    target = OUT / p.relative_to(ORIGINAL)
    identical = target.exists() and sha(p) == sha(target)
    table_checks.append({'table': str(p.relative_to(ORIGINAL)), 'identical': identical})
for p, digest in protected.items():
    assert p.exists() and sha(p) == digest, ('Protected source changed:', str(p))
figures = [p for p in OUT.rglob('*') if p.is_file() and p.suffix.lower() in {'.png', '.svg', '.pdf'}]
from collections import Counter
counts = Counter((p.suffix.lower() for p in figures))
report = {'status': 'GENERATED_PENDING_VISUAL_REVIEW', 'figure_counts': dict(counts), 'export_calls': len(reports), 'layout_flags': sum((x['layout_issues'] for x in reports)), 'table_checks': table_checks, 'protected_files': len(protected), 'original_integrity': 'PASS', 'semantic_review_completed': False, 'figures': reports}
(OUT / 'publication_quality_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
pd.DataFrame(ambiguous).to_csv(OUT / 'ambiguous_terminology.csv', index=False, encoding='utf-8-sig')
pd.DataFrame([{'file': r['file'], 'language': r['language'], 'format': r['format'], 'layout_issues': r['layout_issues']} for r in reports]).to_csv(OUT / 'layout_quality.csv', index=False, encoding='utf-8-sig')
import html
for lang in ['LT', 'EN']:
    paths = [p for p in figures if p.suffix.lower() == '.png' and (lang in p.parts or p.stem.upper().endswith('_' + lang))]
    cards = []
    for p in sorted(paths):
        relative = p.relative_to(OUT).as_posix()
        cards.append('<section><h2>' + html.escape(p.stem) + '</h2><img loading="lazy" src="' + html.escape(relative, quote=True) + '"></section>')
    gallery = '\n<!doctype html>\n<html>\n<meta charset="utf-8">\n<style>\nbody {\n    font-family: Arial, sans-serif;\n    background: #edf0f3;\n    margin: 30px;\n}\nsection {\n    background: white;\n    padding: 25px;\n    margin: 25px auto;\n    max-width: 1200px;\n    border-radius: 8px;\n}\nimg {\n    width: 100%;\n    height: auto;\n}\nh2 {\n    font-size: 17px;\n}\n</style>\n<body>\n<h1>Scientific figure review</h1>\n' + '\n'.join(cards) + '</body></html>'
    (OUT / f'gallery_{lang}.html').write_text(gallery, encoding='utf-8')
print('\n' + '=' * 65)
print('PUBLICATION QUALITY REGENERATION')
print('=' * 65)
for ext, count in sorted(counts.items()):
    print(ext.upper(), ':', count)
print('Total figure files:', len(figures))
print('Scientific tables checked:', len(table_checks))
print('Identical tables:', sum((x['identical'] for x in table_checks)))
print('Layout flags:', report['layout_flags'])
print('Original source integrity: PASS')
print('Visual review: PENDING')
print('Semantic review: PENDING')
print('Elapsed seconds:', round(time.time() - START, 2))
print('Output:', OUT)
print('=' * 65)
if not all((x['identical'] for x in table_checks)):
    raise RuntimeError('Scientific table regression failed')