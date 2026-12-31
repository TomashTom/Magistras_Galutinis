from pathlib import Path
from collections import defaultdict
import ast
import json
import subprocess
import sys
import hashlib
import pandas as pd

V7 = Path(__file__).resolve().parents[1]

SOURCE = V7 / "scripts/regenerate_publication_quality.py"
TARGET = V7 / "scripts/regenerate_publication_quality_final.py"

PREVIOUS = V7 / "results/publication_quality/V7"
OUT = V7 / "results/publication_quality/V7_final"

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

source_hash = sha(SOURCE)

tree = ast.parse(
    SOURCE.read_text(encoding="utf-8-sig")
)

# =====================================================
# 1. IMPROVED TERMINOLOGY AND LABELS
# =====================================================

patch = '''
    # Recognize already translated candidate names.

    candidate = re.fullmatch(
        r"(K[1-6])(?:\\\\s*[-–—:]\\\\s*.+)?",
        s
    )

    if candidate:
        return candidate.group(1)

    extra = {
        "Lūžių nepraleidimo prioritetas":
            "Lūžių aptikimo\\\\nprioritetas",
        "Vienodi kriterijų svoriai":
            "Vienodi\\\\nsvoriai",
        "Visos sistemos veiksmingumo prioritetas":
            "Visos sistemos\\\\nprioritetas",
        "Diagnostinio balanso prioritetas":
            "Diagnostinis\\\\nbalansas",
        "Fracture detection safety priority":
            "Fracture detection\\\\npriority",
        "Equal criterion weights":
            "Equal\\\\nweights",
        "Full-system performance priority":
            "Full-system\\\\npriority",
        "Diagnostic balance priority":
            "Diagnostic\\\\nbalance",
        "CONTROL / MIX_G_CONTROL":
            "MIX-G",
        "Control / MIX-G":
            "MIX-G"
    }

    if s in extra:
        return extra[s]
'''

patch_nodes = ast.parse(
    "def temporary():\n" + patch
).body[0].body

class Patch(ast.NodeTransformer):

    def __init__(self):
        self.standardize = 0
        self.output = 0

    def visit_FunctionDef(self, node):

        if node.name == "standardize":

            for i, statement in enumerate(node.body):

                if (
                    isinstance(statement, ast.If)
                    and ast.unparse(statement.test) == "not s"
                ):

                    node.body[i + 1:i + 1] = patch_nodes
                    self.standardize += 1
                    break

        return self.generic_visit(node)

    def visit_Assign(self, node):

        if any(
            isinstance(t, ast.Name) and t.id == "OUT"
            for t in node.targets
        ):

            node.value = ast.Call(
                func=ast.Name(
                    id="Path",
                    ctx=ast.Load()
                ),
                args=[ast.Constant(str(OUT))],
                keywords=[]
            )

            self.output += 1

        return self.generic_visit(node)

transformer = Patch()
tree = transformer.visit(tree)
ast.fix_missing_locations(tree)

assert transformer.standardize == 1
assert transformer.output == 1

TARGET.write_text(
    ast.unparse(tree),
    encoding="utf-8"
)

# =====================================================
# 2. REGENERATE ACTUAL FIGURES
# =====================================================

subprocess.run(
    [sys.executable, str(TARGET)],
    check=True
)

# =====================================================
# 3. BILINGUAL METHOD GLOSSARY
# =====================================================

methods = [
    (
        "V6",
        "Pradinis Full Fusion V6 metodas",
        "Original Full Fusion V6 method"
    ),
    (
        "MIX-G",
        "Kontrolinis klasifikatorių ansamblis",
        "Classifier ensemble control"
    ),
    (
        "K1",
        "Adaptyvusis rezultatų svėrimas",
        "Adaptive score weighting"
    ),
    (
        "K2",
        "Detektorių požymiai ir L1 reguliarioji logistinė regresija",
        "Detector features and L1-regularized logistic regression"
    ),
    (
        "K3",
        "Klasifikatorių ir detektorių požymiai bei L2 reguliarioji logistinė regresija",
        "Classifier and detector features with L2-regularized logistic regression"
    ),
    (
        "K4",
        "ABC požymių grupė ir histogramomis pagrįstas gradientinis stiprinimas",
        "ABC feature group with histogram-based gradient boosting"
    ),
    (
        "K5",
        "ABCD požymių grupė ir histogramomis pagrįstas gradientinis stiprinimas",
        "ABCD feature group with histogram-based gradient boosting"
    ),
    (
        "K6",
        "ABCD požymių grupė ir atsitiktinių miškų algoritmas",
        "ABCD feature group with random forest"
    ),
    (
        "A",
        "Klasifikatorių požymiai",
        "Classifier features"
    ),
    (
        "B",
        "Individualių detektorių požymiai",
        "Individual detector features"
    ),
    (
        "AB",
        "Klasifikatorių ir individualių detektorių požymiai",
        "Classifier and individual detector features"
    ),
    (
        "ABC",
        "Klasifikatorių, detektorių, anatominiai ir anatomine informacija papildyti detektorių požymiai",
        "Classifier, detector, anatomical and anatomy-conditioned detector features"
    ),
    (
        "ABCD",
        "ABC požymiai, papildyti Grad-CAM požymiais",
        "ABC features extended with Grad-CAM features"
    ),
    (
        "LR (L1)",
        "L1 reguliarioji logistinė regresija",
        "L1-regularized logistic regression"
    ),
    (
        "LR (L2)",
        "L2 reguliarioji logistinė regresija",
        "L2-regularized logistic regression"
    ),
    (
        "HGB",
        "Histogramomis pagrįstas gradientinis stiprinimas",
        "Histogram-based gradient boosting"
    ),
    (
        "GB",
        "Gradientinis stiprinimas",
        "Gradient boosting"
    ),
    (
        "RF",
        "Atsitiktinių miškų algoritmas",
        "Random forest"
    ),
    (
        "ET",
        "Itin atsitiktinių medžių ansamblis",
        "Extremely randomized trees"
    ),
    (
        "BA",
        "Subalansuotas tikslumas",
        "Balanced accuracy"
    ),
    (
        "PPV",
        "Teigiama prognostinė vertė",
        "Positive predictive value"
    ),
    (
        "E2E",
        "Visos diagnostinės grandinės vertinimas",
        "End-to-end diagnostic pipeline evaluation"
    ),
    (
        "FP",
        "Klaidingai teigiamas rezultatas",
        "False positive"
    ),
    (
        "FN",
        "Klaidingai neigiamas rezultatas",
        "False negative"
    ),
    (
        "TP",
        "Teisingai teigiamas rezultatas",
        "True positive"
    ),
    (
        "TN",
        "Teisingai neigiamas rezultatas",
        "True negative"
    )
]

df = pd.DataFrame(
    methods,
    columns=[
        "abbreviation",
        "definition_LT",
        "definition_EN"
    ]
)

df.to_csv(
    OUT / "method_glossary_LT_EN.csv",
    index=False,
    encoding="utf-8-sig"
)

for lang in ["LT", "EN"]:

    df[[
        "abbreviation",
        f"definition_{lang}"
    ]].to_csv(
        OUT / f"method_glossary_{lang}.csv",
        index=False,
        encoding="utf-8-sig"
    )

# =====================================================
# 4. DEDUPLICATE REMAINING LAYOUT FLAGS
# =====================================================

def load_report(root):

    return json.loads(
        (root / "publication_quality_report.json")
        .read_text(encoding="utf-8-sig")
    )

def unique_issues(report):

    groups = defaultdict(set)

    for item in report["figures"]:

        name = Path(item["file"]).stem
        lang = item["language"]

        for issue in item["issues"]:

            a = issue.get("a", "")
            b = issue.get("b", "")

            groups[(name, lang)].add(
                tuple(sorted([a, b]))
            )

    return groups

before = unique_issues(load_report(PREVIOUS))
after_report = load_report(OUT)
after = unique_issues(after_report)

n_before = sum(map(len, before.values()))
n_after = sum(map(len, after.values()))

rows = []

for (name, lang), issues in sorted(after.items()):

    for a, b in sorted(issues):

        rows.append({
            "figure": name,
            "language": lang,
            "text_a": a,
            "text_b": b
        })

pd.DataFrame(
    rows,
    columns=[
        "figure",
        "language",
        "text_a",
        "text_b"
    ]
).to_csv(
    OUT / "remaining_unique_layout_issues.csv",
    index=False,
    encoding="utf-8-sig"
)

# =====================================================
# 5. FINAL INTEGRITY CHECK
# =====================================================

assert sha(SOURCE) == source_hash

assert len(after_report["table_checks"]) == 24

assert all(
    x["identical"]
    for x in after_report["table_checks"]
)

for ext in [".png", ".svg", ".pdf"]:

    assert after_report["figure_counts"].get(ext) == 50

summary = {
    "figure_files": 150,
    "distinct_figures": 25,
    "identical_scientific_tables": 24,
    "glossary_entries": len(df),
    "affected_figure_versions_before": len(before),
    "affected_figure_versions_after": len(after),
    "unique_layout_flags_before": n_before,
    "unique_layout_flags_after": n_after,
    "original_integrity": "PASS",
    "visual_review": "PENDING",
    "semantic_review": "PARTIAL"
}

(OUT / "final_design_summary.json").write_text(
    json.dumps(summary, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("\n" + "=" * 65)
print("V7.51.8.5 - FINAL DESIGN CHECK")
print("=" * 65)
print("Figure files: 150")
print("Identical scientific tables: 24/24")
print("Bilingual glossary entries:", len(df))
print("Affected versions before:", len(before))
print("Affected versions after:", len(after))
print("Unique layout flags before:", n_before)
print("Unique layout flags after:", n_after)

if n_before:

    reduction = 100 * (n_before - n_after) / n_before

    print("Layout flag reduction:", round(reduction, 2), "%")

for (name, lang), issues in sorted(
    after.items(),
    key=lambda x: -len(x[1])
)[:8]:

    print(name, "| Remaining:", len(issues))

    for a, b in sorted(issues)[:1]:

        print(" ", a[:60], "<->", b[:60])

print("Original integrity: PASS")
print("Visual review: PENDING")
print("Semantic review: PARTIAL")
print("Output:", OUT)
print("=" * 65)
