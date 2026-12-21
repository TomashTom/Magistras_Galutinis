import ast
import gc
import json
import hashlib
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

from PIL import Image

from docx import Document
from docx.shared import Inches, Pt

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"

FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

TEST = FUSION / "final_test_evaluation/TEST515"

EVAL = TEST / "gradcam_evaluation"
METRIC = TEST / "gradcam_final_metrics"
PREP = TEST / "gradcam_preparation"
DET = TEST / "detector_evaluation"

CAM = RESULTS / "gradcam_mix_v1"

OUT = (
    RESULTS / "thesis_results_archive"
    / "final_test_results/TEST515/gradcam"
)

TABLES = OUT / "tables"
FIGURES = OUT / "figures"
FORMULAS = OUT / "mathematical_formulas"
SOURCE = OUT / "original_artifacts"
METHODS = OUT / "methodology"
WORD = OUT / "word_ready"
VISUALS = OUT / "visual_examples"

for path in [
    TABLES, FIGURES, FORMULAS, SOURCE,
    METHODS, WORD, VISUALS
]:
    path.mkdir(parents=True, exist_ok=True)

PRIMARY = "CAM_A"

FROZEN_METHODS = [
    "CAM_A", "CAM_B", "CAM_C", "CAM_D",
    "CAM_E", "CAM_F", "CAM_G"
]

START = time.perf_counter()

print("=" * 75)
print("TEST515 - GRAD-CAM SCIENTIFIC AND MATHEMATICAL ARCHIVE")
print("=" * 75)


def sha(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def verify(item):

    path = Path(item["path"])

    assert path.is_file(), path

    assert sha(path) == item["sha256"], path

    return path


def copy_verified(src, dst):

    dst.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(src, dst)

    assert sha(src) == sha(dst)


def save_table(frame, name, folder=TABLES):

    path = folder / f"{name}.csv"

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    return path


def save_figure(fig, name, folder=FIGURES):

    for extension in ["png", "svg", "pdf"]:

        fig.savefig(

            folder / f"{name}.{extension}",

            dpi=600,

            bbox_inches="tight"
        )

    plt.close(fig)


def unpack(value, archive):

    if isinstance(value, dict):

        if "__npz_array__" in value:

            return archive[value["__npz_array__"]]

        return {

            k: unpack(v, archive)

            for k, v in value.items()
        }

    if isinstance(value, list):

        return [

            unpack(v, archive)

            for v in value
        ]

    return value


# ==================================================
# 1. Verify completed research.
# ==================================================

report_path = (
    METRIC / "final_gradcam_metrics_report.json"
)

report = read_json(report_path)

assert report["status"] == (
    "TEST515_FINAL_GRADCAM_METRICS_COMPLETE"
)

assert report["total_methods"] == 165

assert report["case_metric_rows"] == 84975

assert report["bootstrap_comparison_rows"] == 198

assert not report["new_gpu_inference"]

assert not report["parameter_optimization"]

assert not report["test_based_model_selection"]

lock_path = verify(
    report["fusion_frozen_lock"]
)

lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"


def verify_frozen():

    assert sha(lock_path) == (

        FINAL / "fusion_v6_FROZEN.sha256"

    ).read_text(
        encoding="utf-8-sig"
    ).split()[0]

    verify(lock["configuration"])
    verify(lock["source_code"])

    for component in lock["frozen_components"].values():

        for item in component.values():

            verify(item)

    for item in lock["algorithm_dependencies"].values():

        verify(item)

    for item in lock["model_artifacts"].values():

        verify(item)


verify_frozen()

for item in report["outputs"].values():

    verify(item)

inference_path = verify(
    report["original_inference_report"]
)

inference = read_json(inference_path)

for item in inference["outputs"].values():

    verify(item)

assert inference["individual_heatmaps"] == 77250

assert inference["frozen_method_results"] == 3605

print("Research integrity: PASS")


# ==================================================
# 2. Load measured Grad-CAM results.
# ==================================================

cases = pd.read_csv(

    verify(
        report["outputs"]["all_case_metrics"]
    )
)

summary = pd.read_csv(

    verify(
        report["outputs"]["method_summary"]
    )
)

source_summary = pd.read_csv(

    verify(
        report["outputs"]["source_specific_summary"]
    )
)

algorithm_summary = pd.read_csv(

    verify(
        report["outputs"]["individual_algorithm_summary"]
    )
)

layer_summary = pd.read_csv(

    verify(
        report["outputs"]["individual_layer_summary"]
    )
)

model_summary = pd.read_csv(

    verify(
        report["outputs"]["individual_model_summary"]
    )
)

ablation = pd.read_csv(

    verify(
        report["outputs"]["direct_anatomy_ablation"]
    )
)

bootstrap = pd.read_csv(

    verify(
        report["outputs"]["paired_bootstrap"]
    )
)

complementarity = pd.read_csv(

    verify(
        report["outputs"]["cam_detector_complementarity"]
    )
)

fn_summary = pd.read_csv(

    verify(
        report["outputs"]["classifier_fn_summary"]
    )
)

sensitivity = pd.read_csv(

    verify(
        report["outputs"]["test514_sensitivity"]
    )
)

performance = pd.read_csv(

    verify(
        inference["outputs"]["performance_summary"]
    )
)

manifest = pd.read_csv(

    verify(
        inference["evaluation_manifest"]
    ),

    keep_default_na=False
)

cache_registry = pd.read_csv(

    verify(
        inference["outputs"]["cache_registry"]
    ),

    keep_default_na=False
)

assert len(cases) == 84975
assert len(summary) == 330
assert len(source_summary) == 1320
assert len(bootstrap) == 198
assert len(manifest) == 515
assert len(cache_registry) == 515

full = summary[
    summary.dataset.eq("TEST515")
].copy()

indexed = full.set_index("method")

assert len(full) == 165

print("All 165 Grad-CAM methods: PASS")


# ==================================================
# 3. Preserve original experimental artifacts.
#
# Avoid duplicating the 12.74 GiB NPZ heatmap cache.
# ==================================================

copied = 0

for root, name in [

    (METRIC, "final_metrics"),

    (PREP, "preparation"),

    (EVAL, "inference")

]:

    for path in root.rglob("*"):

        if not path.is_file():

            continue

        relative = path.relative_to(root)

        if (
            root == EVAL
            and "heatmap_cache" in relative.parts
        ):

            continue

        copy_verified(

            path,

            SOURCE / name / relative
        )

        copied += 1

print("Original TEST artifacts copied:", copied)


# ==================================================
# 4. Verify original heatmap cache without copying.
# ==================================================

array_registry = []

for number, row in enumerate(

    cache_registry.itertuples(index=False), 1
):

    metadata_path = Path(row.metadata_path)
    array_path = Path(row.array_path)

    assert metadata_path.is_file()
    assert array_path.is_file()

    assert sha(metadata_path) == row.metadata_sha256

    assert sha(array_path) == row.array_sha256

    metadata = read_json(metadata_path)

    assert metadata["sha256"] == row.sha256

    assert metadata["individual_heatmaps"] == 150

    for model_id, result in metadata["individual"].items():

        for configuration, reference in result["maps"].items():

            array_registry.append({

                "sha256": row.sha256,

                "model_id": model_id,

                "configuration": configuration,

                "array_key":
                    reference["__npz_array__"],

                "original_path":
                    reference["original_path"],

                "npz_path": str(array_path),

                "npz_sha256": row.array_sha256
            })

    if number % 100 == 0 or number == 515:

        print(
            f"Heatmap archive verification: {number}/515",
            flush=True
        )

assert len(array_registry) == 77250

save_table(

    pd.DataFrame(array_registry),

    "all_77250_individual_heatmap_registry",

    SOURCE
)

save_table(

    cache_registry,

    "verified_original_heatmap_cache_registry",

    SOURCE
)

print("Original heatmap cache: VERIFIED")


# ==================================================
# 5. Preserve mathematical source code.
# ==================================================

CODE = FORMULAS / "original_algorithm_code"
CODE.mkdir(exist_ok=True)

source_paths = set()

for path in EXP.glob("*.py"):

    name = path.name.lower()

    if any(key in name for key in [

        "gradcam",

        "layercam",

        "eigencam",

        "hirescam",

        "cam_mix"

    ]):

        source_paths.add(path.resolve())

for name in [

    "fusion_v6_final.py",

    "build_final_zone_fusion_features.py",

    "evaluate_final_fusion_v6_zones.py",

    "classifier_mix_final.py",

    "anatomy_mix_final.py",

    "detector_mix_final.py"

]:

    path = EXP / name

    if path.is_file():

        source_paths.add(path.resolve())

for component in lock["frozen_components"].values():

    source_paths.add(

        verify(component["source_code"]).resolve()
    )

for item in lock["algorithm_dependencies"].values():

    path = verify(item)

    if path.suffix.lower() == ".py":

        source_paths.add(path.resolve())

function_records = []
source_registry = []
parse_failures = []

for path in sorted(source_paths):

    relative = (
        path.relative_to(EXP)

        if path.is_relative_to(EXP)

        else Path("external") / sha(path)[:12] / path.name
    )

    destination = CODE / relative

    copy_verified(path, destination)

    source_hash = sha(path)

    source_registry.append({

        "source_file": str(path),

        "archive_file": str(destination),

        "sha256": source_hash
    })

    text = path.read_text(
        encoding="utf-8-sig",
        errors="replace"
    )

    try:

        tree = ast.parse(text)

    except SyntaxError:

        parse_failures.append(str(path))

        continue

    for node in ast.walk(tree):

        if not isinstance(

            node,

            (ast.FunctionDef, ast.AsyncFunctionDef)

        ):

            continue

        implementation = ast.get_source_segment(
            text, node
        )

        if implementation is None:

            continue

        function_records.append({

            "source_file": str(relative),

            "function": node.name,

            "start_line": node.lineno,

            "end_line": node.end_lineno,

            "source_sha256": source_hash,

            "implementation": implementation
        })

save_table(

    pd.DataFrame(source_registry),

    "original_mathematical_source_registry",

    FORMULAS
)

save_table(

    pd.DataFrame(function_records),

    "original_mathematical_function_catalog",

    FORMULAS
)

print("Mathematical source files:", len(source_registry))

print("Original functions:", len(function_records))


# ==================================================
# 6. Preserve exact frozen configurations.
# ==================================================

configuration_records = []

for component, entries in lock["frozen_components"].items():

    for kind, item in entries.items():

        path = verify(item)

        destination = (

            FORMULAS / "frozen_components"

            / component / path.name
        )

        copy_verified(path, destination)

        configuration_records.append({

            "component": component,

            "artifact_type": kind,

            "source_path": str(path),

            "archive_path": str(destination),

            "sha256": sha(path)
        })

for name, item in lock["algorithm_dependencies"].items():

    path = verify(item)

    destination = (

        FORMULAS / "algorithm_dependencies"

        / path.name
    )

    copy_verified(path, destination)

    configuration_records.append({

        "component": "FUSION_DEPENDENCY",

        "artifact_type": name,

        "source_path": str(path),

        "archive_path": str(destination),

        "sha256": sha(path)
    })

copy_verified(

    lock_path,

    FORMULAS / "fusion_v6_FROZEN.json"
)

copy_verified(

    FINAL / "fusion_v6_FROZEN.sha256",

    FORMULAS / "fusion_v6_FROZEN.sha256"
)

save_table(

    pd.DataFrame(configuration_records),

    "frozen_mathematical_configuration_registry",

    FORMULAS
)

config_path = verify(

    lock["frozen_components"]["GRADCAM"]["configuration"]
)

config = read_json(config_path)

assert config["status"] == "FROZEN"

assert set(config["methods"]) == set(FROZEN_METHODS)

copy_verified(

    config_path,

    FORMULAS / "frozen_gradcam_mix_config.json"
)

method_records = []

for name, method in config["methods"].items():

    method_records.append({

        "method": name,

        "family": method["family"],

        "output_type": method["output_type"],

        "model_count": method["model_count"],

        "required_models": json.dumps(

            method["required_models"]

        ),

        "complete_frozen_recipe": json.dumps(

            method,

            ensure_ascii=False
        )
    })

method_config = pd.DataFrame(method_records)

save_table(

    method_config,

    "all_seven_frozen_cam_mathematical_recipes",

    FORMULAS
)

print("Frozen mathematical configurations: SAVED")


# ==================================================
# 7. Preserve historical Grad-CAM research evidence.
# ==================================================

historical_records = []

allowed_suffixes = {

    ".csv", ".json", ".txt", ".md",

    ".tex", ".yaml", ".yml", ".svg", ".pdf", ".png"
}

for path in sorted(CAM.rglob("*")):

    if not path.is_file():

        continue

    if path.suffix.lower() not in allowed_suffixes:

        continue

    relative = path.relative_to(CAM)

    destination = (

        SOURCE / "historical_gradcam_research"

        / relative
    )

    copy_verified(path, destination)

    historical_records.append({

        "file": str(relative),

        "source_path": str(path),

        "sha256": sha(path),

        "size_bytes": path.stat().st_size
    })

save_table(

    pd.DataFrame(historical_records),

    "historical_gradcam_research_registry",

    SOURCE
)

print(
    "Historical research artifacts:",
    len(historical_records)
)


# ==================================================
# 8. Mathematical formulas.
#
# Distinguish standard CAM definitions from exact
# implementation-dependent symbolic transcription.
# ==================================================

equations = [

    (
        "Normalized pixel-center coordinates",
        r"x=\frac{u+0.5}{W},\quad"
        r"y=\frac{v+0.5}{H}",
        "VERIFIED_EVALUATION"
    ),

    (
        "Normalized bounding-box coordinates",
        r"B=(x_1,y_1,x_2,y_2)",
        "VERIFIED_EVALUATION"
    ),

    (
        "Bounding-box region mask",
        r"M_{GT}(x,y)=\mathbf{1}"
        r"[\exists j:x_1^j\leq x\leq x_2^j,"
        r"y_1^j\leq y\leq y_2^j]",
        "VERIFIED_EVALUATION"
    ),

    (
        "Pointing accuracy",
        r"h_i^{(K)}=\mathbf{1}"
        r"[\exists k\leq K,\exists j:"
        r"p_{ik}\in B_{ij}^{GT}]",
        "VERIFIED_EVALUATION"
    ),

    (
        "Top-K hit rate",
        r"Hit@K=\frac{1}{N_+}"
        r"\sum_{i=1}^{N_+}h_i^{(K)}",
        "VERIFIED_EVALUATION"
    ),

    (
        "Local maximum candidate",
        r"H(p)=\max_{q\in\mathcal{N}_{3\times3}(p)}H(q)",
        "VERIFIED_EVALUATION"
    ),

    (
        "Peak suppression distance",
        r"\|p_i-p_j\|_2\geq0.05",
        "VERIFIED_EVALUATION"
    ),

    (
        "Total activation energy",
        r"E=\sum_{x,y}H(x,y)",
        "VERIFIED_EVALUATION"
    ),

    (
        "Energy inside ground truth",
        r"E_{GT}=\frac{\sum_{x,y}H(x,y)M_{GT}(x,y)}"
        r"{\sum_{x,y}H(x,y)}",
        "VERIFIED_EVALUATION"
    ),

    (
        "Ground truth area fraction",
        r"A_{GT}=\frac{\sum_{x,y}M_{GT}(x,y)}{WH}",
        "VERIFIED_EVALUATION"
    ),

    (
        "Energy enrichment",
        r"R_E=\frac{E_{GT}}{A_{GT}}",
        "VERIFIED_EVALUATION"
    ),

    (
        "Anatomy union",
        r"M_A=M_D\lor M_P\lor M_S",
        "VERIFIED_RUNTIME"
    ),

    (
        "Energy inside anatomy",
        r"E_A=\frac{\sum_{x,y}H(x,y)M_A(x,y)}"
        r"{\sum_{x,y}H(x,y)}",
        "VERIFIED_EVALUATION"
    ),

    (
        "Horizontal distance to box",
        r"d_x=\max(x_1-x,x-x_2,0)",
        "VERIFIED_EVALUATION"
    ),

    (
        "Vertical distance to box",
        r"d_y=\max(y_1-y,y-y_2,0)",
        "VERIFIED_EVALUATION"
    ),

    (
        "Distance to nearest ground truth box",
        r"d_{GT}(p)=\min_j\sqrt{d_{x,j}^2+d_{y,j}^2}",
        "VERIFIED_EVALUATION"
    ),

    (
        "Distance to nearest fracture box center",
        r"d_c(p)=\min_j\left\|p-"
        r"\frac{(x_1^j,y_1^j)+(x_2^j,y_2^j)}{2}"
        r"\right\|_2",
        "VERIFIED_EVALUATION"
    ),

    (
        "Pixel average precision",
        r"AP_{pixel}=\sum_n(R_n-R_{n-1})P_n",
        "VERIFIED_EVALUATION"
    ),

    (
        "Mean activation",
        r"\overline H=\frac{1}{WH}\sum_{x,y}H(x,y)",
        "VERIFIED_EVALUATION"
    ),

    (
        "Empty map indicator",
        r"I_{empty}=\mathbf{1}"
        r"[E\leq10^{-12}\lor\max(H)\leq10^{-12}]",
        "VERIFIED_EVALUATION"
    ),

    (
        "Standard Grad-CAM channel weights",
        r"\alpha_k^c=\frac{1}{Z}\sum_{i,j}"
        r"\frac{\partial y^c}{\partial A_{ij}^k}",
        "STANDARD_DEFINITION"
    ),

    (
        "Standard Grad-CAM",
        r"L^c=\operatorname{ReLU}"
        r"\left(\sum_k\alpha_k^c A^k\right)",
        "STANDARD_DEFINITION"
    ),

    (
        "Standard Grad-CAM++ spatial coefficients",
        r"\alpha_{ij}^{kc}="
        r"\frac{\partial^2 y^c/(\partial A_{ij}^k)^2}"
        r"{2\partial^2 y^c/(\partial A_{ij}^k)^2"
        r"+\sum_{a,b}A_{ab}^k"
        r"\partial^3 y^c/(\partial A_{ij}^k)^3}",
        "STANDARD_DEFINITION"
    ),

    (
        "Standard Grad-CAM++ channel weights",
        r"w_k^c=\sum_{i,j}\alpha_{ij}^{kc}"
        r"\operatorname{ReLU}"
        r"\left(\frac{\partial y^c}{\partial A_{ij}^k}\right)",
        "STANDARD_DEFINITION"
    ),

    (
        "Standard Grad-CAM++ heatmap",
        r"L^c=\operatorname{ReLU}"
        r"\left(\sum_k w_k^c A^k\right)",
        "STANDARD_DEFINITION"
    ),

    (
        "Standard LayerCAM",
        r"L^c=\operatorname{ReLU}"
        r"\left(\sum_k A^k\odot"
        r"\operatorname{ReLU}"
        r"\left(\frac{\partial y^c}{\partial A^k}\right)"
        r"\right)",
        "STANDARD_DEFINITION"
    ),

    (
        "Standard HiResCAM",
        r"L^c=\sum_k A^k\odot"
        r"\frac{\partial y^c}{\partial A^k}",
        "STANDARD_DEFINITION"
    ),

    (
        "Standard EigenCAM projection",
        r"L=A v_1",
        "STANDARD_DEFINITION"
    ),

    (
        "Gaussian anatomy smoothing",
        r"M_{soft}=G_{\sigma=3}*M_A",
        "VERIFIED_RUNTIME"
    ),

    (
        "Normalized anatomy distance sampling",
        r"s_y=\frac{H}{256\sqrt{W^2+H^2}},"
        r"\quad s_x=\frac{W}{256\sqrt{W^2+H^2}}",
        "VERIFIED_RUNTIME"
    ),

    (
        "Distance inside anatomy",
        r"D_{in}(p)=\min_{q\notin M_A}"
        r"\sqrt{s_x^2(p_x-q_x)^2+s_y^2(p_y-q_y)^2}",
        "VERIFIED_RUNTIME"
    ),

    (
        "Distance outside anatomy",
        r"D_{out}(p)=\min_{q\in M_A}"
        r"\sqrt{s_x^2(p_x-q_x)^2+s_y^2(p_y-q_y)^2}",
        "VERIFIED_RUNTIME"
    ),

    (
        "Detector and CAM joint success",
        r"h_{both}=h_{CAM}\cdot h_{DET}",
        "VERIFIED_EVALUATION"
    ),

    (
        "CAM-only success",
        r"h_{CAM-only}=h_{CAM}(1-h_{DET})",
        "VERIFIED_EVALUATION"
    ),

    (
        "Detector-only success",
        r"h_{DET-only}=h_{DET}(1-h_{CAM})",
        "VERIFIED_EVALUATION"
    ),

    (
        "Retrospective complementary localization",
        r"h_{either}=\max(h_{CAM},h_{DET})",
        "VERIFIED_EVALUATION"
    ),

    (
        "Direct anatomy ablation difference",
        r"\Delta M=M_{corrected}-M_{raw}",
        "VERIFIED_EVALUATION"
    ),

    (
        "Paired group-bootstrap mean difference",
        r"\Delta_b=\frac{\sum_i c_{bi}v_i(a_i-b_i)}"
        r"{\sum_i c_{bi}v_i}",
        "VERIFIED_EVALUATION"
    ),

    (
        "Percentile bootstrap confidence interval",
        r"CI_{95\%}=[Q_{0.025}(\Delta_b),"
        r"Q_{0.975}(\Delta_b)]",
        "VERIFIED_EVALUATION"
    ),

    (
        "Bootstrap positive fraction",
        r"P_+=\frac{1}{B}\sum_b"
        r"\mathbf{1}[\Delta_b>0]",
        "VERIFIED_EVALUATION"
    ),

    (
        "TEST514 sensitivity",
        r"\Delta M=M_{TEST514}-M_{TEST515}",
        "VERIFIED_EVALUATION"
    ),

    (
        "Estimated CAM component runtime",
        r"T_{CAM}=\sum_m T_m+T_{fusion}",
        "VERIFIED_EVALUATION"
    )
]

equation_frame = pd.DataFrame(

    equations,

    columns=[

        "formula_name",

        "latex",

        "verification_status"
    ]
)

save_table(

    equation_frame,

    "gradcam_equation_registry",

    FORMULAS
)

markdown = [

    "# Grad-CAM mathematical methodology",

    "",

    "STANDARD_DEFINITION identifies theoretical CAM formulas.",

    "VERIFIED_RUNTIME identifies equations supported by runtime code.",

    "VERIFIED_EVALUATION identifies equations used in TEST evaluation.",

    "",

    "Standard theoretical definitions must not be presented as an "
    "exact implementation transcription until verified against "
    "the original source.",

    ""
]

latex = []

for title, equation, status in equations:

    markdown.extend([

        "## " + title,

        "",

        "Status: " + status,

        "",

        "$$",

        equation,

        "$$",

        ""
    ])

    latex.extend([

        "% " + title,

        "% " + status,

        r"\[",

        equation,

        r"\]",

        ""
    ])

(FORMULAS / "GradCAM_Mathematical_Formulas.md").write_text(

    "\n".join(markdown),

    encoding="utf-8"
)

(FORMULAS / "GradCAM_Mathematical_Formulas.tex").write_text(

    "\n".join(latex),

    encoding="utf-8"
)

print("Mathematical equation blocks:", len(equations))


# ==================================================
# 9. Original mathematical recipe documentation.
# ==================================================

recipe_notes = [

    "# Frozen Grad-CAM mathematical recipes",

    "",

    "All recipes below are taken directly from the frozen configuration.",

    "No TEST-based selection or parameter changes were performed.",

    ""
]

for name, method in config["methods"].items():

    recipe_notes.extend([

        "## " + name,

        "",

        "```json",

        json.dumps(
            method,
            indent=2,
            ensure_ascii=False
        ),

        "```",

        ""
    ])

recipe_notes.extend([

    "## Implementation source",

    "",

    "The complete mathematical source code is preserved in "
    "original_algorithm_code.",

    "Exact symbolic transcription of custom map mixing, anatomy "
    "correction and candidate ranking remains to be verified "
    "against the saved implementations.",

    "The archive does not claim that every custom algorithm has "
    "already been fully transcribed into symbolic equations."
])

(FORMULAS / "Frozen_CAM_Algorithm_Recipes.md").write_text(

    "\n".join(recipe_notes),

    encoding="utf-8"
)


# ==================================================
# 10. Word-ready research tables.
# ==================================================

frozen_table = full[

    full.method.isin(FROZEN_METHODS)

].copy()

frozen_table = frozen_table.set_index(

    "method"

).loc[FROZEN_METHODS].reset_index()

selected_table = full[

    full.family.ne("INDIVIDUAL_MAP")

].copy()

bootstrap_table = bootstrap[

    bootstrap.population.eq("TEST515_ALL_POSITIVE")

    & bootstrap.primary.eq(PRIMARY)

    & bootstrap.metric.eq("top1_hit")
].copy()

for col in [

    "difference",

    "ci95_lower",

    "ci95_upper"

]:

    bootstrap_table[col] *= 100

word_tables = {

    "Table_All_165_CAM_Methods": full,

    "Table_Frozen_CAM_Methods": frozen_table,

    "Table_CAM_Raw_Anatomy_Controls": selected_table,

    "Table_CAM_Algorithm_Comparison": algorithm_summary,

    "Table_CAM_Layer_Comparison": layer_summary,

    "Table_CAM_Model_Comparison": model_summary,

    "Table_Direct_Anatomy_Ablation": ablation,

    "Table_CAM_Detector_Complementarity": complementarity,

    "Table_Classifier_FN_Complementarity": fn_summary,

    "Table_Paired_Bootstrap": bootstrap_table,

    "Table_TEST514_Sensitivity": sensitivity,

    "Table_Source_Specific_Results": source_summary,

    "Table_CAM_Performance": performance,

    "Table_Frozen_Mathematical_Recipes": method_config
}

for name, frame in word_tables.items():

    save_table(frame, name, WORD)


# ==================================================
# 11. Frozen method comparison.
# ==================================================

frame = frozen_table

x = np.arange(len(frame))

fig, ax = plt.subplots(figsize=(11,6))

for offset, metric in [

    (-0.25, "top1_hit"),

    (0, "top3_hit"),

    (0.25, "top5_hit")

]:

    ax.bar(

        x+offset,

        frame[metric]*100,

        width=0.25,

        label=metric
    )

ax.set_xticks(x, frame.method)

ax.set_ylim(0,105)

ax.set_ylabel("Localization hit rate (%)")

ax.legend()

ax.grid(axis="y", alpha=0.2)

fig.tight_layout()

save_figure(fig, "Frozen_CAM_TopK_Comparison")


# ==================================================
# 12. RAW versus anatomy-corrected comparison.
# ==================================================

frame = ablation[

    ablation.dataset.eq("TEST515")

    & ablation.metric.eq("top1_hit")
].copy()

x = np.arange(len(frame))

fig,ax = plt.subplots(figsize=(10,6))

ax.bar(

    x-0.18,

    frame.raw_value*100,

    width=0.36,

    label="Before anatomy correction"
)

ax.bar(

    x+0.18,

    frame.corrected_value*100,

    width=0.36,

    label="After anatomy correction"
)

ax.set_xticks(
    x,frame.corrected_method
)

ax.set_ylim(0,105)

ax.set_ylabel("Top-1 pointing accuracy (%)")

ax.legend()

ax.grid(axis="y",alpha=0.2)

fig.tight_layout()

save_figure(fig,"Direct_Anatomy_Correction")


# ==================================================
# 13. Anatomy controls.
# ==================================================

control_names = [

    "UNIFORM",

    "CAM_A_RAW",

    "ANATOMY_SOFT",

    "ANATOMY_DISTANCE",

    "CAM_A"
]

frame = indexed.loc[control_names]

fig,ax = plt.subplots(figsize=(9,5))

bars = ax.barh(

    frame.index,

    frame.top1_hit*100
)

ax.bar_label(

    bars,

    fmt="%.2f%%",

    padding=3
)

ax.set_xlim(0,105)

ax.set_xlabel("Top-1 pointing accuracy (%)")

fig.tight_layout()

save_figure(fig,"CAM_A_Anatomy_Control_Comparison")


# ==================================================
# 14. Individual CAM algorithms.
# ==================================================

frame = algorithm_summary

x = np.arange(len(frame))

fig,ax = plt.subplots(figsize=(11,6))

for offset,metric in [

    (-0.25,"top1"),

    (0,"top3"),

    (0.25,"top5")

]:

    ax.bar(

        x+offset,

        frame[metric]*100,

        width=0.25,

        label=metric
    )

ax.set_xticks(

    x,frame.cam_algorithm,

    rotation=20,ha="right"
)

ax.set_ylabel("Mean localization hit rate (%)")

ax.legend()

fig.tight_layout()

save_figure(fig,"Individual_CAM_Algorithm_Comparison")


# ==================================================
# 15. Layer and algorithm heatmaps.
# ==================================================

for metric in [

    "top1", "top3", "top5", "pixel_ap"

]:

    pivot = layer_summary.pivot(

        index="cam_algorithm",

        columns="layer",

        values=metric
    )

    fig,ax = plt.subplots(figsize=(8,5))

    image = ax.imshow(

        pivot.to_numpy()*100,

        aspect="auto",

        cmap="viridis"
    )

    ax.set_xticks(

        np.arange(len(pivot.columns)),

        pivot.columns
    )

    ax.set_yticks(

        np.arange(len(pivot.index)),

        pivot.index
    )

    for i in range(len(pivot.index)):

        for j in range(len(pivot.columns)):

            ax.text(

                j,i,

                f"{pivot.iloc[i,j]*100:.1f}",

                ha="center",

                va="center",

                color="white"
            )

    fig.colorbar(image,ax=ax,label=metric+" (%)")

    fig.tight_layout()

    save_figure(fig,f"CAM_Layer_Algorithm_{metric}")


# ==================================================
# 16. All individual model configurations.
# ==================================================

individual = full[

    full.family.eq("INDIVIDUAL_MAP")

].copy()

individual[["model_id","configuration"]] = (

    individual.method.str.split(

        "|||",

        n=1,

        regex=False,

        expand=True
    )
)

for metric in [

    "top1_hit",

    "top5_hit",

    "pixel_ap"

]:

    pivot = individual.pivot(

        index="model_id",

        columns="configuration",

        values=metric
    )

    fig,ax = plt.subplots(figsize=(16,8))

    image = ax.imshow(

        pivot.to_numpy()*100,

        aspect="auto",

        cmap="viridis"
    )

    ax.set_xticks(

        np.arange(len(pivot.columns)),

        pivot.columns,

        rotation=60,

        ha="right"
    )

    ax.set_yticks(

        np.arange(len(pivot.index)),

        pivot.index
    )

    fig.colorbar(image,ax=ax,label=metric+" (%)")

    fig.tight_layout()

    save_figure(fig,f"All_150_Individual_CAM_{metric}")


# ==================================================
# 17. Heatmap quality metrics.
# ==================================================

frame = frozen_table[

    frozen_table.method.ne("CAM_D")

].copy()

for metric in [

    "pixel_ap",

    "energy_inside_gt",

    "anatomy_energy",

    "distance_to_gt"

]:

    ordered = frame.sort_values(metric)

    fig,ax = plt.subplots(figsize=(9,5))

    multiplier = (

        1 if metric == "distance_to_gt" else 100
    )

    bars = ax.barh(

        ordered.method,

        ordered[metric]*multiplier
    )

    ax.bar_label(

        bars,

        fmt="%.3f",

        padding=3
    )

    ax.set_xlabel(

        "Normalized distance"

        if metric == "distance_to_gt"

        else metric+" (%)"
    )

    fig.tight_layout()

    save_figure(fig,f"Frozen_CAM_{metric}")


# ==================================================
# 18. Paired bootstrap forest plots.
# ==================================================

for population in bootstrap.population.unique():

    frame = bootstrap[

        bootstrap.population.eq(population)

        & bootstrap.primary.eq(PRIMARY)

        & bootstrap.metric.eq("top1_hit")

    ].sort_values("difference")

    if frame.empty:

        continue

    point = frame.difference.to_numpy()*100

    lower = frame.ci95_lower.to_numpy()*100

    upper = frame.ci95_upper.to_numpy()*100

    fig,ax = plt.subplots(figsize=(10,7))

    ax.hlines(

        np.arange(len(frame)),

        lower,

        upper
    )

    ax.scatter(

        point,

        np.arange(len(frame))
    )

    ax.axvline(

        0,

        color="black",

        linestyle="--"
    )

    ax.set_yticks(

        np.arange(len(frame)),

        frame.comparator
    )

    ax.set_xlabel(

        "CAM_A minus comparator (percentage points)"
    )

    ax.set_title(population)

    fig.tight_layout()

    save_figure(

        fig,

        f"Bootstrap_CAM_A_{population}"
    )


# ==================================================
# 19. CAM and detector complementarity.
# ==================================================

frame = complementarity.set_index(

    "method"

).loc[FROZEN_METHODS]

fig,ax = plt.subplots(figsize=(10,6))

bottom = np.zeros(len(frame))

for metric in [

    "both_hit",

    "cam_only_hit",

    "detector_only_hit",

    "neither_hit"

]:

    values = frame[metric].to_numpy()

    ax.bar(

        frame.index,

        values,

        bottom=bottom,

        label=metric
    )

    bottom += values

ax.set_ylabel("Positive images")

ax.legend()

fig.tight_layout()

save_figure(fig,"CAM_Detector_Complementarity")


# ==================================================
# 20. Classifier false-negative complementarity.
# ==================================================

frame = fn_summary.set_index(

    "method"

).loc[FROZEN_METHODS]

fig,ax = plt.subplots(figsize=(10,6))

bottom = np.zeros(len(frame))

for metric in [

    "both_hit",

    "cam_only_hit",

    "detector_only_hit",

    "neither_hit"

]:

    values = frame[metric].to_numpy()

    ax.bar(

        frame.index,

        values,

        bottom=bottom,

        label=metric
    )

    bottom += values

ax.set_ylabel("Classifier false-negative images")

ax.set_ylim(0,21)

ax.legend()

fig.tight_layout()

save_figure(fig,"Classifier_FN_CAM_Detector_Complementarity")


# ==================================================
# 21. Computational performance.
# ==================================================

frame = performance.sort_values(

    "estimated_total_cam_ms"
)

fig,ax = plt.subplots(figsize=(9,5))

bars = ax.barh(

    frame.method,

    frame.estimated_total_cam_ms
)

ax.bar_label(

    bars,

    fmt="%.1f ms",

    padding=3
)

ax.set_xlabel("Estimated component runtime (ms)")

fig.tight_layout()

save_figure(fig,"CAM_Computational_Performance")


# ==================================================
# 22. Load previously evaluated detector geometry.
# ==================================================

det_report = read_json(

    DET / "frozen_detector_inference_report.json"
)

det_candidates = pd.read_csv(

    verify(
        det_report["outputs"]["candidate_predictions"]
    )
)

gt = pd.read_csv(

    verify(
        det_report["outputs"]["ground_truth"]
    )
)

gt_by_image = {

    digest: frame

    for digest,frame in gt.groupby("sha256")
}

det_by_image = {

    digest: frame.sort_values("rank")

    for digest,frame in det_candidates[

        det_candidates.method.eq("MIX_FULL_HYBRID")

    ].groupby("sha256")
}

primary_cases = cases[

    cases.method.eq(PRIMARY)

].set_index("sha256")

manifest = manifest.merge(

    cache_registry,

    on="sha256",

    validate="one_to_one"
)


# ==================================================
# 23. All 515 CAM_A scientific visualizations.
# ==================================================

visual_registry = []

for number,row in enumerate(

    manifest.itertuples(index=False),1
):

    assert sha(row.image_path) == row.sha256

    metadata = read_json(row.metadata_path)

    with np.load(

        row.array_path,

        allow_pickle=False

    ) as archive:

        result = unpack(

            metadata["methods"]["CAM_A"],

            archive
        )

        anatomy = unpack(

            metadata["anatomy_features"]["union_mask"],

            archive
        )

    heatmap = np.asarray(result["heatmap"])

    raw = np.asarray(result["raw_heatmap"])

    points = result["points"]

    with Image.open(row.image_path) as image:

        rgb = np.asarray(

            image.convert("RGB")
        )

    height,width = rgb.shape[:2]

    corrected = np.asarray(

        Image.fromarray(

            heatmap.astype(np.float32)

        ).resize(

            (width,height),

            Image.Resampling.BILINEAR
        )
    )

    original = np.asarray(

        Image.fromarray(

            raw.astype(np.float32)

        ).resize(

            (width,height),

            Image.Resampling.BILINEAR
        )
    )

    anatomy_image = np.asarray(

        Image.fromarray(

            anatomy.astype(np.uint8)*255

        ).resize(

            (width,height),

            Image.Resampling.NEAREST
        )
    )

    fig,axes = plt.subplots(

        1,3,

        figsize=(13,5)
    )

    for ax in axes:

        ax.imshow(rgb)

        ax.axis("off")

    axes[0].set_title("Original + GT")

    axes[1].imshow(

        original,

        cmap="jet",

        alpha=np.clip(original,0,1)*0.55,

        vmin=0,

        vmax=1
    )

    axes[1].set_title("CAM_A before anatomy")

    axes[2].imshow(

        corrected,

        cmap="jet",

        alpha=np.clip(corrected,0,1)*0.55,

        vmin=0,

        vmax=1
    )

    axes[2].set_title("CAM_A + anatomy + detector")

    if anatomy_image.any():

        axes[2].contour(

            anatomy_image,

            levels=[127],

            colors=["cyan"],

            linewidths=0.6
        )

    def draw_box(ax,box,color,style="-"):

        x1,y1,x2,y2 = [

            float(getattr(box,c))

            for c in ["x1","y1","x2","y2"]
        ]

        ax.add_patch(

            Rectangle(

                (x1*width,y1*height),

                (x2-x1)*width,

                (y2-y1)*height,

                fill=False,

                edgecolor=color,

                linestyle=style,

                linewidth=1.5
            )
        )

    reference = gt_by_image.get(row.sha256)

    if reference is not None:

        for box in reference.itertuples(index=False):

            for ax in axes:

                draw_box(ax,box,"lime")

    predicted = det_by_image.get(row.sha256)

    if predicted is not None:

        for box in predicted.head(1).itertuples(index=False):

            draw_box(axes[2],box,"red","--")

    for rank,point in enumerate(points[:5],1):

        x = float(point["x"])*width

        y = float(point["y"])*height

        axes[2].scatter(

            x,y,

            s=35 if rank==1 else 15,

            c="white",

            marker="x"
        )

        axes[2].text(

            x,y,

            str(rank),

            color="white",

            fontsize=8
        )

    case = primary_cases.loc[row.sha256]

    if row.label == 1:

        category = (

            "POSITIVE_HIT"

            if case.top1_hit == 1

            else "POSITIVE_MISS"
        )

    else:

        category = "NEGATIVE"

    if bool(row.classifier_false_negative):

        category = "CLASSIFIER_FALSE_NEGATIVE"

    fig.suptitle(

        f"{row.source} | label={row.label} | "
        f"classifier={row.classifier_prediction}"
    )

    legend = [

        Line2D([0],[0],color="lime",label="GT"),

        Line2D(

            [0],[0],

            color="red",

            linestyle="--",

            label="Detector top-1"
        ),

        Line2D([0],[0],color="cyan",label="Anatomy")
    ]

    fig.legend(

        handles=legend,

        loc="lower center",

        ncol=3
    )

    fig.tight_layout(rect=[0,0.07,1,0.95])

    folder = VISUALS / category

    folder.mkdir(exist_ok=True)

    path = folder / f"{row.sha256}.jpg"

    fig.savefig(

        path,

        dpi=180,

        bbox_inches="tight"
    )

    plt.close(fig)

    visual_registry.append({

        "sha256": row.sha256,

        "source": row.source,

        "label": row.label,

        "category": category,

        "cam_top1_hit": case.top1_hit,

        "detector_top1_hit50":

            case.detector_top1_hit50,

        "visualization":

            str(path.relative_to(OUT)),

        "sha256_visualization": sha(path)
    })

    if number % 100 == 0 or number == 515:

        print(

            f"Visual examples: {number}/515",

            flush=True
        )

    gc.collect()

save_table(

    pd.DataFrame(visual_registry),

    "gradcam_visualization_registry"
)


# ==================================================
# 24. Scientific methodology and limitations.
# ==================================================

primary = indexed.loc[PRIMARY]

raw_primary = indexed.loc["CAM_A_RAW"]

anatomy_distance = indexed.loc["ANATOMY_DISTANCE"]

methodology = f"""

TEST515 GRAD-CAM RESEARCH

515 radiographs.
255 positive images.
260 negative images.
260 annotated fracture bounding boxes.

10 classification models.
150 individual CAM configurations.
7 frozen CAM methods.
5 direct raw-before-anatomy controls.
3 anatomy controls.
165 evaluated methods.

Primary method: CAM_A.

Top-1: {primary.top1_hit:.6f}
Top-3: {primary.top3_hit:.6f}
Top-5: {primary.top5_hit:.6f}

Pixel AP: {primary.pixel_ap:.6f}
Energy inside GT: {primary.energy_inside_gt:.6f}

CAM_A raw Top-1:
{raw_primary.top1_hit:.6f}

CAM_A minus raw:
{primary.top1_hit-raw_primary.top1_hit:.6f}

Anatomy-distance Top-1:
{anatomy_distance.top1_hit:.6f}

CAM_A minus anatomy-distance:
{primary.top1_hit-anatomy_distance.top1_hit:.6f}

CAM_A and detector complementarity:

211 both successful.
18 CAM-only successful.
19 detector-only successful.
7 neither successful.

These are different localization success criteria.
Their union is retrospective and is not an implemented
automatic diagnostic or localization selection method.

Among 20 classifier false-negative images,
CAM_A or the detector localized 18 cases successfully
according to their respective localization metrics.

No automatic diagnostic override is implemented.

Pixel AP uses bounding-box-defined reference regions,
not true fracture segmentation masks.

Distances use normalized image coordinates.

200 of 255 positive images lack known patient identity.

Patient bootstrap uses 5000 iterations per population.
Confidence intervals are unadjusted for multiple comparisons.

Historical model training exposure limitations remain.

Uniform-map peak results depend on deterministic tie
ordering and are not a randomized chance baseline.

CAM heatmaps target the fracture class even on negative
images. Activation does not establish a fracture diagnosis.

The primary CAM_A method remains unchanged.

No new training, TEST-based model selection, or parameter
optimization was performed.

The original 12.74 GiB heatmap cache is not duplicated.
Its location and integrity are recorded in the archive.

Clinical validation has not been completed.
"""

(METHODS / "TEST515_GradCAM_Methodology.txt").write_text(

    methodology,

    encoding="utf-8"
)


# ==================================================
# 25. Word research material.
# ==================================================

doc = Document()

doc.styles["Normal"].font.name = "Times New Roman"

doc.styles["Normal"].font.size = Pt(11)

doc.add_heading(

    "TEST515 Grad-CAM tyrimas",0
)

doc.add_paragraph(

    "165 lokalizacijos metodai, 84 975 vertinimo įrašai "
    "ir 198 porinio bootstrap palyginimų suvestinės."
)


def add_table(frame):

    frame = frame.fillna("-")

    table = doc.add_table(

        rows=1,

        cols=len(frame.columns)
    )

    table.style = "Table Grid"

    for cell,value in zip(

        table.rows[0].cells,

        frame.columns
    ):

        cell.text = str(value)

    for values in frame.itertuples(

        index=False,name=None
    ):

        for cell,value in zip(

            table.add_row().cells,

            values
        ):

            cell.text = str(value)


doc.add_heading(

    "1. Galutiniai Grad-CAM metodai",level=1
)

columns = [

    "method",

    "top1_hit",

    "top3_hit",

    "top5_hit",

    "pixel_ap"
]

frame = frozen_table[columns].copy()

for col in columns[1:]:

    frame[col] *= 100

add_table(frame.round(3))

doc.add_heading(

    "2. Anatomijos integracijos poveikis",level=1
)

frame = ablation[

    ablation.dataset.eq("TEST515")

    & ablation.metric.eq("top1_hit")

][[

    "corrected_method",

    "raw_value",

    "corrected_value",

    "corrected_minus_raw"
]].copy()

for col in frame.columns[1:]:

    frame[col] *= 100

add_table(frame.round(3))

doc.add_heading(

    "3. Statistinis rezultatų pagrindimas",level=1
)

add_table(

    bootstrap_table[[

        "comparator",

        "difference",

        "ci95_lower",

        "ci95_upper"

    ]].round(3)
)

doc.add_heading(

    "4. Grad-CAM ir detektorių papildomumas",level=1
)

add_table(complementarity)

doc.add_heading(

    "5. Tyrimo paveikslai",level=1
)

for name in [

    "Frozen_CAM_TopK_Comparison",

    "Direct_Anatomy_Correction",

    "CAM_A_Anatomy_Control_Comparison",

    "Individual_CAM_Algorithm_Comparison",

    "Bootstrap_CAM_A_TEST515_ALL_POSITIVE",

    "CAM_Detector_Complementarity",

    "Classifier_FN_CAM_Detector_Complementarity",

    "CAM_Computational_Performance"

]:

    doc.add_picture(

        str(FIGURES / f"{name}.png"),

        width=Inches(6)
    )

    doc.add_paragraph(name)

doc.add_heading(

    "6. Matematinės formulės",level=1
)

for title,equation,status in equations:

    doc.add_heading(title,level=2)

    doc.add_paragraph("Status: "+status)

    doc.add_paragraph(equation)

doc.add_heading(

    "7. FROZEN algoritmų konfigūracijos",level=1
)

for name,method in config["methods"].items():

    doc.add_heading(name,level=2)

    doc.add_paragraph(

        json.dumps(

            method,

            indent=2,

            ensure_ascii=False
        )
    )

doc.add_heading(

    "8. Metodika ir apribojimai",level=1
)

doc.add_paragraph(methodology)

doc.save(

    WORD / "TEST515_GradCAM_Research_Material.docx"
)


# ==================================================
# 26. Final integrity and archive report.
# ==================================================

verify_frozen()

for item in report["outputs"].values():

    verify(item)

for item in inference["outputs"].values():

    verify(item)

archive_records = []

for path in sorted(OUT.rglob("*")):

    if not path.is_file():

        continue

    if path.name in [

        "archive_manifest.csv",

        "archive_summary.json"

    ]:

        continue

    archive_records.append({

        "file": str(path.relative_to(OUT)),

        "size_bytes": path.stat().st_size,

        "sha256": sha(path)
    })

save_table(

    pd.DataFrame(archive_records),

    "archive_manifest",

    OUT
)

final_report = {

    "status":

        "TEST515_GRADCAM_ARCHIVE_COMPLETE",

    "total_methods": 165,

    "individual_cam_configurations": 150,

    "case_metric_rows": len(cases),

    "bootstrap_comparisons": len(bootstrap),

    "bootstrap_iterations": 5000,

    "original_test_artifacts_copied": copied,

    "historical_research_artifacts":

        len(historical_records),

    "mathematical_source_files":

        len(source_registry),

    "original_function_implementations":

        len(function_records),

    "mathematical_equations":

        len(equations),

    "standard_theoretical_equations":

        int(equation_frame.verification_status.eq(

            "STANDARD_DEFINITION"

        ).sum()),

    "verified_runtime_evaluation_equations":

        int(equation_frame.verification_status.ne(

            "STANDARD_DEFINITION"

        ).sum()),

    "source_parse_failures": parse_failures,

    "frozen_mathematical_components":

        len(configuration_records),

    "frozen_cam_recipes": len(method_config),

    "complete_symbolic_algorithm_transcription":

        False,

    "individual_heatmaps_registered":

        len(array_registry),

    "original_npz_files_verified":

        len(cache_registry),

    "original_heatmap_cache_size_mib":

        round(

            cache_registry.array_size_bytes.sum()

            / 1024**2,

            2
        ),

    "original_npz_files_duplicated":

        False,

    "external_heatmap_cache_required":

        True,

    "figure_files":

        len(list(FIGURES.glob("*"))),

    "visual_examples":

        len(visual_registry),

    "word_ready_tables":

        len(word_tables),

    "word_document_created":

        True,

    "archived_files":

        len(archive_records),

    "archive_size_mib":

        round(

            sum(r["size_bytes"] for r in archive_records)

            / 1024**2,

            2
        ),

    "new_model_inference": False,

    "parameter_optimization": False,

    "test_based_model_selection": False,

    "frozen_integrity_verified": True,

    "runtime_seconds": time.perf_counter()-START
}

(OUT / "archive_summary.json").write_text(

    json.dumps(

        final_report,

        indent=2,

        allow_nan=False
    ),

    encoding="utf-8"
)

print("\nPOST-ARCHIVE FROZEN INTEGRITY: PASS")

print("\nFINAL SUMMARY")

print(json.dumps(final_report,indent=2))

print("\nRESULTS:",OUT)

