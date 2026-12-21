import ast
import json
import hashlib
import shutil
import py_compile

from pathlib import Path

EXP = Path(__file__).resolve().parent

GRAD = EXP / "results/gradcam_mix_v1"

CORE = EXP / "gradcam_mix_core.py"

SOURCE = EXP / "optimize_gradcam_eigencam.py"

OUT = GRAD / "eigencam_optimization"

BACKUP = OUT / "gradcam_mix_core_original.py"

REPORT = OUT / "eigencam_optimization_report.json"


def sha256_file(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


report = json.loads(
    REPORT.read_text(encoding="utf-8-sig")
)

assert report["status"] == (
    "EIGENCAM_OPTIMIZATION_EVALUATED"
)

assert report["recommended_implementation"] == (
    "SCIPY_ITERATIVE"
)

assert sha256_file(CORE) == report["core_sha256"]

assert not (
    GRAD / "final_component/_FROZEN.json"
).exists()

selected = next(

    row for row in report["summary"]

    if row["method"] == "SCIPY_ITERATIVE"
)

assert selected["checks"] == 45

assert selected["passed"] == 45

assert selected["max_difference"] <= 1e-5

original = CORE.read_text(
    encoding="utf-8-sig"
)

source = SOURCE.read_text(
    encoding="utf-8-sig"
)

tree = ast.parse(source)

required = [

    "centered_matrix",

    "projection_to_map",

    "eigencam_subset",

    "eigencam_iterative"
]

functions = {}

for node in tree.body:

    if isinstance(node, ast.FunctionDef):

        if node.name in required:

            functions[node.name] = (
                ast.get_source_segment(
                    source,
                    node
                )
            )

assert set(functions) == set(required)

assert original.count(
    "def compute_eigencam(activation):"
) == 1

assert not BACKUP.exists(), (
    "Backup already exists. Review before rerunning."
)

shutil.copy2(CORE, BACKUP)

assert sha256_file(BACKUP) == (
    report["core_sha256"]
)

updated = original.replace(

    "def compute_eigencam(activation):",

    "def compute_eigencam_original(activation):",

    1
)

implementation = """

# ==================================================
# Validated iterative EigenCAM implementation.
# ==================================================

from scipy.linalg import eigh

from scipy.sparse.linalg import (
    eigsh,
    LinearOperator,
    ArpackNoConvergence,
    ArpackError
)

SEED = 20261216

"""

implementation += "\n\n".join(

    functions[name]

    for name in required
)

implementation += """

EIGENCAM_STATS = {

    "iterative_calls": 0,

    "fallback_calls": 0
}


def compute_eigencam(activation):

    EIGENCAM_STATS["iterative_calls"] += 1

    try:

        result = eigencam_iterative(
            activation
        )

        if not np.isfinite(result).all():

            raise FloatingPointError(
                "Non-finite EigenCAM result."
            )

        return result

    except (

        ArpackNoConvergence,

        ArpackError,

        np.linalg.LinAlgError,

        FloatingPointError
    ):

        EIGENCAM_STATS["fallback_calls"] += 1

        return compute_eigencam_original(
            activation
        )


"""

marker = "def compute_native_maps("

assert updated.count(marker) == 1

updated = updated.replace(

    marker,

    implementation + "\n\n" + marker,

    1
)

try:

    CORE.write_text(
        updated,
        encoding="utf-8"
    )

    py_compile.compile(

        str(CORE),

        doraise=True
    )

except Exception:

    shutil.copy2(BACKUP, CORE)

    raise

result = {

    "status": "EIGENCAM_OPTIMIZATION_APPLIED",

    "implementation": "SCIPY_ITERATIVE",

    "fallback": "ORIGINAL_EIGH",

    "equivalence_checks": 45,

    "equivalence_checks_passed": 45,

    "maximum_observed_map_difference":

        selected["max_difference"],

    "observed_eigencam_speedup":

        selected["total_speedup"],

    "original_core_sha256":

        sha256_file(BACKUP),

    "optimized_core_sha256":

        sha256_file(CORE),

    "optimization_source_sha256":

        sha256_file(SOURCE),

    "syntax_check_pass": True,

    "optimized_core_gpu_verified": False,

    "model_weights_modified": False,

    "test_images_used": False
}

(OUT / "optimization_application_report.json").write_text(

    json.dumps(result, indent=2),

    encoding="utf-8"
)

print("=" * 90)

print("EIGENCAM OPTIMIZATION APPLIED")

print("=" * 90)

print(json.dumps(result, indent=2))

