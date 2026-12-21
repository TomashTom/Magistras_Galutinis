import gc
import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd

import torch

from PIL import Image

from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh, LinearOperator

from classifier_mix_models import (
    load_model,
    prepare_model_image
)

from gradcam_mix_core import (
    compute_eigencam,
    normalize_map,
    resolve_module,
    to_nchw,
    LAYER_REGISTRY
)

EXP = Path(__file__).resolve().parent

CLS = EXP / "results/classifier_mix_v1"
GRAD = EXP / "results/gradcam_mix_v1"

VAL = GRAD / "validation_final"

OUT = GRAD / "eigencam_optimization"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 1e-12
SEED = 20261216
REPEATS = 3

print("=" * 90)
print("EIGENCAM - NUMERICAL EQUIVALENCE AND OPTIMIZATION")
print("=" * 90)


def read_json(path):

    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha256_file(path):

    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            h.update(block)

    return h.hexdigest()


lock_path = VAL / "_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FROZEN"

verification = read_json(
    GRAD / "core_verification"
    / "core_verification_report.json"
)

assert verification["status"] == (
    "GRADCAM_CORE_VERIFIED"
)

core_path = EXP / "gradcam_mix_core.py"

assert sha256_file(core_path) == (
    verification["core_sha256"]
)

assert sha256_file(lock_path) == (
    verification["validation_lock_sha256"]
)

assert torch.cuda.is_available()

inventory_path = (
    CLS / "inventory/classifier_model_inventory.csv"
)

assert sha256_file(inventory_path) == (
    lock["classifier_inventory_sha256"]
)

inventory = pd.read_csv(inventory_path)

entry = lock["cohorts"]["MODERN_COMMON"]
manifest = Path(entry["path"])

assert sha256_file(manifest) == entry["sha256"]

valid = pd.read_csv(
    manifest,
    dtype={"sha256": str}
)

selected_ids = [
    "V5_DenseNet_D",
    "V5_ConvNeXtTiny",
    "V5_EfficientNetV2S",
    "V5_ResNet50",
    "V5_SwinTiny"
]

selected_models = inventory[
    inventory.model_id.isin(selected_ids)
]

assert len(selected_models) == 5

selected_cases = pd.concat([

    valid[
        valid.source.eq(source)
        & valid.label.eq(1)
    ].sort_values("sha256").head(1)

    for source in [
        "BoneFract",
        "MURA",
        "PediaSHF"
    ]

], ignore_index=True)

assert len(selected_cases) == 3


# ==================================================
# Alternative EigenCAM implementations.
# ==================================================

def centered_matrix(activation):

    c, h, w = activation.shape

    matrix = activation.reshape(
        c, h * w
    ).T.astype(np.float64)

    matrix -= matrix.mean(
        axis=0,
        keepdims=True
    )

    return matrix, h, w


def projection_to_map(
    value,
    vector,
    h,
    w
):

    projection = vector * np.sqrt(
        max(float(value), 0.0)
    )

    if abs(projection.min()) > abs(projection.max()):

        projection = -projection

    return normalize_map(
        projection.reshape(h, w)
    )


def eigencam_subset(activation):

    matrix, h, w = centered_matrix(
        activation
    )

    if np.max(np.abs(matrix)) <= EPS:

        return np.zeros(
            (h, w),
            dtype=np.float32
        )

    gram = matrix @ matrix.T

    n = gram.shape[0]

    values, vectors = eigh(

        gram,

        subset_by_index=[n - 1, n - 1],

        driver="evr",

        check_finite=False
    )

    return projection_to_map(

        values[-1],

        vectors[:, -1],

        h, w
    )


def eigencam_iterative(activation):

    matrix, h, w = centered_matrix(
        activation
    )

    if np.max(np.abs(matrix)) <= EPS:

        return np.zeros(
            (h, w),
            dtype=np.float32
        )

    n = matrix.shape[0]

    if n < 3:

        return eigencam_subset(
            activation
        )

    # Matrix-free multiplication:
    # (A @ A.T) @ x = A @ (A.T @ x)

    operator = LinearOperator(

        shape=(n, n),

        matvec=lambda x: (
            matrix @ (matrix.T @ x)
        ),

        dtype=np.float64
    )

    rng = np.random.default_rng(SEED)

    v0 = rng.standard_normal(n)

    values, vectors = eigsh(

        operator,

        k=1,

        which="LA",

        v0=v0,

        tol=1e-10,

        maxiter=max(1000, n * 5)
    )

    return projection_to_map(

        values[-1],

        vectors[:, -1],

        h, w
    )


METHODS = {

    "ORIGINAL_EIGH": compute_eigencam,

    "SCIPY_SUBSET": eigencam_subset,

    "SCIPY_ITERATIVE": eigencam_iterative
}


def measure(function, activation):

    # Untimed warmup.

    result = function(activation)

    timings = []

    for _ in range(REPEATS):

        t0 = time.perf_counter()

        result = function(activation)

        timings.append(
            (time.perf_counter() - t0) * 1000
        )

    return result, float(np.median(timings))


def resolve_path(value):

    path = Path(value)

    if path.is_absolute():
        return path

    for root in [EXP, EXP.parent]:

        candidate = root / path

        if candidate.is_file():

            return candidate

    raise FileNotFoundError(path)


records = []

print("\nREAL CLASSIFIER ACTIVATION BENCHMARK")

for row in selected_models.itertuples(
    index=False
):

    model, state_hash = load_model(

        row.architecture,

        resolve_path(row.weights),

        device="cuda:0",

        state_dict_key=row.state_dict_key,

        expected_sha256=row.sha256
    )

    model.eval()
    model.float()

    activations = {}
    hooks = []

    def make_hook(name):

        def hook(module, inputs, output):

            activations[name] = (
                output.detach()
            )

        return hook

    for name, path in LAYER_REGISTRY[
        row.architecture
    ].items():

        module = resolve_module(
            model, path
        )

        hooks.append(
            module.register_forward_hook(
                make_hook(name)
            )
        )

    print("\nMODEL:", row.model_id)

    try:

        for case in selected_cases.itertuples(
            index=False
        ):

            path = Path(case.image_path)

            assert sha256_file(path) == (
                case.sha256
            )

            with Image.open(path) as im:

                assert im.getexif().get(274, 1) == 1

                image = im.convert("RGB")

            # All five selected models were verified
            # with input size 320 in Stage 11.3B.

            tensor = prepare_model_image(

                image,

                row.model_id,

                320

            ).unsqueeze(0).cuda()

            activations.clear()

            with torch.no_grad():

                model(tensor)

            torch.cuda.synchronize()

            for layer in LAYER_REGISTRY[
                row.architecture
            ]:

                activation = to_nchw(

                    activations[layer],

                    row.architecture

                )[0].float().cpu().numpy()

                baseline, baseline_ms = measure(

                    compute_eigencam,

                    activation
                )

                for method, function in METHODS.items():

                    if method == "ORIGINAL_EIGH":

                        actual = baseline
                        elapsed = baseline_ms

                    else:

                        actual, elapsed = measure(
                            function,
                            activation
                        )

                    assert actual.shape == (
                        baseline.shape
                    )

                    assert np.isfinite(actual).all()

                    difference = np.abs(
                        actual - baseline
                    )

                    reference_peak = np.unravel_index(

                        np.argmax(baseline),

                        baseline.shape
                    )

                    actual_peak = np.unravel_index(

                        np.argmax(actual),

                        actual.shape
                    )

                    peak_distance = float(

                        np.linalg.norm(

                            np.asarray(reference_peak)

                            - np.asarray(actual_peak)
                        )
                    )

                    max_difference = float(
                        difference.max()
                    )

                    mean_difference = float(
                        difference.mean()
                    )

                    passed = (

                        max_difference <= 1e-5

                        and (

                            peak_distance == 0

                            or np.isclose(

                                baseline[actual_peak],

                                baseline[reference_peak],

                                atol=1e-5,

                                rtol=0
                            )
                        )
                    )

                    records.append({

                        "model_id": row.model_id,

                        "architecture": row.architecture,

                        "sha256": case.sha256,

                        "source": case.source,

                        "layer": layer,

                        "native_height":
                            activation.shape[1],

                        "native_width":
                            activation.shape[2],

                        "method": method,

                        "median_ms": elapsed,

                        "original_ms": baseline_ms,

                        "speedup":

                            baseline_ms / max(
                                elapsed, EPS
                            ),

                        "max_difference":
                            max_difference,

                        "mean_difference":
                            mean_difference,

                        "peak_distance_cells":
                            peak_distance,

                        "passed": passed
                    })

                print(

                    f"{case.source:<10}"

                    f" | {layer}"

                    f" | original={baseline_ms:.2f} ms",

                    flush=True
                )

            del tensor

    finally:

        for hook in hooks:
            hook.remove()

        activations.clear()

        del model

        gc.collect()
        torch.cuda.empty_cache()


# ==================================================
# Results.
# ==================================================

results = pd.DataFrame(records)

assert len(results) == 135

results.to_csv(

    OUT / "eigencam_equivalence_checks.csv",

    index=False,

    encoding="utf-8-sig"
)

summary = results.groupby(
    "method"
).agg(

    checks=("passed", "size"),

    passed=("passed", "sum"),

    mean_ms=("median_ms", "mean"),

    median_ms=("median_ms", "median"),

    max_ms=("median_ms", "max"),

    max_difference=("max_difference", "max"),

    mean_difference=("mean_difference", "mean")

).reset_index()

baseline_total = results.loc[

    results.method.eq("ORIGINAL_EIGH"),

    "median_ms"

].sum()

for method in summary.method:

    total = results.loc[

        results.method.eq(method),

        "median_ms"

    ].sum()

    summary.loc[

        summary.method.eq(method),

        "total_speedup"

    ] = baseline_total / max(total, EPS)

summary.to_csv(

    OUT / "eigencam_method_summary.csv",

    index=False,

    encoding="utf-8-sig"
)

print("\nEIGENCAM IMPLEMENTATION COMPARISON")

print(
    summary.round(8).to_string(index=False)
)

architecture_summary = results.groupby([

    "architecture",

    "method"

]).agg(

    mean_ms=("median_ms", "mean"),

    passed=("passed", "sum"),

    max_difference=("max_difference", "max")

).reset_index()

print("\nARCHITECTURE SUMMARY")

print(
    architecture_summary.round(8)
    .to_string(index=False)
)

eligible = summary[

    summary.passed.eq(summary.checks)

    & summary.method.ne("ORIGINAL_EIGH")

].sort_values(
    "mean_ms"
)

recommended = (

    str(eligible.iloc[0].method)

    if len(eligible)

    else "ORIGINAL_EIGH"
)

report = {

    "status":
        "EIGENCAM_OPTIMIZATION_EVALUATED",

    "models": 5,

    "images": 3,

    "activation_tensors": 45,

    "implementations": 3,

    "comparison_records": len(results),

    "repeats_per_measurement": REPEATS,

    "recommended_implementation":
        recommended,

    "summary":

        summary.to_dict(
            orient="records"
        ),

    "core_modified": False,

    "model_weights_modified": False,

    "test_images_used": False,

    "core_sha256":
        sha256_file(core_path),

    "validation_lock_sha256":
        sha256_file(lock_path)
}

(OUT / "eigencam_optimization_report.json").write_text(

    json.dumps(report, indent=2),

    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

