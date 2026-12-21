import gc
import json
import time
import hashlib

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from classifier_mix_models import (
    load_model,
    read_image,
    build_model_transform,
    predict_batch,
    sha256_file
)

EXP = Path(__file__).resolve().parent
MAIN = EXP.parent
ROOT = EXP / "results/classifier_mix_v1"

OUT = ROOT / "benchmark_final"
OUT.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda:0"
SEED = 20261215
N_IMAGES = 20
WARMUP = 5
REPEATS = 3

assert torch.cuda.is_available()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

source_path = (
    EXP / "compare_classifier_mix_final_candidates.py"
)

source = source_path.read_text(
    encoding="utf-8-sig"
)

marker = "# Main OOF experiment"

assert marker in source

ns = {
    "__file__": str(source_path),
    "__name__": "stage4_reuse"
}

exec(
    compile(
        source.split(marker, 1)[0],
        str(source_path),
        "exec"
    ),
    ns
)

members = ns["members"]
ids = ns["ids"]
y = ns["y"]
P = ns["P"]
Z = ns["Z"]
groups = ns["groups"]
truth = ns["truth"]
inventory = ns["inventory"]

validated = pd.read_csv(
    ROOT / "model_validation/model_validation.csv"
).set_index("model_id")

clip = ns["clip"]
fit_core = ns["fit_core"]
predict_core = ns["predict_core"]
best_threshold = ns["best_threshold"]
inner_calibration = ns["inner_calibration"]
get_inner_splits = ns["get_inner_splits"]
prepare_inner_data = ns["prepare_inner_data"]
fit_calibrator = ns["fit_calibrator"]

definitions = {
    c["id"]: c.copy()
    for c in ns["CANDIDATES"]
}

mix_b1 = definitions["MIX_B"].copy()
mix_b1["id"] = "MIX_B1"
mix_b1["indices"] = list(
    mix_b1["indices"]
) + [
    members.index("V5_DenseNet_B")
]

mix_i = definitions["MIX_C"].copy()
mix_i["id"] = "MIX_I"
mix_i["indices"] = [
    i for i in mix_i["indices"]
    if members[i] != "V5_SwinTiny"
]

configs = [
    definitions["MIX_B"],
    mix_b1,
    definitions["MIX_G"],
    mix_i,
    definitions["MIX_D"],
    definitions["MIX_C"]
]

rng = np.random.default_rng(SEED)

positive = np.flatnonzero(y == 1)
negative = np.flatnonzero(y == 0)

chosen = np.concatenate([
    rng.choice(
        positive, N_IMAGES // 2,
        replace=False
    ),
    rng.choice(
        negative, N_IMAGES // 2,
        replace=False
    )
])

rng.shuffle(chosen)

cases = truth.iloc[chosen].copy()

cases.to_csv(
    OUT / "benchmark_validation_cases.csv",
    index=False,
    encoding="utf-8-sig"
)

print("=" * 80)
print("CLASSIFIER MIX - LIVE INFERENCE BENCHMARK")
print("=" * 80)

print("GPU:", torch.cuda.get_device_name(0))
print("PyTorch:", torch.__version__)
print("CUDA:", torch.version.cuda)

print(
    "GPU memory GB:",
    round(
        torch.cuda.get_device_properties(0)
        .total_memory / 1024**3, 2
    )
)

print("Validation images:", len(cases))
print("Repeats:", REPEATS)
print("Batch size: 1")
print("Precision: FP32")

# ==================================================
# Fit candidate components on all optimization VALID.
# These are benchmark-only fits, not final artifacts.
# ==================================================

fitted_configs = []

for config in configs:

    cols = list(config["indices"])

    names = [members[i] for i in cols]

    kind = config["type"]
    calibration = config["calibration"]

    z = Z[:, cols]
    p = P[:, cols]

    calibrators = None

    if calibration == "RAW":

        p_fit = clip(p)

    else:

        p_fit = inner_calibration(
            y, z, groups, calibration
        )

        calibrators = [
            fit_calibrator(
                y, z[:, i], calibration
            )
            for i in range(len(cols))
        ]

    fitted = fit_core(
        kind, y, p_fit, names
    )

    if kind == "GB_STACK":

        inner = prepare_inner_data(
            y,
            z,
            groups,
            get_inner_splits(y, groups),
            calibration
        )

        q_inner = np.full(
            len(y), np.nan
        )

        for data in inner:

            a = data["fit"]
            b = data["evaluate"]

            inner_model = fit_core(
                kind,
                y[a],
                data["p_fit"],
                names
            )

            q_inner[b] = predict_core(
                kind,
                inner_model,
                data["p_eval"],
                names
            )

        assert np.isfinite(q_inner).all()

        threshold = best_threshold(
            y, q_inner
        )

    else:

        q_fit = predict_core(
            kind, fitted,
            p_fit, names
        )

        threshold = best_threshold(
            y, q_fit
        )

    if kind == "PAIR":

        pair = fitted["pair"]

        names = [
            names[i] for i in pair
        ]

        cols = [
            cols[i] for i in pair
        ]

        fitted = {"pair": [0, 1]}

    fitted_configs.append({
        "candidate": config["id"],
        "models": names,
        "indices": cols,
        "kind": kind,
        "calibration": calibration,
        "calibrators": calibrators,
        "fitted": fitted,
        "threshold": threshold
    })

dense_id = "V5_DenseNet_B"

fitted_configs.append({
    "candidate": "DENSENET_V5_B",
    "models": [dense_id],
    "indices": [members.index(dense_id)],
    "kind": "INDIVIDUAL",
    "calibration": "RAW",
    "calibrators": None,
    "fitted": None,
    "threshold": best_threshold(
        y, P[:, members.index(dense_id)]
    )
})

# ==================================================
# Timing helpers
# ==================================================

def sync():
    torch.cuda.synchronize()


def clear_gpu():

    gc.collect()
    torch.cuda.empty_cache()
    sync()


def safe_image_path(value):

    path = Path(value).resolve()

    assert path.is_relative_to(MAIN.resolve())
    assert path.is_file()

    for part in path.parts:

        s = part.lower()

        assert not (
            "locked" in s
            or "holdout" in s
            or "test50" in s
            or "test212" in s
            or "test400" in s
            or "test515" in s
            or s.startswith("test_")
        ), path

    return path


def aggregate(config, probabilities, logits):

    p = np.asarray(
        probabilities, dtype=float
    ).reshape(1, -1)

    z = np.asarray(
        logits, dtype=float
    )

    if config["calibration"] != "RAW":

        p = np.array([[
            float(
                transform(
                    np.array([z[i]])
                )[0]
            )
            for i, transform in enumerate(
                config["calibrators"]
            )
        ]])

    p = clip(p)

    if config["kind"] == "INDIVIDUAL":

        return float(p[0, 0])

    return float(
        predict_core(
            config["kind"],
            config["fitted"],
            p,
            config["models"]
        )[0]
    )


def get_model(model_id):

    row = inventory.loc[model_id]

    model, state_hash = load_model(
        architecture=row.architecture,
        weights_path=row.weights,
        device=DEVICE,
        state_dict_key=row.state_dict_key,
        expected_sha256=row.sha256
    )

    assert state_hash == validated.loc[
        model_id, "state_dict_sha256"
    ]

    return model


# ==================================================
# Phase 1: individual live inference.
# All candidate models measured one at a time.
# ==================================================

model_ids = sorted({
    m
    for config in fitted_configs
    for m in config["models"]
})

individual_records = []
load_records = []
prediction_records = []

# Verify selected image bytes outside timing.

for row in cases.itertuples(index=False):

    path = safe_image_path(row.image_path)

    assert sha256_file(path) == row.sha256

for number, model_id in enumerate(
    model_ids, 1
):

    clear_gpu()

    size = int(
        validated.loc[model_id, "image_size"]
    )

    transform = build_model_transform(
        model_id, size
    )

    print(
        f"\n[{number}/{len(model_ids)}] "
        f"{model_id} | {size}px",
        flush=True
    )

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    model = get_model(model_id)

    sync()

    load_ms = (
        time.perf_counter() - start
    ) * 1000

    resident_mb = (
        torch.cuda.memory_allocated()
        / 1024**2
    )

    peak_load_mb = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    first = read_image(
        safe_image_path(
            cases.iloc[0].image_path
        )
    )

    warm = transform(first).unsqueeze(0)

    for _ in range(WARMUP):

        predict_batch(
            model,
            warm,
            device=DEVICE,
            use_amp=False
        )

    sync()

    torch.cuda.reset_peak_memory_stats()

    for repeat in range(1, REPEATS + 1):

        for row in cases.itertuples(index=False):

            path = safe_image_path(
                row.image_path
            )

            start = time.perf_counter()

            image = read_image(path)

            image_read_ms = (
                time.perf_counter() - start
            ) * 1000

            start = time.perf_counter()

            x = transform(
                image
            ).unsqueeze(0)

            preprocess_ms = (
                time.perf_counter() - start
            ) * 1000

            sync()

            start = time.perf_counter()

            logits, probs = predict_batch(
                model,
                x,
                device=DEVICE,
                use_amp=False
            )

            sync()

            inference_ms = (
                time.perf_counter() - start
            ) * 1000

            assert np.isfinite(logits).all()
            assert np.isfinite(probs).all()

            individual_records.append({
                "model_id": model_id,
                "repeat": repeat,
                "sha256": row.sha256,
                "image_read_ms": image_read_ms,
                "preprocess_ms": preprocess_ms,
                "inference_ms": inference_ms,
                "total_ms": (
                    image_read_ms
                    + preprocess_ms
                    + inference_ms
                )
            })

            prediction_records.append({
                "model_id": model_id,
                "repeat": repeat,
                "sha256": row.sha256,
                "logit": float(logits[0]),
                "probability": float(probs[0])
            })

    peak_mb = (
        torch.cuda.max_memory_allocated()
        / 1024**2
    )

    load_records.append({
        "model_id": model_id,
        "verified_load_ms": load_ms,
        "resident_gpu_mb": resident_mb,
        "peak_load_gpu_mb": peak_load_mb,
        "peak_inference_gpu_mb": peak_mb
    })

    print(
        f"  Load: {load_ms:.1f} ms | "
        f"Resident: {resident_mb:.1f} MB | "
        f"Peak inference: {peak_mb:.1f} MB"
    )

    del model
    clear_gpu()


individual = pd.DataFrame(individual_records)

live_predictions = pd.DataFrame(
    prediction_records
)

loads = pd.DataFrame(load_records)

individual.to_csv(
    OUT / "individual_live_timing.csv",
    index=False,
    encoding="utf-8-sig"
)

live_predictions.to_csv(
    OUT / "live_model_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

loads.to_csv(
    OUT / "model_loading_and_memory.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Phase 2: candidate end-to-end live benchmark.
# Resident ensemble when GPU capacity permits.
# ==================================================

live_records = []
candidate_records = []

for config in fitted_configs:

    name = config["candidate"]
    names = config["models"]

    clear_gpu()

    models = {}
    transforms = {}

    print(
        f"\nBENCHMARK {name} | "
        f"{len(names)} models",
        flush=True
    )

    torch.cuda.reset_peak_memory_stats()

    start = time.perf_counter()

    try:

        for model_id in names:

            models[model_id] = get_model(
                model_id
            )

            transforms[model_id] = (
                build_model_transform(
                    model_id,
                    int(
                        validated.loc[
                            model_id,
                            "image_size"
                        ]
                    )
                )
            )

        sync()

        load_ms = (
            time.perf_counter() - start
        ) * 1000

        first = read_image(
            safe_image_path(
                cases.iloc[0].image_path
            )
        )

        for _ in range(WARMUP):

            for model_id in names:

                x = transforms[model_id](
                    first
                ).unsqueeze(0)

                predict_batch(
                    models[model_id],
                    x,
                    device=DEVICE,
                    use_amp=False
                )

        sync()

        resident_mb = (
            torch.cuda.memory_allocated()
            / 1024**2
        )

        torch.cuda.reset_peak_memory_stats()

        current = []

        for repeat in range(
            1, REPEATS + 1
        ):

            for row in cases.itertuples(
                index=False
            ):

                sync()

                start_total = (
                    time.perf_counter()
                )

                start = time.perf_counter()

                image = read_image(
                    safe_image_path(
                        row.image_path
                    )
                )

                read_ms = (
                    time.perf_counter() - start
                ) * 1000

                prep_ms = 0.0
                infer_ms = 0.0

                probabilities = []
                logits = []

                # Reuse transformed tensors
                # where preprocessing is identical.

                tensor_cache = {}

                for model_id in names:

                    size = int(
                        validated.loc[
                            model_id,
                            "image_size"
                        ]
                    )

                    # All modern V4/V5 models
                    # use the same padding transform.
                    key = ("PADDING", size)

                    if key not in tensor_cache:

                        start = (
                            time.perf_counter()
                        )

                        tensor_cache[key] = (
                            transforms[model_id](
                                image
                            ).unsqueeze(0)
                        )

                        prep_ms += (
                            time.perf_counter()
                            - start
                        ) * 1000

                    x = tensor_cache[key]

                    sync()

                    start = (
                        time.perf_counter()
                    )

                    z, p = predict_batch(
                        models[model_id],
                        x,
                        device=DEVICE,
                        use_amp=False
                    )

                    sync()

                    infer_ms += (
                        time.perf_counter()
                        - start
                    ) * 1000

                    probabilities.append(
                        float(p[0])
                    )

                    logits.append(
                        float(z[0])
                    )

                start = time.perf_counter()

                score = aggregate(
                    config,
                    probabilities,
                    logits
                )

                decision = int(
                    score >= config["threshold"]
                )

                fusion_ms = (
                    time.perf_counter() - start
                ) * 1000

                sync()

                total_ms = (
                    time.perf_counter()
                    - start_total
                ) * 1000

                assert np.isfinite(score)

                current.append({
                    "candidate": name,
                    "repeat": repeat,
                    "sha256": row.sha256,
                    "model_count": len(names),
                    "image_read_ms": read_ms,
                    "preprocess_ms": prep_ms,
                    "inference_ms": infer_ms,
                    "fusion_ms": fusion_ms,
                    "total_ms": total_ms,
                    "probability": score,
                    "prediction": decision
                })

        peak_mb = (
            torch.cuda.max_memory_allocated()
            / 1024**2
        )

        live_records.extend(current)

        candidate_records.append({
            "candidate": name,
            "model_count": len(names),
            "status": "RESIDENT_GPU_PASS",
            "models": ";".join(names),
            "threshold": config["threshold"],
            "verified_load_ms": load_ms,
            "resident_gpu_mb": resident_mb,
            "peak_inference_gpu_mb": peak_mb
        })

        total = np.array([
            r["total_ms"] for r in current
        ])

        print(
            f"  PASS | Mean: {total.mean():.2f} ms | "
            f"P95: {np.percentile(total, 95):.2f} ms | "
            f"VRAM peak: {peak_mb:.1f} MB",
            flush=True
        )

    except torch.cuda.OutOfMemoryError:

        candidate_records.append({
            "candidate": name,
            "model_count": len(names),
            "status": "RESIDENT_GPU_OOM",
            "models": ";".join(names),
            "threshold": config["threshold"]
        })

        print(
            "  GPU memory insufficient "
            "for resident ensemble.",
            flush=True
        )

    finally:

        models.clear()
        transforms.clear()

        clear_gpu()


live = pd.DataFrame(live_records)
candidate_status = pd.DataFrame(
    candidate_records
)

live.to_csv(
    OUT / "ensemble_live_timing.csv",
    index=False,
    encoding="utf-8-sig"
)

candidate_status.to_csv(
    OUT / "ensemble_gpu_status.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==================================================
# Summaries
# ==================================================

summary_records = []

for config in fitted_configs:

    name = config["candidate"]
    names = config["models"]

    frame = live[
        live.candidate == name
    ]

    status = candidate_status[
        candidate_status.candidate == name
    ].iloc[0]

    single = individual[
        individual.model_id.isin(names)
    ]

    serial_estimate = float(
        single.groupby("model_id")
        .inference_ms.mean().sum()
    )

    record = {
        "candidate": name,
        "models": len(names),
        "status": status.status,
        "estimated_serial_inference_ms":
            serial_estimate,
        "verified_load_ms":
            status.get("verified_load_ms", np.nan),
        "resident_gpu_mb":
            status.get("resident_gpu_mb", np.nan),
        "peak_gpu_mb":
            status.get(
                "peak_inference_gpu_mb",
                np.nan
            )
    }

    if len(frame):

        record.update({
            "measurements": len(frame),
            "mean_total_ms":
                frame.total_ms.mean(),
            "p50_total_ms":
                frame.total_ms.quantile(0.50),
            "p95_total_ms":
                frame.total_ms.quantile(0.95),
            "mean_preprocess_ms":
                frame.preprocess_ms.mean(),
            "mean_inference_ms":
                frame.inference_ms.mean(),
            "mean_fusion_ms":
                frame.fusion_ms.mean()
        })

    summary_records.append(record)

summary = pd.DataFrame(
    summary_records
)

summary.to_csv(
    OUT / "benchmark_summary.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nLIVE INFERENCE BENCHMARK")

print(
    summary[[
        "candidate",
        "models",
        "status",
        "mean_total_ms",
        "p50_total_ms",
        "p95_total_ms",
        "mean_preprocess_ms",
        "mean_inference_ms",
        "mean_fusion_ms",
        "peak_gpu_mb"
    ]].round(3).to_string(index=False)
)

print("\nINDIVIDUAL MODEL LOADING AND MEMORY")

print(
    loads.round(2)
    .to_string(index=False)
)

print("\nENSEMBLE GPU RESIDENCY")

print(
    candidate_status[[
        "candidate",
        "model_count",
        "status"
    ]].to_string(index=False)
)

report = {
    "status": "COMPLETED",
    "gpu": torch.cuda.get_device_name(0),
    "precision": "FP32",
    "batch_size": 1,
    "validation_images": len(cases),
    "repeats": REPEATS,
    "warmup_iterations": WARMUP,
    "individual_models": len(model_ids),
    "candidate_methods": len(fitted_configs),
    "individual_timing_measurements":
        len(individual),
    "ensemble_timing_measurements":
        len(live),
    "resident_gpu_pass": int(
        (
            candidate_status.status
            == "RESIDENT_GPU_PASS"
        ).sum()
    ),
    "resident_gpu_oom": int(
        (
            candidate_status.status
            == "RESIDENT_GPU_OOM"
        ).sum()
    ),
    "benchmark_parameters_fitted_on_valid": True,
    "benchmark_not_accuracy_evaluation": True,
    "test_datasets_accessed": False,
    "neural_network_retraining": False,
    "final_classifier_frozen": False
}

(OUT / "benchmark_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")
print(json.dumps(report, indent=2))

print("\nRESULTS:", OUT)

