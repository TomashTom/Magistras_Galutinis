import ast
import json
import hashlib
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from ultralytics import YOLO
from anatomy_mix_final import AnatomyMIX

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EXP = Path(__file__).resolve().parent
RESULTS = EXP / "results"
FUSION = RESULTS / "fusion_v6"
FINAL = FUSION / "final_component"

OUT = FUSION / "final_test_evaluation/TEST50"
EVAL = OUT / "evaluation"

FIGURES = EVAL / "figures"
MASKS = EVAL / "masks"
VISUALS = EVAL / "visual_examples"

for path in [EVAL, FIGURES, MASKS, VISUALS]:
    path.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

NAMES = {
    0: "Distal",
    1: "Proximal",
    2: "Shaft"
}

SEED = 20261216
N_BOOT = 10000

print("=" * 75)
print("FUSION V6 - FINAL TEST50 ANATOMY EVALUATION")
print("=" * 75)


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def sha(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:

        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def entry(path):
    path = Path(path).resolve()

    return {
        "path": str(path),
        "sha256": sha(path)
    }


def verify(item):
    path = Path(item["path"])
    assert path.is_file(), path
    assert sha(path) == item["sha256"], path
    return path


def save_table(name, frame):
    path = EVAL / f"{name}.csv"

    frame.to_csv(
        path,
        index=False,
        encoding="utf-8-sig"
    )

    return entry(path)


# ==================================================
# 1. Verify frozen Fusion V6 and evaluation inputs.
# ==================================================

lock_path = FINAL / "fusion_v6_FROZEN.json"
lock = read_json(lock_path)

assert lock["status"] == "FULL_FUSION_V6_FROZEN"

assert sha(lock_path) == (
    FINAL / "fusion_v6_FROZEN.sha256"
).read_text(encoding="utf-8-sig").split()[0]

verify(lock["configuration"])
verify(lock["source_code"])

for component in lock["frozen_components"].values():
    for item in component.values():
        verify(item)

for item in lock["algorithm_dependencies"].values():
    verify(item)

for item in lock["model_artifacts"].values():
    verify(item)

input_path = OUT / "test50_evaluation_inputs_report.json"
inputs = read_json(input_path)

assert inputs["status"] == "TEST50_EVALUATION_INPUTS_READY"

verify(inputs["fusion_frozen_lock"])

manifest = pd.read_csv(
    verify(inputs["evaluation_manifest"])
)

inventory = pd.read_csv(
    verify(inputs["model_inventory"])
)

assert len(manifest) == 50
assert len(inventory) == 7

protected = pd.read_csv(
    verify(lock["protected_test_registry"]),
    dtype=str
)

protected_ids = set(
    protected.loc[
        protected.test_set.eq("TEST50"),
        "sha256"
    ]
)

assert set(manifest.original_sha256) == protected_ids

print("Fusion V6 FROZEN: PASS")
print("TEST50 evaluation inputs: PASS")

# Verify all individual historical model weights.

for row in inventory.itertuples(index=False):

    assert sha(row.weights) == row.weights_sha256, row.model

print("Historical anatomy model weights: PASS")

for row in manifest.itertuples(index=False):

    assert sha(row.image_path) == row.image_sha256
    assert sha(row.label_path) == row.label_sha256

print("All 50 images and annotations: PASS")


# ==================================================
# 2. Load original metric definitions.
# ==================================================

metric_source = verify(inputs["original_metric_source"])

tree = ast.parse(
    metric_source.read_text(encoding="utf-8-sig")
)

required = {
    "safe_div",
    "read_ground_truth",
    "mask_metrics",
    "zone_overlap",
    "summarize"
}

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in required
]

assert {node.name for node in functions} == required

namespace = {
    "np": np,
    "pd": pd,
    "cv2": cv2,
    "Path": Path,
    "NAMES": NAMES
}

module = ast.Module(
    body=functions,
    type_ignores=[]
)

exec(
    compile(module, str(metric_source), "exec"),
    namespace
)

read_ground_truth = namespace["read_ground_truth"]
mask_metrics = namespace["mask_metrics"]
zone_overlap = namespace["zone_overlap"]
summarize = namespace["summarize"]

print("Original VALID metric functions: PASS")


# ==================================================
# 3. GPU initialization and frozen anatomy settings.
# ==================================================

assert torch.cuda.is_available()

torch.cuda.init()
torch.cuda.set_device(0)

probe = torch.zeros(1, device="cuda:0")
torch.cuda.synchronize()

del probe
torch.cuda.empty_cache()

torch.cuda.reset_peak_memory_stats(
    torch.device("cuda:0")
)

anatomy_config_path = verify(
    lock["frozen_components"]["ANATOMY"]["configuration"]
)

anatomy_config = read_json(anatomy_config_path)

settings = anatomy_config["inference"]

MIX_METHODS = list(anatomy_config["methods"])
MODERN_MODELS = set(anatomy_config["models"])

assert len(MIX_METHODS) == 5
assert "MIX_E" in MIX_METHODS

print("\nGPU:", torch.cuda.get_device_name(0))

print("Frozen inference settings:")
print(json.dumps(settings, indent=2))

anatomy_mix = AnatomyMIX(
    config_path=anatomy_config_path,
    device=0,
    verify_hashes=True
)

assert set(anatomy_mix.models) == MODERN_MODELS

historical_models = {}

for row in inventory.itertuples(index=False):

    if row.model in MODERN_MODELS:

        continue

    historical_models[row.model] = YOLO(
        str(row.weights)
    )

assert len(historical_models) == 4

print("Individual anatomy models:", len(inventory))
print("Frozen MIX methods:", MIX_METHODS)


# ==================================================
# 4. Historical model inference.
#
# Uses identical inference settings to the frozen
# Anatomy MIX runtime.
# ==================================================

def predict_historical(model, rgb):

    height, width = rgb.shape[:2]

    torch.cuda.synchronize()

    start = time.perf_counter()

    result = model.predict(
        source=cv2.cvtColor(
            rgb, cv2.COLOR_RGB2BGR
        ),
        imgsz=settings["imgsz"],
        conf=settings["confidence"],
        iou=settings["nms_iou"],
        retina_masks=True,
        augment=False,
        device=0,
        verbose=False,
        save=False
    )[0]

    torch.cuda.synchronize()

    elapsed = (
        time.perf_counter()-start
    )*1000

    masks = np.zeros(
        (3,height,width),
        dtype=bool
    )

    confidence = np.zeros(
        3,dtype=np.float32
    )

    instances = np.zeros(
        3,dtype=np.int32
    )

    if result.masks is not None:

        values = (
            result.masks.data
            .detach().cpu().numpy()
        )

        classes = (
            result.boxes.cls
            .detach().cpu().numpy()
            .astype(int)
        )

        scores = (
            result.boxes.conf
            .detach().cpu().numpy()
        )

        assert len(values) == len(classes) == len(scores)

        for mask, cls, score in zip(
            values,classes,scores
        ):

            assert cls in NAMES

            assert mask.shape == (height,width)

            masks[cls] |= mask > 0.5

            confidence[cls] = max(
                confidence[cls],float(score)
            )

            instances[cls] += 1

    return {
        "masks": masks,
        "class_confidence": confidence,
        "instances": instances,
        "elapsed_ms": elapsed
    }


# ==================================================
# 5. Warm-up using one existing VALID image.
#
# Do not use TEST50 to optimize parameters.
# ==================================================

prep = read_json(
    FUSION / "validation_preparation"
    / "fusion_validation_preparation_report.json"
)

valid = pd.read_csv(
    verify(prep["validation_manifest"])
)

warmup_path = Path(valid.iloc[0].image_path)

assert sha(warmup_path) == valid.iloc[0].sha256

assert valid.iloc[0].sha256 not in protected_ids

warmup_bgr = cv2.imread(str(warmup_path))
assert warmup_bgr is not None

warmup_rgb = cv2.cvtColor(
    warmup_bgr,cv2.COLOR_BGR2RGB
)

anatomy_mix.predict_individual(
    str(warmup_path)
)

for model in historical_models.values():
    predict_historical(model,warmup_rgb)

print("VALID-only GPU warm-up: PASS")

torch.cuda.reset_peak_memory_stats(
    torch.device("cuda:0")
)


# ==================================================
# 6. Evaluation helpers and visualizations.
# ==================================================

records = []
timings = []

ZONE_COLORS = np.asarray([
    [245,90,90],
    [75,190,115],
    [70,140,245]
],dtype=np.float32)


def overlay(rgb,masks):

    out = rgb.astype(np.float32).copy()

    for index in range(3):

        mask = masks[index].astype(bool)

        out[mask] = (
            0.55*out[mask]
            + 0.45*ZONE_COLORS[index]
        )

    return np.clip(
        out,0,255
    ).astype(np.uint8)


def visualize(case_id,rgb,gt,predictions):

    selected = [
        "A2_V2",
        "A5_V5_Original",
        "A6_V5_Refined",
        "A7_V5_Refined_V2",
        "MIX_E"
    ]

    fig,axes = plt.subplots(
        2,3,figsize=(11,8)
    )

    panels = [
        ("Ground truth",gt)
    ]

    panels.extend([
        (method,predictions[method]["masks"])
        for method in selected
        if method in predictions
    ])

    for ax in axes.ravel():
        ax.axis("off")

    for ax,(name,masks) in zip(
        axes.ravel(),panels
    ):

        ax.imshow(overlay(rgb,masks))
        ax.set_title(name,fontsize=10)

    fig.suptitle(
        f"TEST50 anatomy segmentation - {case_id}"
    )

    fig.tight_layout()

    fig.savefig(
        VISUALS / f"{case_id}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==================================================
# 7. FINAL TEST50 inference.
# ==================================================

for index,row in enumerate(
    manifest.itertuples(index=False),1
):

    image_path = Path(row.image_path)
    label_path = Path(row.label_path)

    bgr = cv2.imread(str(image_path))

    assert bgr is not None

    rgb = cv2.cvtColor(
        bgr,cv2.COLOR_BGR2RGB
    )

    height,width = rgb.shape[:2]

    gt = read_ground_truth(
        label_path,height,width
    )

    assert gt.any()

    individual = anatomy_mix.predict_individual(
        str(image_path)
    )

    assert set(individual) == MODERN_MODELS

    predictions = dict(individual)

    for method,model in historical_models.items():

        predictions[method] = predict_historical(
            model,rgb
        )

    modern_total_ms = sum(
        item["elapsed_ms"]
        for item in individual.values()
    )

    for method in MIX_METHODS:

        result = anatomy_mix.fuse(
            individual,
            method=method
        )

        predictions[method] = {
            **result,
            "elapsed_ms":
                modern_total_ms + result["fusion_ms"]
        }

    assert len(predictions) == 12

    archive = {
        "ground_truth": gt.astype(np.uint8)
    }

    for method,prediction in predictions.items():

        masks = np.asarray(
            prediction["masks"],
            dtype=bool
        )

        assert masks.shape == gt.shape

        archive[method] = masks.astype(np.uint8)

        overlap = zone_overlap(masks)

        elapsed_ms = float(
            prediction["elapsed_ms"]
        )

        timings.append({
            "case_id": row.review_id,
            "sha256": row.original_sha256,
            "method": method,
            "elapsed_ms": elapsed_ms
        })

        for cls,zone in NAMES.items():

            metrics = mask_metrics(
                gt[cls],masks[cls]
            )

            records.append({
                "group": "TEST50",
                "model": method,
                "case_id": row.review_id,
                "sha256": row.original_sha256,
                "patient_group": row.patient_group,
                "region": row.region,
                "zone": zone,
                "zone_overlap": overlap,
                "elapsed_ms": elapsed_ms,
                **metrics
            })

    np.savez_compressed(
        MASKS / f"{row.review_id}.npz",
        **archive
    )

    visualize(
        row.review_id,
        rgb,
        gt,
        predictions
    )

    if index % 5 == 0 or index == 50:

        print(
            f"IMAGE {index}/50"
            f" | methods=12"
            f" | zone rows={len(records)}",
            flush=True
        )


# ==================================================
# 8. Original validation summary metrics.
# ==================================================

cases = pd.DataFrame(records)
timing = pd.DataFrame(timings)

assert len(cases) == 50*12*3
assert len(timing) == 50*12

assert not cases.duplicated([
    "case_id","model","zone"
]).any()

summary = summarize(cases)

assert len(summary) == 12

summary = summary.sort_values(
    "macro_iou",
    ascending=False
)

print("\nTEST50 - OVERALL SEGMENTATION RESULTS")

print(summary[[
    "model",
    "macro_iou",
    "macro_dice",
    "zone_recall",
    "false_zone_rate",
    "missed_zones",
    "false_zones",
    "mean_inference_ms"
]].round(5).to_string(index=False))

print("\nTEST50 - INDIVIDUAL ANATOMICAL ZONES")

print(summary[[
    "model",
    "Distal_iou",
    "Proximal_iou",
    "Shaft_iou",
    "Distal_dice",
    "Proximal_dice",
    "Shaft_dice"
]].round(5).to_string(index=False))


# ==================================================
# 9. Region-specific metrics.
# ==================================================

regional_frames = []

for region,subset in cases.groupby("region"):

    current = subset.copy()
    current["group"] = region

    regional_frames.append(
        summarize(current)
    )

regional = pd.concat(
    regional_frames,
    ignore_index=True
)


# ==================================================
# 10. Timing summary.
# ==================================================

timing_summary = timing.groupby("method").elapsed_ms.agg(
    mean_ms="mean",
    median_ms="median",
    max_ms="max"
).reset_index()

p95 = timing.groupby("method").elapsed_ms.quantile(0.95)

timing_summary["p95_ms"] = (
    timing_summary.method.map(p95)
)


# ==================================================
# 11. Paired patient-group bootstrap.
#
# Macro IoU is calculated separately for the
# three anatomical zones in each bootstrap sample.
# ==================================================

methods = sorted(cases.model.unique())

present = cases[cases.gt_present].copy()

bootstrap_records = []

primary = present[
    present.model.eq("MIX_E")
]

for alternative in methods:

    if alternative == "MIX_E":
        continue

    other = present[
        present.model.eq(alternative)
    ]

    matched = primary[[
        "case_id",
        "patient_group",
        "zone",
        "iou",
        "dice"
    ]].merge(
        other[[
            "case_id",
            "zone",
            "iou",
            "dice"
        ]],
        on=["case_id","zone"],
        suffixes=("_primary","_alternative"),
        validate="one_to_one"
    )

    assert len(matched) == 140

    groups = sorted(
        matched.patient_group.unique()
    )

    rng = np.random.default_rng(SEED)

    samples = rng.integers(
        0,len(groups),
        size=(N_BOOT,len(groups))
    )

    for metric in ["iou","dice"]:

        numerator = np.zeros(
            (len(groups),3)
        )

        denominator = np.zeros(
            (len(groups),3)
        )

        for g_index,group in enumerate(groups):

            subset = matched[
                matched.patient_group.eq(group)
            ]

            for z_index,zone in NAMES.items():

                z = subset[
                    subset.zone.eq(zone)
                ]

                numerator[g_index,z_index] = (
                    z[f"{metric}_primary"]
                    - z[f"{metric}_alternative"]
                ).sum()

                denominator[g_index,z_index] = len(z)

        sums = numerator[samples].sum(axis=1)
        counts = denominator[samples].sum(axis=1)

        differences = np.divide(
            sums,counts,
            out=np.full_like(sums,np.nan),
            where=counts>0
        )

        distribution = differences.mean(axis=1)

        distribution = distribution[
            np.isfinite(distribution)
        ]

        observed = (
            numerator.sum(axis=0)
            / denominator.sum(axis=0)
        ).mean()

        bootstrap_records.append({
            "primary": "MIX_E",
            "alternative": alternative,
            "metric": f"macro_{metric}",
            "patient_groups": len(groups),
            "valid_bootstrap_iterations":
                len(distribution),
            "difference": float(observed),
            "ci95_lower":
                float(np.quantile(distribution,0.025)),
            "ci95_upper":
                float(np.quantile(distribution,0.975))
        })

bootstrap = pd.DataFrame(
    bootstrap_records
)

print("\nMIX_E PAIRED BOOTSTRAP - MACRO IOU")

print(
    bootstrap[
        bootstrap.metric.eq("macro_iou")
    ].round(5).to_string(index=False)
)


# ==================================================
# 12. Thesis-ready figures.
# ==================================================

figures = {}

for metric,title in [
    ("macro_iou","TEST50 - Macro IoU"),
    ("macro_dice","TEST50 - Macro Dice"),
    ("zone_recall","TEST50 - Anatomical zone recall")
]:

    frame = summary.sort_values(metric)

    colors = [
        "#176B87" if x == "MIX_E"
        else "#A8B4BF"
        for x in frame.model
    ]

    fig,ax = plt.subplots(
        figsize=(9,7)
    )

    bars = ax.barh(
        frame.model,
        frame[metric],
        color=colors
    )

    ax.set_xlim(0,1.12)
    ax.set_xlabel(metric.replace("_"," "))
    ax.set_title(title)

    ax.grid(axis="x",alpha=0.2)
    ax.set_axisbelow(True)

    for bar,value in zip(
        bars,frame[metric]
    ):

        ax.text(
            value+0.01,
            bar.get_y()+bar.get_height()/2,
            f"{value:.3f}",
            va="center",
            fontsize=9
        )

    fig.tight_layout()

    for extension in ["png","svg"]:

        path = FIGURES / (
            f"test50_{metric}.{extension}"
        )

        fig.savefig(
            path,
            dpi=600,
            bbox_inches="tight"
        )

        figures[
            f"{metric}_{extension}"
        ] = entry(path)

    plt.close(fig)


# ==================================================
# 13. Save final TEST50 artifacts.
# ==================================================

outputs = {
    "case_level_metrics": save_table(
        "test50_case_level_metrics",cases
    ),
    "overall_summary": save_table(
        "test50_overall_summary",summary
    ),
    "regional_summary": save_table(
        "test50_regional_summary",regional
    ),
    "individual_timings": save_table(
        "test50_individual_timings",timing
    ),
    "timing_summary": save_table(
        "test50_timing_summary",timing_summary
    ),
    "bootstrap": save_table(
        "test50_paired_bootstrap",bootstrap
    )
}

peak_allocated = (
    torch.cuda.max_memory_allocated(0)/1024**3
)

peak_reserved = (
    torch.cuda.max_memory_reserved(0)/1024**3
)

# Final integrity verification after TEST inference.

verify(lock["configuration"])
verify(lock["source_code"])

for component in lock["frozen_components"].values():
    for item in component.values():
        verify(item)

for item in lock["algorithm_dependencies"].values():
    verify(item)

for item in lock["model_artifacts"].values():
    verify(item)

for row in inventory.itertuples(index=False):
    assert sha(row.weights) == row.weights_sha256

report = {
    "status": "FUSION_V6_TEST50_EVALUATION_COMPLETE",
    "images": 50,
    "individual_models": 7,
    "mix_methods": 5,
    "total_methods": 12,
    "individual_model_inferences": 350,
    "mix_predictions": 250,
    "zone_evaluation_rows": len(cases),
    "ground_truth_present_zones": 140,
    "ground_truth_absent_zones": 10,
    "primary_method": "MIX_E",
    "bootstrap_iterations": N_BOOT,
    "bootstrap_comparisons": len(bootstrap),
    "multiple_comparison_correction_applied": False,
    "figures_saved": len(figures),
    "visual_examples_saved": len(
        list(VISUALS.glob("*.png"))
    ),
    "prediction_mask_archives": len(
        list(MASKS.glob("*.npz"))
    ),
    "peak_gpu_allocated_gb": peak_allocated,
    "peak_gpu_reserved_gb": peak_reserved,
    "model_weights_modified": False,
    "parameter_optimization": False,
    "test_based_model_selection": False,
    "frozen_integrity_verified": True,
    "historical_model_independence":
        "REQUIRES_MODEL_SPECIFIC_DISCLOSURE",
    "fusion_frozen_lock": entry(lock_path),
    "evaluation_inputs": entry(input_path),
    "original_metric_source": entry(metric_source),
    "outputs": outputs,
    "figures": figures,
    "runtime_seconds": time.perf_counter()-START
}

(EVAL / "test50_evaluation_report.json").write_text(
    json.dumps(
        report,
        indent=2,
        allow_nan=False
    ),
    encoding="utf-8"
)

print("\nFINAL SUMMARY")

print(json.dumps({
    key:value
    for key,value in report.items()
    if not isinstance(value,dict)
},indent=2))

print("\nRESULTS:",EVAL)

