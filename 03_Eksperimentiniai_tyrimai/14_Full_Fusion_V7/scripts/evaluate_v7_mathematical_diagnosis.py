
from pathlib import Path
from itertools import product
import json
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

V7 = Path(__file__).resolve().parents[1]
OUT = V7 / "results" / "mathematical_diagnosis"
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(V7 / "data" / "valid154_features.csv")

y = df.label.to_numpy(dtype=int)
folds = df.cam_fold.to_numpy()
groups = df.global_patient_group.to_numpy()

assert len(df) == 154
assert df.sha256.is_unique
assert len(np.unique(folds)) == 5

def feature(name):
    x = pd.to_numeric(df[name], errors="coerce").to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError(f"Missing/nonfinite feature: {name}")
    return x

def unit(name):
    x = feature(name)
    if np.any((x < -1e-8) | (x > 1+1e-8)):
        raise ValueError(f"Feature outside [0,1]: {name}")
    return np.clip(x, 0, 1)

b = unit("cls_b_score")
g = unit("cls_g_score")
u = unit("cls_disagreement")
v = unit("cls_positive_vote_fraction")

available = unit("loc_available")
anatomy = unit("loc_anatomy_available")

def optional_unit(name, mask):
    x = pd.to_numeric(
        df[name], errors="coerce"
    ).to_numpy(float)

    active = mask > 0

    if not np.isfinite(x[active]).all():
        raise ValueError(f"Missing active feature: {name}")

    if np.any((x[active] < -1e-8) | (x[active] > 1+1e-8)):
        raise ValueError(f"Invalid active feature: {name}")

    return np.where(active, np.clip(x, 0, 1), 0)

d = optional_unit("loc_detector_score", available)
c = optional_unit("loc_consensus", available)
cam = optional_unit("loc_cam_a_top1_inside", available)
a = optional_unit(
    "loc_anatomy_bbox_fraction",
    available * anatomy
)

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -30, 30)))

def logit(x):
    x = np.clip(x, 1e-6, 1-1e-6)
    return np.log(x / (1-x))

def metrics(y, score, threshold):
    pred = (score >= threshold).astype(int)

    tp = int(((y == 1) & (pred == 1)).sum())
    tn = int(((y == 0) & (pred == 0)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())

    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * tp / max(2*tp + fp + fn, 1)
    ba = (sens + spec) / 2

    return {
        "accuracy": (tp+tn)/len(y),
        "balanced_accuracy": ba,
        "sensitivity": sens,
        "specificity": spec,
        "precision": prec,
        "f1": f1,
        "objective": 0.5*ba + 0.5*f1,
        "tp": tp, "tn": tn,
        "fp": fp, "fn": fn
    }

registry = []
scores = []

def add(family, score, threshold=0.56, **params):
    score = np.clip(np.asarray(score, dtype=float), 0, 1)

    assert len(score) == len(y)
    assert np.isfinite(score).all()

    registry.append({
        "id": f"C{len(registry):05d}",
        "family": family,
        "threshold": float(threshold),
        **params
    })

    scores.append(score)

add("V6_BASELINE", b)
add("MIX_G_CONTROL", g, 0.68)

for t in np.arange(0.35, 0.751, 0.025):
    add("THRESHOLD_ONLY", b, round(float(t), 4))

for strength, band, support in product(
    [0.05, 0.10, 0.20, 0.30],
    [0.10, 0.20, 0.40],
    [0.25, 0.50, 0.75]
):
    evidence = d * c
    near = np.abs(b-0.56) <= band

    rescue = (
        (b < 0.56) & near &
        (evidence >= support) &
        (available > 0)
    )

    suppress = (
        (b >= 0.56) & near &
        (evidence <= 1-support) &
        (available > 0)
    )

    up = strength * evidence * rescue
    down = strength * (1-evidence) * suppress

    params = dict(
        strength=strength,
        band=band,
        support=support
    )

    add("V7_A_RESCUE", b+up, **params)
    add("V7_B_SUPPRESSION", b-down, **params)
    add("V7_C_BIDIRECTIONAL", b+up-down, **params)

for w, power in product(
    [0.05, 0.10, 0.20, 0.30, 0.40],
    [1, 2, 3]
):
    gate = w * c**power * available

    add(
        "V7_D_CONSENSUS",
        b + gate*(d-b),
        weight=w,
        power=power
    )

    gate = w * u**power * available

    add(
        "V7_E_UNCERTAINTY",
        b + gate*(d-b),
        weight=w,
        power=power
    )

for w, wc, wa in product(
    [0.10, 0.25, 0.50],
    [0.0, 0.25, 0.50],
    [0.0, 0.25]
):
    evidence = d * (
        (1-wc) + wc*cam
    ) * (
        (1-wa) + wa*a
    )

    score = b + w*available*(evidence-b)*u

    add(
        "V7_F_MULTIPLICATIVE",
        score,
        weight=w,
        cam_weight=wc,
        anatomy_weight=wa
    )

for w, power in product(
    [0.05, 0.10, 0.20, 0.40],
    [1, 2]
):
    score = sigmoid(
        logit(b) +
        w*c**power*available*logit(d)
    )

    add(
        "V7_G_LOG_ODDS",
        score,
        weight=w,
        power=power
    )

for w, power in product(
    [0.05, 0.10, 0.20, 0.40],
    [1, 2]
):
    score = b + w*u**power*(v-b)

    add(
        "V7_H_ADAPTIVE_VOTING",
        score,
        weight=w,
        power=power
    )

scores = np.asarray(scores)
reg = pd.DataFrame(registry)

families = reg.family.unique()

print("="*70)
print("FULL FUSION V7 - MATHEMATICAL DIAGNOSIS")
print("="*70)
print("Images:", len(y))
print("Patient groups:", len(np.unique(groups)))
print("Configurations:", len(registry))
print("Families:", len(families))

outer = []
selected = []
all_inner = []

baseline_pred = (b >= 0.56).astype(int)

def rank_config(i, mask):
    m = metrics(
        y[mask],
        scores[i, mask],
        registry[i]["threshold"]
    )

    return (
        m["objective"],
        m["balanced_accuracy"],
        m["f1"],
        -m["fn"],
        -m["fp"],
        -i
    )

for fold in sorted(np.unique(folds)):
    train = folds != fold
    valid = folds == fold

    assert not (
        set(groups[train]) & set(groups[valid])
    )

    assert len(np.unique(y[train])) == 2
    assert len(np.unique(y[valid])) == 2

    for family in families:
        ids = reg.index[
            reg.family == family
        ].tolist()

        for i in ids:
            m = metrics(
                y[train],
                scores[i, train],
                registry[i]["threshold"]
            )

            all_inner.append({
                "outer_fold": int(fold),
                **registry[i],
                **m
            })

        best = max(
            ids,
            key=lambda i: rank_config(i, train)
        )

        cfg = registry[best]
        threshold = cfg["threshold"]

        selected.append({
            "outer_fold": int(fold),
            **cfg
        })

        for j in np.flatnonzero(valid):
            score = float(scores[best, j])

            outer.append({
                "sha256": df.sha256.iloc[j],
                "source": df.source.iloc[j],
                "patient_group": groups[j],
                "fold": int(fold),
                "family": family,
                "config_id": cfg["id"],
                "label": int(y[j]),
                "score": score,
                "threshold": threshold,
                "decision": int(score >= threshold),
                "v6_decision": int(baseline_pred[j])
            })

    print(f"Fold {fold}: COMPLETE")

outer = pd.DataFrame(outer)
summary = []

for family, part in outer.groupby("family"):
    assert len(part) == len(df)
    assert part.sha256.is_unique

    yy = part.label.to_numpy(int)
    pp = part.decision.to_numpy(int)
    ss = part.score.to_numpy(float)
    bb = part.v6_decision.to_numpy(int)

    m = metrics(yy, pp, 0.5)

    m.update({
        "family": family,
        "roc_auc": roc_auc_score(yy, ss),
        "average_precision": average_precision_score(yy, ss),
        "rescued_errors": int(((bb != yy) & (pp == yy)).sum()),
        "introduced_errors": int(((bb == yy) & (pp != yy)).sum()),
        "changed_decisions": int((bb != pp).sum())
    })

    summary.append(m)

summary = pd.DataFrame(summary).sort_values(
    ["objective", "balanced_accuracy", "f1"],
    ascending=False
)

reg.to_csv(OUT / "configuration_registry.csv", index=False)

pd.DataFrame(all_inner).to_csv(
    OUT / "inner_configuration_metrics.csv",
    index=False
)

pd.DataFrame(selected).to_csv(
    OUT / "selected_fold_configurations.csv",
    index=False
)

outer.to_csv(
    OUT / "outer_predictions.csv",
    index=False
)

summary.to_csv(
    OUT / "algorithm_summary.csv",
    index=False
)

print("\nALGORITHM COMPARISON")

cols = [
    "family", "accuracy",
    "sensitivity", "specificity", "f1",
    "fn", "fp", "rescued_errors",
    "introduced_errors", "objective"
]

print(summary[cols].round(4).to_string(index=False))

report = {
    "status": "MATHEMATICAL_DIAGNOSIS_COMPLETED",
    "images": len(df),
    "configurations": len(registry),
    "families": len(families),
    "outer_folds": len(np.unique(folds)),
    "selection_objective": "0.5*balanced_accuracy+0.5*F1",
    "validation_sha256": hashlib.sha256(
        (V7 / "data" / "valid154_features.csv").read_bytes()
    ).hexdigest(),
    "test_used_for_optimization": False,
    "extended_images_used": False,
    "final_algorithm_selected": False,
    "v6_modified": False
}

(OUT / "experiment_report.json").write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print("\nResults saved:", OUT)
print("EXPERIMENT COMPLETE")
print("V6 REMAINS UNCHANGED")
