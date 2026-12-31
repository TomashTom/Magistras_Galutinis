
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
import pandas as pd
import numpy as np
import json
import hashlib
import time

from sklearn.model_selection import (
    StratifiedGroupKFold,
    ParameterGrid
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier
)

from sklearn.metrics import roc_auc_score

P = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
V7 = P / "Full_Fusion_V7_Experimental"

OUT = V7 / "results/extended_learned_diagnosis"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

FEATURE_PATH = V7 / "data/valid518_unified_features.csv"

df = pd.read_csv(FEATURE_PATH)

report = json.loads(
    (V7 / "reports/unified_feature_report.json")
    .read_text(encoding="utf-8-sig")
)

assert len(df) == 518
assert df.sha256.is_unique

y = df.label.to_numpy(dtype=int)
groups = df.global_patient_group.to_numpy()

assert len(np.unique(groups)) == 437

fg = report["feature_groups"]

A = [
    c for c in fg["A_CLASSIFIER"]
    if c != "cls_g_decision"
]

# Strict detector-only features.
# Exclude hybrid-derived geometry and
# classifier-detector interaction features.

B = [
    c for c in fg["B_DETECTOR"]
    if c.startswith((
        "det_YOLO11s_V5_C_",
        "det_YOLO26s_V5_C_",
        "det_YOLOv8s_V5_C_",
        "det_FasterRCNN_V5_A_",
        "det_individual_"
    ))
]

C = list(dict.fromkeys(
    A + fg["B_DETECTOR"] + fg["C_ANATOMY"]
))

D = list(dict.fromkeys(
    C + fg["D_GRADCAM"]
))

FEATURE_SETS = {
    "A_CLASSIFIER": A,
    "B_DETECTOR": B,
    "AB_CLASSIFIER_DETECTOR": A+B,
    "ABC_ANATOMY": C,
    "ABCD_FULL": D
}

for cols in FEATURE_SETS.values():

    assert not set(cols) & {
        "sha256",
        "label",
        "source",
        "cohort",
        "global_patient_group"
    }

    assert np.isfinite(
        df[cols].to_numpy(dtype=float)
    ).all()

print("="*70)
print("FULL FUSION V7 - EXTENDED LEARNED DIAGNOSIS")
print("="*70)

print("\n[1] FEATURE SETS")

for name,cols in FEATURE_SETS.items():
    print(name,len(cols))

def metrics(yt,yp):

    tp = int(np.sum((yt==1)&(yp==1)))
    tn = int(np.sum((yt==0)&(yp==0)))
    fp = int(np.sum((yt==0)&(yp==1)))
    fn = int(np.sum((yt==1)&(yp==0)))

    sens = tp/max(tp+fn,1)
    spec = tn/max(tn+fp,1)
    prec = tp/max(tp+fp,1)
    f1 = 2*tp/max(2*tp+fp+fn,1)

    ba = (sens+spec)/2

    return {
        "TP":tp,"TN":tn,"FP":fp,"FN":fn,
        "accuracy":(tp+tn)/len(yt),
        "sensitivity":sens,
        "specificity":spec,
        "precision":prec,
        "f1":f1,
        "balanced_accuracy":ba,
        "objective":0.5*ba+0.5*f1
    }

GRIDS = {

    "LOGISTIC_L1": {
        "C":[0.01,0.1,1,10],
        "class_weight":[None,"balanced"]
    },

    "LOGISTIC_L2": {
        "C":[0.01,0.1,1,10],
        "class_weight":[None,"balanced"]
    },

    "RANDOM_FOREST": {
        "n_estimators":[200],
        "max_depth":[3,6,None],
        "min_samples_leaf":[2,5],
        "class_weight":[None,"balanced"]
    },

    "EXTRA_TREES": {
        "n_estimators":[200],
        "max_depth":[3,6,None],
        "min_samples_leaf":[2,5],
        "class_weight":[None,"balanced"]
    },

    "GRADIENT_BOOSTING": {
        "n_estimators":[100,200],
        "learning_rate":[0.03,0.1],
        "max_depth":[1,2]
    },

    "HIST_GRADIENT_BOOSTING": {
        "max_iter":[100,200],
        "learning_rate":[0.03,0.1],
        "max_leaf_nodes":[7,15],
        "min_samples_leaf":[10]
    }
}

THRESHOLDS = [
    0.30,0.40,0.50,0.60,0.70
]

def build_model(name,params):

    if name.startswith("LOGISTIC"):

        return Pipeline([
            ("scale",StandardScaler()),
            ("model",LogisticRegression(
                solver="saga",
                l1_ratio=(
                    1.0 if name=="LOGISTIC_L1"
                    else 0.0
                ),
                max_iter=20000,
                random_state=42,
                **params
            ))
        ])

    if name=="RANDOM_FOREST":

        return RandomForestClassifier(
            random_state=42,
            n_jobs=-1,
            **params
        )

    if name=="EXTRA_TREES":

        return ExtraTreesClassifier(
            random_state=42,
            n_jobs=-1,
            **params
        )

    if name=="GRADIENT_BOOSTING":

        return GradientBoostingClassifier(
            random_state=42,
            **params
        )

    if name=="HIST_GRADIENT_BOOSTING":

        return HistGradientBoostingClassifier(
            random_state=42,
            early_stopping=False,
            **params
        )

    raise ValueError(name)

print("\n[2] EXPERIMENT CONFIGURATION")

model_configs = sum(
    len(list(ParameterGrid(g)))
    for g in GRIDS.values()
)

print("Algorithms:",len(GRIDS))
print("Feature sets:",len(FEATURE_SETS))
print("Model configurations:",model_configs)
print("Decision thresholds:",len(THRESHOLDS))

print(
    "Inner model fits:",
    model_configs*len(FEATURE_SETS)*5*3
)

outer = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

outer_splits = list(
    outer.split(df,y,groups)
)

keys = [
    (fs,model)
    for fs in FEATURE_SETS
    for model in GRIDS
]

oof = {
    k:np.full(len(df),-1,dtype=int)
    for k in keys
}

oof_scores = {
    k:np.full(len(df),np.nan)
    for k in keys
}

selected = []
inner_results = []
fold_results = []

fold_assignment = np.full(
    len(df),-1,dtype=int
)

print("\n[3] NESTED GROUPED CROSS-VALIDATION")

for fold,(tr,te) in enumerate(
    outer_splits,1
):

    fold_start = time.perf_counter()

    assert not set(groups[tr]) & set(groups[te])

    fold_assignment[te] = fold

    inner = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=100+fold
    )

    inner_splits = [
        (tr[a],tr[b])
        for a,b in inner.split(
            df.iloc[tr],
            y[tr],
            groups[tr]
        )
    ]

    for fit,val in inner_splits:

        assert not set(groups[fit]) & set(groups[val])
        assert not set(groups[val]) & set(groups[te])

        assert len(np.unique(y[fit]))==2
        assert len(np.unique(y[val]))==2

    for fs,cols in FEATURE_SETS.items():

        X = df[cols].to_numpy(dtype=float)

        for algorithm,grid in GRIDS.items():

            candidates = []

            for params in ParameterGrid(grid):

                scores = []

                for fit,val in inner_splits:

                    model = build_model(
                        algorithm,params
                    )

                    model.fit(X[fit],y[fit])

                    probability = model.predict_proba(
                        X[val]
                    )[:,1]

                    scores.append(
                        (val,probability)
                    )

                for threshold in THRESHOLDS:

                    values = [
                        metrics(
                            y[val],
                            (p>=threshold).astype(int)
                        )["objective"]
                        for val,p in scores
                    ]

                    row = {
                        "outer_fold":fold,
                        "feature_set":fs,
                        "algorithm":algorithm,
                        "params":json.dumps(
                            params,sort_keys=True
                        ),
                        "threshold":threshold,
                        "inner_objective":float(
                            np.mean(values)
                        ),
                        "inner_std":float(
                            np.std(values)
                        )
                    }

                    candidates.append(row)
                    inner_results.append(row.copy())

            best = sorted(
                candidates,
                key=lambda r:(
                    -r["inner_objective"],
                    r["inner_std"],
                    abs(r["threshold"]-0.5),
                    r["params"]
                )
            )[0]

            params = json.loads(best["params"])

            model = build_model(
                algorithm,params
            )

            model.fit(X[tr],y[tr])

            probability = model.predict_proba(
                X[te]
            )[:,1]

            pred = (
                probability>=best["threshold"]
            ).astype(int)

            key = (fs,algorithm)

            oof[key][te] = pred
            oof_scores[key][te] = probability

            selected.append(best)

            fold_results.append({
                "outer_fold":fold,
                "feature_set":fs,
                "algorithm":algorithm,
                **metrics(y[te],pred)
            })

        print(
            f"FOLD {fold}/5 | {fs} COMPLETE",
            flush=True
        )

    print(
        f"FOLD {fold}/5 FINISHED | "
        f"{time.perf_counter()-fold_start:.1f}s",
        flush=True
    )

assert np.all(fold_assignment>0)

print("\n[4] OUT-OF-FOLD RESULTS")

baseline = df.cls_g_decision.to_numpy(dtype=int)

summary = [{
    "feature_set":"CONTROL",
    "algorithm":"MIX_G_CONTROL",
    **metrics(y,baseline),
    "roc_auc_oof":roc_auc_score(
        y,df.cls_g_score
    ),
    "rescued":0,
    "regressions":0
}]

source_results = []

def add_source_metrics(fs,algorithm,pred):

    for source in sorted(df.source.unique()):

        mask = df.source.eq(source).to_numpy()

        row = metrics(y[mask],pred[mask])

        if len(np.unique(y[mask]))<2:

            row["balanced_accuracy"] = np.nan
            row["objective"] = np.nan

            if not np.any(y[mask]==0):
                row["specificity"] = np.nan

            if not np.any(y[mask]==1):
                row["sensitivity"] = np.nan

        source_results.append({
            "feature_set":fs,
            "algorithm":algorithm,
            "source":source,
            "n":int(mask.sum()),
            **row
        })

add_source_metrics(
    "CONTROL","MIX_G_CONTROL",baseline
)

for key in keys:

    fs,algorithm = key

    pred = oof[key]
    prob = oof_scores[key]

    assert np.all(pred>=0)
    assert np.isfinite(prob).all()

    summary.append({
        "feature_set":fs,
        "algorithm":algorithm,
        **metrics(y,pred),
        "roc_auc_oof":roc_auc_score(y,prob),
        "rescued":int(np.sum(
            (baseline!=y)&(pred==y)
        )),
        "regressions":int(np.sum(
            (baseline==y)&(pred!=y)
        ))
    })

    add_source_metrics(fs,algorithm,pred)

summary = pd.DataFrame(summary).sort_values(
    "objective",ascending=False
)

DISPLAY = [
    "feature_set","algorithm",
    "accuracy","sensitivity","specificity",
    "f1","objective","FP","FN",
    "rescued","regressions"
]

print(
    summary[DISPLAY].head(12)
    .round(4).to_string(index=False)
)

print("\n[5] COMPONENT CONTRIBUTION")

ablation = summary.groupby(
    "feature_set",sort=False
).head(1)

print(
    ablation[DISPLAY]
    .round(4).to_string(index=False)
)

print("\n[6] MURA SOURCE RESULTS")

source_results = pd.DataFrame(
    source_results
)

mura = source_results[
    source_results.source.eq("MURA")
].sort_values(
    "objective",ascending=False
)

print(
    mura[[
        "feature_set","algorithm",
        "sensitivity","specificity",
        "f1","FP","FN"
    ]].head(10).round(4)
    .to_string(index=False)
)

print("\n[7] SAVE EXPERIMENTAL RESULTS")

predictions = df[[
    "sha256","label","source",
    "global_patient_group","cohort"
]].copy()

predictions["outer_fold"] = fold_assignment
predictions["MIX_G_CONTROL_decision"] = baseline
predictions["MIX_G_CONTROL_score"] = df.cls_g_score

for fs,algorithm in keys:

    prefix = fs+"__"+algorithm

    predictions[prefix+"_decision"] = oof[
        (fs,algorithm)
    ]

    predictions[prefix+"_score"] = oof_scores[
        (fs,algorithm)
    ]

summary.to_csv(
    OUT/"learned_summary.csv",index=False
)

ablation.to_csv(
    OUT/"ablation_summary.csv",index=False
)

source_results.to_csv(
    OUT/"source_specific_metrics.csv",index=False
)

predictions.to_csv(
    OUT/"outer_predictions.csv",index=False
)

pd.DataFrame(selected).to_csv(
    OUT/"selected_fold_configurations.csv",
    index=False
)

pd.DataFrame(inner_results).to_csv(
    OUT/"inner_search_results.csv",index=False
)

pd.DataFrame(fold_results).to_csv(
    OUT/"fold_metrics.csv",index=False
)

(OUT/"feature_sets.json").write_text(
    json.dumps(FEATURE_SETS,indent=2),
    encoding="utf-8"
)

final_report = {
    "status":"V7_EXTENDED_LEARNED_COMPLETE",
    "images":len(df),
    "groups":len(np.unique(groups)),
    "algorithms":list(GRIDS),
    "parameter_grids":GRIDS,
    "thresholds":THRESHOLDS,
    "feature_sets":FEATURE_SETS,
    "outer_folds":5,
    "inner_folds":3,
    "inner_model_fits":
        model_configs*len(FEATURE_SETS)*5*3,
    "outer_model_fits":len(keys)*5,
    "objective":"0.5*balanced_accuracy+0.5*F1",
    "feature_sha256":hashlib.sha256(
        FEATURE_PATH.read_bytes()
    ).hexdigest(),
    "source_used_as_predictor":False,
    "protected_test_used":False,
    "independent_validation_confirmed":False,
    "development_only":True,
    "runtime_seconds":time.perf_counter()-START
}

(OUT/"experiment_report.json").write_text(
    json.dumps(final_report,indent=2),
    encoding="utf-8"
)

print(
    "Runtime seconds:",
    round(final_report["runtime_seconds"],2)
)

print("Saved:",OUT.name)

print("\n"+"="*70)
print("EXTENDED LEARNED EXPERIMENT COMPLETE")
print("NO PROTECTED TEST USED")
print("V6 REMAINS UNCHANGED")
print("="*70)
