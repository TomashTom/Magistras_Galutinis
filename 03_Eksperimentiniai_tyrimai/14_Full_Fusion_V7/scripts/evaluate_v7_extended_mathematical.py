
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

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score

P = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
V7 = P / "Full_Fusion_V7_Experimental"

OUT = V7 / "results/extended_mathematical_diagnosis"
OUT.mkdir(parents=True, exist_ok=True)

START = time.perf_counter()

df = pd.read_csv(
    V7 / "data/valid518_unified_features.csv"
)

assert len(df) == 518
assert df.sha256.is_unique

y = df.label.to_numpy(dtype=int)
groups = df.global_patient_group.to_numpy()

assert len(np.unique(groups)) == 437

c1 = df.cls_V5_ConvNeXtTiny.to_numpy()
c2 = df.cls_V5_EfficientNetV2S.to_numpy()

c = (c1+c2)/2

disagreement = abs(c1-c2)

d26 = df.det_YOLO26s_V5_C_max_score.to_numpy()

dhybrid = df.det_MIX_FULL_HYBRID_max_score.to_numpy()

draw = df.det_MIX_FULL_RAW_max_score.to_numpy()

dmean = df.det_individual_mean_score.to_numpy()

consensus = df.loc_consensus.to_numpy()

anatomy = df.anat_bbox_overlap.to_numpy()

cam = df.cam_top3_bbox_support.to_numpy()

cam_energy = df.cam_bbox_energy.to_numpy()

EPS = 1e-6

def clip(x):
    return np.clip(x,0,1)

def logit(x):
    x = np.clip(x,EPS,1-EPS)
    return np.log(x/(1-x))

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-40,40)))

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

print("="*70)
print("FULL FUSION V7 - EXTENDED MATHEMATICAL DIAGNOSIS")
print("="*70)

print("\n[1] BUILD MATHEMATICAL CONFIGURATIONS")

configs = []
scores = []

def add(family,score,threshold,**params):

    score = clip(np.asarray(score,dtype=float))

    assert len(score)==len(df)
    assert np.isfinite(score).all()

    configs.append({
        "id":len(configs),
        "family":family,
        "threshold":float(threshold),
        **params
    })

    scores.append(score)

thresholds = np.arange(0.30,0.81,0.05).round(2)

signals = {
    "YOLO26":d26,
    "HYBRID":dhybrid,
    "RAW":draw,
    "INDIVIDUAL_MEAN":dmean,
    "YOLO26_HYBRID":(d26+dhybrid)/2
}

add("MIX_G_CONTROL",c,0.68)

for t in thresholds:

    add("THRESHOLD",c,t)

    for w in [0,0.25,0.5,0.75,1]:

        add(
            "WEIGHTED",
            w*c1+(1-w)*c2,
            t,
            classifier_weight=w
        )

    for a in [0.25,0.5,1.0]:

        for direction in [-1,1]:

            w = clip(0.5+direction*a*disagreement)

            add(
                "ADAPTIVE",
                w*c1+(1-w)*c2,
                t,
                alpha=a,
                direction=direction
            )

    for name,d in signals.items():

        for w in [0.10,0.25,0.40,0.50,0.75]:

            add(
                "ADDITIVE",
                (1-w)*c+w*d,
                t,
                detector=name,
                weight=w
            )

            add(
                "MULTIPLICATIVE",
                np.power(np.clip(c,EPS,1),1-w)
                *np.power(np.clip(d,EPS,1),w),
                t,
                detector=name,
                weight=w
            )

            add(
                "LOG_ODDS",
                sigmoid((1-w)*logit(c)+w*logit(d)),
                t,
                detector=name,
                weight=w
            )

        for a in [0.25,0.5,1.0]:

            add(
                "RESCUE",
                c+a*(1-c)*d,
                t,
                detector=name,
                alpha=a
            )

            add(
                "SUPPRESSION",
                c*(1-a*(1-d)),
                t,
                detector=name,
                alpha=a
            )

            for b in [0.25,0.5]:

                add(
                    "BIDIRECTIONAL",
                    c+a*(1-c)*d-b*c*(1-d),
                    t,
                    detector=name,
                    alpha=a,
                    beta=b
                )

    for a in [0.25,0.5,1.0]:

        for b in [0.0,0.25,0.5]:

            support_a = dhybrid*anatomy

            support_c = dhybrid*(
                0.5*cam+0.5*cam_energy
            )

            support_full = dhybrid*(
                anatomy+cam+consensus
            )/3

            add(
                "ANATOMY_GUIDED",
                c+a*(1-c)*support_a
                -b*c*(1-support_a),
                t,
                alpha=a,
                beta=b
            )

            add(
                "CAM_GUIDED",
                c+a*(1-c)*support_c
                -b*c*(1-support_c),
                t,
                alpha=a,
                beta=b
            )

            add(
                "FULL_ADAPTIVE",
                c+a*(1-c)*support_full
                *(0.5+0.5*disagreement)
                -b*c*(1-support_full),
                t,
                alpha=a,
                beta=b
            )

S = np.asarray(scores)

T = np.asarray([
    x["threshold"] for x in configs
])

D = (S>=T[:,None]).astype(np.int8)

families = list(dict.fromkeys(
    x["family"] for x in configs
))

family_ids = {
    f:np.array([
        i for i,x in enumerate(configs)
        if x["family"]==f
    ])
    for f in families
}

print("Configurations:",len(configs))
print("Algorithm families:",len(families))

print("\n[2] NESTED GROUPED CROSS-VALIDATION")

outer = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof = {
    f:np.full(len(df),-1,dtype=int)
    for f in families
}

oof_scores = {
    f:np.full(len(df),np.nan)
    for f in families
}

selected = []
fold_results = []
inner_results = []

fold_assignment = np.full(len(df),-1,dtype=int)

def objective_matrix(pred,truth):

    truth = truth[None,:]

    tp = np.sum((pred==1)&(truth==1),axis=1)
    tn = np.sum((pred==0)&(truth==0),axis=1)
    fp = np.sum((pred==1)&(truth==0),axis=1)
    fn = np.sum((pred==0)&(truth==1),axis=1)

    sens = tp/np.maximum(tp+fn,1)
    spec = tn/np.maximum(tn+fp,1)

    f1 = 2*tp/np.maximum(2*tp+fp+fn,1)

    return 0.25*(sens+spec)+0.5*f1

for fold,(tr,te) in enumerate(
    outer.split(df,y,groups),1
):

    assert not set(groups[tr]) & set(groups[te])

    fold_assignment[te] = fold

    inner = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=100+fold
    )

    inner_objectives = []

    for itr,iva in inner.split(
        df.iloc[tr],
        y[tr],
        groups[tr]
    ):

        fit = tr[itr]
        val = tr[iva]

        assert not set(groups[fit]) & set(groups[val])
        assert not set(groups[val]) & set(groups[te])

        inner_objectives.append(
            objective_matrix(D[:,val],y[val])
        )

    inner_objectives = np.asarray(inner_objectives)

    mean_obj = inner_objectives.mean(axis=0)

    std_obj = inner_objectives.std(axis=0)

    for family,ids in family_ids.items():

        order = np.lexsort((
            ids,
            std_obj[ids],
            -mean_obj[ids]
        ))

        best = int(ids[order[0]])

        oof[family][te] = D[best,te]

        oof_scores[family][te] = S[best,te]

        selected.append({
            "outer_fold":fold,
            **configs[best],
            "inner_objective":float(mean_obj[best]),
            "inner_std":float(std_obj[best])
        })

        fold_results.append({
            "family":family,
            "outer_fold":fold,
            **metrics(y[te],D[best,te])
        })

    for i,cfg in enumerate(configs):

        inner_results.append({
            "outer_fold":fold,
            "config_id":i,
            "family":cfg["family"],
            "inner_objective":float(mean_obj[i]),
            "inner_std":float(std_obj[i])
        })

    print(
        f"FOLD {fold}/5 COMPLETE"
        f" | train={len(tr)}"
        f" | held_out={len(te)}"
    )

assert np.all(fold_assignment>0)

print("\n[3] OUT-OF-FOLD RESULTS")

baseline = oof["MIX_G_CONTROL"]

summary = []
source_results = []

for family in families:

    pred = oof[family]

    assert np.all(pred>=0)

    rescue = int(np.sum(
        (baseline!=y)&(pred==y)
    ))

    regression = int(np.sum(
        (baseline==y)&(pred!=y)
    ))

    summary.append({
        "family":family,
        **metrics(y,pred),
        "roc_auc_oof":roc_auc_score(
            y,oof_scores[family]
        ),
        "rescued":rescue,
        "regressions":regression
    })

    for source in sorted(df.source.unique()):

        mask = df.source.eq(source).to_numpy()

        row = metrics(y[mask],pred[mask])

        if not np.any(y[mask]==0):
            row["specificity"] = np.nan
            row["balanced_accuracy"] = np.nan
            row["objective"] = np.nan

        if not np.any(y[mask]==1):
            row["sensitivity"] = np.nan
            row["balanced_accuracy"] = np.nan
            row["objective"] = np.nan

        source_results.append({
            "family":family,
            "source":source,
            "n":int(mask.sum()),
            **row
        })

summary = pd.DataFrame(summary).sort_values(
    "objective",ascending=False
)

columns = [
    "family","accuracy","sensitivity",
    "specificity","f1","objective",
    "FP","FN","rescued","regressions"
]

print(summary[columns].round(4).to_string(index=False))

print("\n[4] MURA SOURCE RESULTS")

source_results = pd.DataFrame(source_results)

mura = source_results[
    source_results.source.eq("MURA")
].sort_values("objective",ascending=False)

print(mura[[
    "family","sensitivity","specificity",
    "f1","FP","FN"
]].round(4).to_string(index=False))

print("\n[5] SAVE ALL EXPERIMENTAL RESULTS")

predictions = df[[
    "sha256","label","source",
    "global_patient_group","cohort"
]].copy()

predictions["outer_fold"] = fold_assignment

for family in families:

    predictions[family+"_decision"] = oof[family]

    predictions[family+"_score"] = oof_scores[family]

summary.to_csv(
    OUT/"mathematical_summary.csv",index=False
)

source_results.to_csv(
    OUT/"source_specific_metrics.csv",index=False
)

predictions.to_csv(
    OUT/"outer_predictions.csv",index=False
)

pd.DataFrame(selected).to_csv(
    OUT/"selected_fold_configurations.csv",index=False
)

pd.DataFrame(fold_results).to_csv(
    OUT/"fold_metrics.csv",index=False
)

pd.DataFrame(inner_results).to_csv(
    OUT/"inner_search_results.csv",index=False
)

(OUT/"configuration_registry.json").write_text(
    json.dumps(configs,indent=2),
    encoding="utf-8"
)

report = {
    "status":"V7_EXTENDED_MATHEMATICAL_COMPLETE",
    "images":len(df),
    "groups":len(np.unique(groups)),
    "configurations":len(configs),
    "families":len(families),
    "outer_folds":5,
    "inner_folds":3,
    "objective":"0.5*balanced_accuracy+0.5*F1",
    "feature_sha256":hashlib.sha256(
        (V7/"data/valid518_unified_features.csv").read_bytes()
    ).hexdigest(),
    "source_used_as_predictor":False,
    "protected_test_used":False,
    "independent_validation_confirmed":False,
    "development_only":True,
    "runtime_seconds":time.perf_counter()-START
}

(OUT/"experiment_report.json").write_text(
    json.dumps(report,indent=2),
    encoding="utf-8"
)

print("Runtime seconds:",round(report["runtime_seconds"],2))
print("Saved:",OUT.name)

print("\n"+"="*70)
print("EXTENDED MATHEMATICAL EXPERIMENT COMPLETE")
print("NO PROTECTED TEST USED")
print("V6 REMAINS UNCHANGED")
print("="*70)
