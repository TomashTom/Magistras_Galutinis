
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
from scipy.stats import binomtest
import json

P = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
V7 = P / "Full_Fusion_V7_Experimental"

M = V7 / "results/extended_mathematical_diagnosis"
L = V7 / "results/extended_learned_diagnosis"

OUT = V7 / "results/extended_candidate_analysis"
OUT.mkdir(parents=True, exist_ok=True)

print("="*70)
print("FULL FUSION V7 - CANDIDATE STATISTICAL ANALYSIS")
print("="*70)

math = pd.read_csv(M/"outer_predictions.csv")
learn = pd.read_csv(L/"outer_predictions.csv")

assert len(math)==len(learn)==518
assert math.sha256.is_unique
assert learn.sha256.is_unique

learn = learn.set_index("sha256").loc[
    math.sha256
].reset_index()

for col in [
    "label","source","global_patient_group",
    "cohort","outer_fold"
]:
    assert math[col].equals(learn[col]), col

y = math.label.to_numpy(dtype=int)

base = math.MIX_G_CONTROL_decision.to_numpy(dtype=int)

assert np.array_equal(
    base,
    learn.MIX_G_CONTROL_decision.to_numpy(dtype=int)
)

candidates = {
    "V7_K1_ADAPTIVE":
        math.ADAPTIVE_decision.to_numpy(dtype=int),

    "V7_K2_DETECTOR_L1":
        learn.B_DETECTOR__LOGISTIC_L1_decision.to_numpy(dtype=int),

    "V7_K3_AB_L2":
        learn.AB_CLASSIFIER_DETECTOR__LOGISTIC_L2_decision.to_numpy(dtype=int),

    "V7_K4_ABC_HGB":
        learn.ABC_ANATOMY__HIST_GRADIENT_BOOSTING_decision.to_numpy(dtype=int),

    "V7_K5_ABCD_HGB":
        learn.ABCD_FULL__HIST_GRADIENT_BOOSTING_decision.to_numpy(dtype=int),

    "V7_K6_ABCD_RF":
        learn.ABCD_FULL__RANDOM_FOREST_decision.to_numpy(dtype=int)
}

def metrics(y,p):
    tp = np.sum((y==1)&(p==1))
    tn = np.sum((y==0)&(p==0))
    fp = np.sum((y==0)&(p==1))
    fn = np.sum((y==1)&(p==0))

    sens = tp/(tp+fn) if tp+fn else np.nan
    spec = tn/(tn+fp) if tn+fp else np.nan

    f1 = (
        2*tp/(2*tp+fp+fn)
        if 2*tp+fp+fn else np.nan
    )

    ba = (sens+spec)/2

    return np.array([
        (tp+tn)/len(y),
        sens,
        spec,
        f1,
        ba,
        0.5*ba+0.5*f1
    ])

METRICS = [
    "accuracy","sensitivity","specificity",
    "f1","balanced_accuracy","objective"
]

rng = np.random.default_rng(42)
N_BOOT = 5000

print("\n[1] VERIFY MATCHED OUTER PREDICTIONS")

print("Images:",len(y))
print("Patient groups:",math.global_patient_group.nunique())
print("Candidates:",len(candidates))
print("Identical outer folds: PASS")
print("Identical baseline: PASS")

print("\n[2] PAIRED ERROR ANALYSIS")

rows = []
boot_rows = []
error_rows = []

for cohort,mask in [
    ("VALID518",np.ones(len(y),dtype=bool)),
    ("MURA_ONLY",math.source.eq("MURA").to_numpy())
]:

    idx = np.flatnonzero(mask)

    patient_groups = math.global_patient_group.to_numpy()[idx]

    unique_groups = np.unique(patient_groups)

    blocks = [
        idx[patient_groups==g]
        for g in unique_groups
    ]

    samples = []

    for _ in range(N_BOOT):
        selected = rng.integers(
            0,len(blocks),size=len(blocks)
        )

        sample = np.concatenate([
            blocks[j] for j in selected
        ])

        samples.append(sample)

    for name,pred in candidates.items():

        rescued = (
            (base[idx]!=y[idx])
            &(pred[idx]==y[idx])
        )

        regressed = (
            (base[idx]==y[idx])
            &(pred[idx]!=y[idx])
        )

        b = int(rescued.sum())
        c = int(regressed.sum())

        pvalue = (
            binomtest(b,b+c,0.5).pvalue
            if b+c else 1.0
        )

        base_m = metrics(y[idx],base[idx])
        cand_m = metrics(y[idx],pred[idx])

        row = {
            "cohort":cohort,
            "candidate":name,
            "n":len(idx),
            "rescued":b,
            "regressed":c,
            "net_rescued":b-c,
            "mcnemar_image_level_p":pvalue,
            "FN_rescued":int(
                np.sum(rescued&(y[idx]==1))
            ),
            "FP_rescued":int(
                np.sum(rescued&(y[idx]==0))
            ),
            "FN_introduced":int(
                np.sum(regressed&(y[idx]==1))
            ),
            "FP_introduced":int(
                np.sum(regressed&(y[idx]==0))
            )
        }

        for k,m in enumerate(METRICS):
            row[m] = cand_m[k]
            row["delta_"+m] = cand_m[k]-base_m[k]

        rows.append(row)

        deltas = np.array([
            metrics(y[s],pred[s])
            -metrics(y[s],base[s])
            for s in samples
        ])

        for k,m in enumerate(METRICS):

            valid = deltas[:,k]
            valid = valid[np.isfinite(valid)]

            low,high = np.percentile(
                valid,[2.5,97.5]
            )

            boot_rows.append({
                "cohort":cohort,
                "candidate":name,
                "metric":m,
                "difference":cand_m[k]-base_m[k],
                "ci95_low":low,
                "ci95_high":high,
                "valid_bootstrap_samples":len(valid)
            })

        for i in idx[rescued|regressed]:

            error_rows.append({
                "cohort":cohort,
                "candidate":name,
                "sha256":math.sha256.iloc[i],
                "source":math.source.iloc[i],
                "label":int(y[i]),
                "baseline":int(base[i]),
                "prediction":int(pred[i]),
                "change":(
                    "RESCUED"
                    if pred[i]==y[i]
                    else "REGRESSED"
                )
            })

summary = pd.DataFrame(rows)
bootstrap = pd.DataFrame(boot_rows)

# Holm correction within each cohort.
summary["mcnemar_holm_p"] = np.nan

for cohort in summary.cohort.unique():

    ix = summary[
        summary.cohort.eq(cohort)
    ].sort_values("mcnemar_image_level_p").index

    raw = summary.loc[
        ix,"mcnemar_image_level_p"
    ].to_numpy()

    adjusted = np.minimum(
        1,np.maximum.accumulate(
            raw*np.arange(len(raw),0,-1)
        )
    )

    summary.loc[ix,"mcnemar_holm_p"] = adjusted

print(summary[[
    "cohort","candidate","rescued",
    "regressed","net_rescued",
    "mcnemar_image_level_p","mcnemar_holm_p"
]].round(4).to_string(index=False))

print("\n[3] GROUPED BOOTSTRAP - F1 DIFFERENCE")

print(
    bootstrap[bootstrap.metric.eq("f1")][[
        "cohort","candidate","difference",
        "ci95_low","ci95_high"
    ]].round(4).to_string(index=False)
)

print("\n[4] SAVE CANDIDATE ANALYSIS")

summary.to_csv(
    OUT/"candidate_comparison.csv",index=False
)

bootstrap.to_csv(
    OUT/"grouped_bootstrap_confidence_intervals.csv",
    index=False
)

pd.DataFrame(error_rows).to_csv(
    OUT/"paired_error_changes.csv",index=False
)

predictions = math[[
    "sha256","label","source",
    "global_patient_group","cohort","outer_fold"
]].copy()

predictions["MIX_G_CONTROL"] = base

for name,pred in candidates.items():
    predictions[name] = pred

predictions.to_csv(
    OUT/"candidate_oof_predictions.csv",index=False
)

report = {
    "status":"V7_CANDIDATE_ANALYSIS_COMPLETE",
    "candidates":list(candidates),
    "bootstrap_iterations":N_BOOT,
    "bootstrap_unit":"global_patient_group",
    "mcnemar_unit":"image",
    "multiple_comparison_correction":"Holm within cohort",
    "posthoc_candidate_selection":True,
    "development_only":True,
    "protected_test_used":False,
    "independent_validation_confirmed":False,
    "final_candidates_frozen":False
}

(OUT/"candidate_analysis_report.json").write_text(
    json.dumps(report,indent=2),
    encoding="utf-8"
)

print("Saved:",OUT.name)

print("\n"+"="*70)
print("CANDIDATE STATISTICAL ANALYSIS COMPLETE")
print("NO PROTECTED TEST USED")
print("V6 REMAINS UNCHANGED")
print("="*70)
