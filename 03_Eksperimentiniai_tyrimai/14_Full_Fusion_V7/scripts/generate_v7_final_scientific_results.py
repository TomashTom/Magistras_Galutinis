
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
import hashlib
import json
import shutil
import time
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve

P = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
V7 = P/"Full_Fusion_V7_Experimental"
R = V7/"results"
OUT = R/"final_scientific_results"

TABLES = OUT/"tables"
FIGURES = OUT/"figures"

TABLES.mkdir(parents=True,exist_ok=True)
FIGURES.mkdir(parents=True,exist_ok=True)

t0 = time.perf_counter()

def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

print("="*70)
print("V7.51.2-3 - FINAL SCIENTIFIC TABLES AND FIGURES")
print("="*70)

# ============================================================
# 1. Integrity
# ============================================================

lock_path = (
    R/"final_method_selection/"
    "full_fusion_v7_final_method_lock.json"
)

LOCK_SHA = (
    "500dc9154c7537947fccb5913141fefb7b50a7e5f7d88da35a406940b4cd16bd"
)

assert sha(lock_path)==LOCK_SHA

lock = read_json(lock_path)

inventory = read_json(
    OUT/"scientific_inventory_report.json"
)

catalog_path = OUT/"scientific_source_catalog.csv"

assert sha(catalog_path)==inventory["source_catalog_sha256"]

catalog = pd.read_csv(catalog_path)

assert len(catalog)==106

for row in catalog.itertuples(index=False):
    assert sha(V7/row.relative_path)==row.sha256

schema = read_json(
    OUT/"scientific_table_schema_report.json"
)

assert schema["missing_tables"]==[]
assert schema["selected_tables"]==23

for name,digest in lock["source_artifacts"].items():
    assert sha(V7/name)==digest

print("All 106 source tables: PASS")
print("Final V7 method lock: PASS")

# ============================================================
# 2. Load verified tables
# ============================================================

short = {
    "V6_STANDARD":"V6",
    "CONTROL_MIX_G":"MIX_G",
    "V7_K1_ADAPTIVE":"K1",
    "V7_K2_DETECTOR_L1":"K2",
    "V7_K3_AB_L2":"K3",
    "V7_K4_ABC_HGB":"K4",
    "V7_K5_ABCD_HGB":"K5",
    "V7_K6_ABCD_RF":"K6"
}

methods = [
    "V6","MIX_G","K1","K2","K3","K4","K5","K6"
]

candidates = methods[2:]

def read(group,name):
    return pd.read_csv(R/group/name)

def normalize(df):
    df = df.copy()

    for col in ["candidate","reference","method"]:
        if col in df.columns:
            df[col] = df[col].replace(short)

    return df

math = read(
    "extended_mathematical_diagnosis",
    "mathematical_summary.csv"
)

learned = read(
    "extended_learned_diagnosis",
    "learned_summary.csv"
)

ablation = read(
    "extended_learned_diagnosis",
    "ablation_summary.csv"
)

valid = normalize(read(
    "extended_candidate_analysis",
    "candidate_comparison.csv"
))

frozen = normalize(read(
    "frozen_candidates",
    "frozen_candidate_summary.csv"
))

diag = normalize(read(
    "test1016_diagnostic_evaluation",
    "diagnostic_summary.csv"
))

pred = normalize(read(
    "test1016_diagnostic_evaluation",
    "all_per_image_predictions.csv"
))

e2e = normalize(read(
    "test501_e2e_evaluation",
    "e2e_summary.csv"
))

grouped = normalize(read(
    "test1016_grouped_statistics",
    "grouped_diagnostic_summary.csv"
))

gci = normalize(read(
    "test1016_grouped_statistics",
    "grouped_bootstrap_intervals.csv"
))

eci = normalize(read(
    "test501_e2e_statistics",
    "e2e_bootstrap_intervals.csv"
))

changes = normalize(read(
    "final_error_complementarity",
    "paired_error_changes.csv"
))

pairs = read(
    "final_error_complementarity",
    "pairwise_method_complementarity.csv"
)

oracle = read(
    "final_error_complementarity",
    "oracle_complementarity.csv"
)

source = read(
    "final_error_complementarity",
    "source_specific_diagnostic_metrics.csv"
)

errors = read(
    "final_error_complementarity",
    "e2e_error_decomposition.csv"
)

overlap = normalize(read(
    "overlap_sensitivity_analysis",
    "overlap_diagnostic_deltas.csv"
))

overlap_e2e = normalize(read(
    "overlap_sensitivity_analysis",
    "overlap_e2e_deltas.csv"
))

final = normalize(read(
    "final_method_selection",
    "final_method_comparison.csv"
))

priority = read(
    "final_method_selection",
    "priority_scenario_results.csv"
)

weights = read(
    "final_method_selection",
    "weight_sensitivity_results.csv"
)

bench = normalize(read(
    "final_method_selection",
    "decision_model_benchmark_verified.csv"
))

D = diag[
    diag.dataset.eq("TEST1016")
].set_index("candidate").loc[methods]

E = e2e[
    e2e.dataset.eq("TEST501")
].set_index("candidate").loc[methods]

F = final.set_index("method").loc[methods]

assert len(D)==8
assert len(E)==8
assert len(pred)==8128

assert D.loc["K5","FP"]==62
assert D.loc["K5","FN"]==63
assert E.loc["K5","correct_positive_zone"]==102

# ============================================================
# 3. Scientific tables
# ============================================================

comparison_metrics = [
    "accuracy","sensitivity","specificity",
    "precision","f1","roc_auc",
    "e2e_accuracy","e2e_balanced_accuracy",
    "e2e_macro_f1","positive_e2e",
    "conditional_zone_accuracy",
    "source_macro_f1","TP","TN","FP","FN"
]

comparison = pd.DataFrame({
    "metric":comparison_metrics,
    "V6":[F.loc["V6",c] for c in comparison_metrics],
    "V7_K5":[F.loc["K5",c] for c in comparison_metrics]
})

comparison["difference"] = (
    comparison.V7_K5-comparison.V6
)

comparison["unit"] = [
    "count" if x in ["TP","TN","FP","FN"]
    else "proportion"
    for x in comparison.metric
]

table_map = {
    "01_mathematical_methods":math,
    "02_learned_methods":learned,
    "03_component_integration":ablation,
    "04_validation_candidates":valid,
    "05_frozen_candidates":frozen,
    "06_diagnostic_all_datasets":diag,
    "07_diagnostic_TEST1016":D.reset_index(),
    "08_e2e_all_datasets":e2e,
    "09_e2e_TEST501":E.reset_index(),
    "10_grouped_diagnostic_results":grouped,
    "11_grouped_bootstrap_intervals":gci,
    "12_e2e_bootstrap_intervals":eci,
    "13_paired_error_changes":changes,
    "14_pairwise_complementarity":pairs,
    "15_oracle_complementarity":oracle,
    "16_source_specific_results":source,
    "17_e2e_error_decomposition":errors,
    "18_overlap_diagnostic_deltas":overlap,
    "19_overlap_e2e_deltas":overlap_e2e,
    "20_final_method_comparison":final,
    "21_priority_scenarios":priority,
    "22_weight_sensitivity":weights,
    "23_verified_decision_benchmark":bench,
    "24_final_V6_V7_comparison":comparison
}

table_records = []

for name,df in table_map.items():

    p = TABLES/f"{name}.csv"

    df.to_csv(p,index=False,encoding="utf-8-sig")

    table_records.append({
        "name":name,
        "path":str(p.relative_to(OUT)),
        "rows":len(df),
        "columns":len(df.columns),
        "sha256":sha(p)
    })

print("Scientific tables saved:",len(table_records))

# ============================================================
# 4. Figure settings
# ============================================================

plt.rcParams.update({
    "font.family":"DejaVu Sans",
    "font.size":10,
    "axes.titlesize":12,
    "axes.labelsize":10,
    "axes.spines.top":False,
    "axes.spines.right":False,
    "figure.facecolor":"white",
    "savefig.facecolor":"white",
    "svg.fonttype":"none",
    "pdf.fonttype":42
})

colors = {
    "V6":"#64748b",
    "MIX_G":"#94a3b8",
    "K1":"#a78bfa",
    "K2":"#2563eb",
    "K3":"#0891b2",
    "K4":"#d97706",
    "K5":"#15803d",
    "K6":"#b45309"
}

labels = {
    "accuracy":("Tikslumas","Accuracy"),
    "sensitivity":("Jautrumas","Sensitivity"),
    "specificity":("Specifiškumas","Specificity"),
    "precision":("Preciziškumas","Precision"),
    "f1":("F1 rodiklis","F1 score"),
    "roc_auc":("ROC-AUC","ROC-AUC"),
    "balanced_accuracy":(
        "Subalansuotas tikslumas",
        "Balanced accuracy"
    ),
    "e2e_accuracy":("E2E tikslumas","E2E accuracy"),
    "e2e_balanced_accuracy":(
        "E2E subalansuotas tikslumas",
        "E2E balanced accuracy"
    ),
    "e2e_macro_f1":("E2E Macro F1","E2E macro F1"),
    "positive_e2e":(
        "Teigiamų atvejų E2E",
        "Positive-case E2E"
    ),
    "conditional_zone_accuracy":(
        "Sąlyginis zonos tikslumas",
        "Conditional zone accuracy"
    )
}

def tr(lt,en,lang):
    return lt if lang=="LT" else en

def ml(key,lang):
    return labels.get(key,(key,key))[0 if lang=="LT" else 1]

def finish(ax,title,ylabel=None,xlabel=None):

    ax.set_title(title,pad=12)

    if ylabel:
        ax.set_ylabel(ylabel)

    if xlabel:
        ax.set_xlabel(xlabel)

    ax.grid(axis="y",alpha=.20)
    ax.set_axisbelow(True)

def bars(ax,values,names,percent=True):

    vals = np.asarray(values,dtype=float)

    if percent:
        vals = vals*100

    ax.bar(
        names,vals,
        color=[colors.get(n,"#527c9b") for n in names],
        width=.68
    )

    if percent:
        ax.set_ylim(0,108)

    for i,v in enumerate(vals):
        if np.isfinite(v):
            ax.text(
                i,v,
                f"{v:.1f}" if percent else f"{v:.0f}",
                ha="center",va="bottom",fontsize=8
            )

def grouped_bars(ax,df,cols,lang):

    x = np.arange(len(df))
    width = .80/len(cols)

    for j,c in enumerate(cols):

        ax.bar(
            x+(j-(len(cols)-1)/2)*width,
            df[c]*100,
            width=width,
            label=ml(c,lang)
        )

    ax.set_xticks(x,df.index)
    ax.set_ylim(0,108)
    ax.legend(fontsize=8,ncol=2)

def heatmap(ax,matrix,cmap="Blues",fmt=".1f",
            vmin=None,vmax=None):

    arr = matrix.to_numpy(dtype=float)

    im = ax.imshow(
        arr,aspect="auto",cmap=cmap,
        vmin=vmin,vmax=vmax
    )

    ax.set_xticks(
        range(len(matrix.columns)),
        matrix.columns,rotation=35,ha="right"
    )

    ax.set_yticks(
        range(len(matrix.index)),
        matrix.index
    )

    finite = arr[np.isfinite(arr)]

    midpoint = (
        (finite.min()+finite.max())/2
        if len(finite) else 0
    )

    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):

            val = arr[i,j]

            if np.isfinite(val):
                ax.text(
                    j,i,format(val,fmt),
                    ha="center",va="center",
                    fontsize=8,
                    color="white" if val>midpoint else "black"
                )

    ax.figure.colorbar(im,ax=ax,shrink=.8)

figure_records = []

def save(fig,name,lang):

    folder = FIGURES/lang

    folder.mkdir(parents=True,exist_ok=True)

    fig.tight_layout()

    for ext in ["png","svg","pdf"]:

        path = folder/f"{name}_{lang}.{ext}"

        fig.savefig(
            path,
            dpi=600 if ext=="png" else None,
            bbox_inches="tight",
            pad_inches=.12
        )

        figure_records.append({
            "figure":name,
            "language":lang,
            "format":ext,
            "path":str(path.relative_to(OUT)),
            "bytes":path.stat().st_size,
            "sha256":sha(path)
        })

    plt.close(fig)

def new(figsize=(9,5)):
    return plt.subplots(figsize=figsize)

def forest(ax,df,lang,title):

    df = df.reset_index(drop=True)

    assert len(df)>0

    y = np.arange(len(df))

    d = df.difference.to_numpy()*100
    lo = df.ci95_lower.to_numpy()*100
    hi = df.ci95_upper.to_numpy()*100

    ax.hlines(y,lo,hi,color="#475569",linewidth=1.5)
    ax.scatter(d,y,color="#15803d",zorder=3)
    ax.axvline(0,color="black",linestyle="--",linewidth=1)

    ax.set_yticks(y,df["display"])
    ax.invert_yaxis()

    ax.set_xlabel(
        tr(
            "Rodiklio skirtumas (proc. p.)",
            "Metric difference (percentage points)",
            lang
        )
    )

    ax.set_title(title)
    ax.grid(axis="x",alpha=.20)

# ============================================================
# 5. Generate bilingual figures
# ============================================================

for lang in ["LT","EN"]:

    pct = tr("Rodiklis (%)","Metric (%)",lang)
    count = tr("Vaizdų skaičius","Number of images",lang)

    # 01 Mathematical methods

    a = math.sort_values("objective")

    fig,ax = new((10,6))

    ax.barh(
        a.family,a.objective*100,
        color="#527c9b"
    )

    ax.set_xlim(0,100)

    ax.set_xlabel(
        tr("Vertinimo funkcija (%)","Objective score (%)",lang)
    )

    ax.set_title(tr(
        "Matematinių derinimo metodų palyginimas",
        "Comparison of mathematical fusion methods",
        lang
    ))

    save(fig,"01_mathematical_methods",lang)

    # 02 Learned methods

    a = learned.sort_values(
        "objective",ascending=False
    ).copy()

    a["label"] = (
        a.feature_set.astype(str)+" / "+
        a.algorithm.astype(str)
    )

    a = a.sort_values("objective")

    fig,ax = new((11,11))

    ax.barh(
        a.label,a.objective*100,
        color="#527c9b"
    )

    ax.set_xlim(0,100)

    ax.set_xlabel(
        tr("Vertinimo funkcija (%)","Objective score (%)",lang)
    )

    ax.set_title(tr(
        "Išmoktų diagnostinio derinimo metodų palyginimas",
        "Comparison of learned diagnostic fusion methods",
        lang
    ))

    save(fig,"02_learned_methods",lang)

    # 03 Feature integration

    a = ablation.copy()

    a["label"] = (
        a.feature_set.astype(str)+" / "+
        a.algorithm.astype(str)
    )

    fig,ax = new((11,5.5))

    grouped_bars(
        ax,a.set_index("label"),
        ["sensitivity","specificity","f1"],
        lang
    )

    ax.tick_params(axis="x",rotation=25)

    finish(ax,tr(
        "Geriausių skirtingų požymių grupių metodų palyginimas",
        "Best methods across feature groups",
        lang
    ),pct)

    save(fig,"03_feature_group_comparison",lang)

    # 04 VALID candidate results

    a = valid[
        valid.cohort.eq("VALID518")
    ].copy()

    if len(a)!=6:

        cohorts = valid.groupby("cohort").n.max()

        largest = cohorts.idxmax()

        a = valid[
            valid.cohort.eq(largest)
        ].copy()

        assert a.n.max()==518

    a = a.set_index("candidate").loc[candidates]

    fig,ax = new()

    grouped_bars(
        ax,a,
        ["sensitivity","specificity","f1"],
        lang
    )

    finish(ax,tr(
        "Kandidatų kryžminio vertinimo rezultatai – VALID518",
        "Candidate cross-validation results – VALID518",
        lang
    ),pct)

    save(fig,"04_validation_candidates",lang)

    # 05 Diagnostic metrics

    fig,ax = new((10,5.5))

    grouped_bars(
        ax,D,
        ["accuracy","sensitivity","specificity","f1"],
        lang
    )

    finish(ax,tr(
        "Diagnostinių metodų palyginimas – TEST1016",
        "Diagnostic method comparison – TEST1016",
        lang
    ),pct)

    save(fig,"05_diagnostic_metrics",lang)

    # 06 Confusion matrices

    fig,axes = plt.subplots(
        2,4,figsize=(12,6.5)
    )

    classes = [
        tr("Nėra lūžio","No fracture",lang),
        tr("Lūžis","Fracture",lang)
    ]

    for ax,m in zip(axes.ravel(),methods):

        a = D.loc[m]

        mat = np.array([
            [a.TN,a.FP],
            [a.FN,a.TP]
        ],dtype=int)

        ax.imshow(
            mat,cmap="Blues",vmin=0,vmax=592
        )

        for i in range(2):
            for j in range(2):
                ax.text(
                    j,i,str(mat[i,j]),
                    ha="center",va="center",
                    color="white" if mat[i,j]>296 else "black"
                )

        ax.set_xticks(
            [0,1],classes,rotation=25,ha="right"
        )

        ax.set_yticks([0,1],classes)
        ax.set_title(m)

    fig.suptitle(tr(
        "Klaidų matricos – TEST1016",
        "Confusion matrices – TEST1016",
        lang
    ))

    fig.supxlabel(tr(
        "Prognozuota klasė","Predicted class",lang
    ))

    fig.supylabel(tr(
        "Tikroji klasė","True class",lang
    ))

    save(fig,"06_confusion_matrices",lang)

    # 07 ROC curves

    fig,ax = new((8,6))

    for m in methods:

        a = pred[pred.candidate.eq(m)]

        x,y,_ = roc_curve(
            a.gt_fracture.astype(int),
            a.fracture_score
        )

        ax.plot(
            x,y,color=colors[m],
            linewidth=2.2 if m=="K5" else 1.3,
            label=f"{m} ({D.loc[m,'roc_auc']:.3f})"
        )

    ax.plot([0,1],[0,1],"--",color="gray")

    ax.legend(fontsize=8,loc="lower right")

    ax.set(
        xlim=(0,1),ylim=(0,1.02),
        xlabel=tr(
            "Klaidingai teigiamų dalis",
            "False positive rate",lang
        ),
        ylabel=tr(
            "Teisingai teigiamų dalis",
            "True positive rate",lang
        ),
        title="ROC – TEST1016"
    )

    save(fig,"07_roc_curves",lang)

    # 08 Precision-recall

    fig,ax = new((8,6))

    for m in methods:

        a = pred[pred.candidate.eq(m)]

        precision,recall,_ = precision_recall_curve(
            a.gt_fracture.astype(int),
            a.fracture_score
        )

        ax.plot(
            recall,precision,color=colors[m],
            linewidth=2.2 if m=="K5" else 1.3,
            label=f"{m} ({D.loc[m,'pr_auc']:.3f})"
        )

    ax.axhline(
        424/1016,color="gray",linestyle="--"
    )

    ax.legend(fontsize=8)

    ax.set(
        xlim=(0,1),ylim=(0,1.02),
        xlabel=tr("Jautrumas","Recall",lang),
        ylabel=tr("Preciziškumas","Precision",lang),
        title="Precision–Recall – TEST1016"
    )

    save(fig,"08_precision_recall",lang)

    # 09 Sensitivity-specificity tradeoff

    fig,ax = new((8,6))

    for m in methods:

        x = D.loc[m,"specificity"]*100
        y = D.loc[m,"sensitivity"]*100

        ax.scatter(
            x,y,s=100 if m=="K5" else 55,
            color=colors[m]
        )

        ax.annotate(
            m,(x,y),xytext=(5,5),
            textcoords="offset points"
        )

    ax.set_xlim(77,99)
    ax.set_ylim(78,90)

    finish(ax,tr(
        "Jautrumo ir specifiškumo kompromisas",
        "Sensitivity-specificity trade-off",
        lang
    ),
    tr("Jautrumas (%)","Sensitivity (%)",lang),
    tr("Specifiškumas (%)","Specificity (%)",lang))

    save(fig,"09_sensitivity_specificity",lang)

    # 10 Cohort F1

    a = diag.pivot(
        index="candidate",columns="dataset",values="f1"
    ).loc[methods,["TEST212","TEST289","TEST515"]]

    fig,ax = new((10,5))

    grouped_bars(ax,a,list(a.columns),lang)

    finish(ax,tr(
        "F1 rodiklis atskiruose TEST rinkiniuose",
        "F1 scores across TEST cohorts",
        lang
    ),"F1 (%)")

    save(fig,"10_cohort_f1",lang)

    # 11 Source F1

    a = source.pivot(
        index="source",columns="method",values="f1"
    )[methods]*100

    fig,ax = new((10,5))

    heatmap(ax,a,vmin=0,vmax=100)

    ax.set_title(tr(
        "F1 rodiklis pagal duomenų šaltinį (%)",
        "F1 score by data source (%)",
        lang
    ))

    save(fig,"11_source_f1_heatmap",lang)

    # 12 FP and FN

    fig,ax = new()

    x = np.arange(8)

    ax.bar(
        x-.18,D.FP,.36,label="FP",
        color="#d97706"
    )

    ax.bar(
        x+.18,D.FN,.36,label="FN",
        color="#b91c1c"
    )

    ax.set_xticks(x,methods)
    ax.legend()

    finish(ax,tr(
        "Klaidingų diagnostinių sprendimų palyginimas",
        "Comparison of diagnostic errors",
        lang
    ),count)

    save(fig,"12_fp_fn_comparison",lang)

    # 13 Paired error changes

    a = changes[
        changes.subset.eq("TEST1016")
        &changes.reference.eq("MIX_G")
    ].set_index("method").loc[candidates]

    fig,ax = new((10,5))

    x = np.arange(len(a))

    ax.bar(
        x,a.rescued_FN,
        label=tr("Ištaisytos FN","Rescued FN",lang),
        color="#15803d"
    )

    ax.bar(
        x,a.rescued_FP,bottom=a.rescued_FN,
        label=tr("Ištaisytos FP","Rescued FP",lang),
        color="#86b79a"
    )

    ax.bar(
        x,-a.new_FN,
        label=tr("Naujos FN","New FN",lang),
        color="#b91c1c"
    )

    ax.bar(
        x,-a.new_FP,bottom=-a.new_FN,
        label=tr("Naujos FP","New FP",lang),
        color="#e5a078"
    )

    ax.axhline(0,color="black",linewidth=.8)
    ax.set_xticks(x,candidates)
    ax.legend(ncol=2,fontsize=8)

    finish(ax,tr(
        "Klaidų pokyčiai, palyginti su MIX_G",
        "Paired error changes relative to MIX_G",
        lang
    ),count)

    save(fig,"13_paired_error_changes",lang)

    # 14 Shared errors

    a = pd.DataFrame(
        np.nan,index=methods,columns=methods
    )

    for m in methods:
        a.loc[m,m] = D.loc[m,"FP"]+D.loc[m,"FN"]

    for row in pairs[
        pairs.subset.eq("TEST1016")
    ].itertuples(index=False):

        a.loc[row.method_a,row.method_b] = row.both_wrong
        a.loc[row.method_b,row.method_a] = row.both_wrong

    assert not a.isna().any().any()

    fig,ax = new((8,7))

    heatmap(ax,a,fmt=".0f",vmin=0)

    ax.set_title(tr(
        "Bendrų diagnostinių klaidų matrica",
        "Shared diagnostic error matrix",
        lang
    ))

    save(fig,"14_shared_error_matrix",lang)

    # 15 Oracle

    a = oracle[
        oracle.subset.eq("TEST1016")
        &oracle.endpoint.eq("ALL")
    ].copy()

    fig,ax = new((11,5))

    x = np.arange(len(a))

    ax.bar(
        x-.18,a.best_individual_accuracy*100,.36,
        label=tr(
            "Geriausias individualus metodas",
            "Best individual method",lang
        )
    )

    ax.bar(
        x+.18,a.oracle_accuracy*100,.36,
        label=tr(
            "Teorinis Oracle",
            "Theoretical oracle",lang
        )
    )

    ax.set_xticks(
        x,a.family,rotation=20,ha="right"
    )

    ax.set_ylim(0,105)
    ax.legend()

    finish(ax,tr(
        "Teorinis metodų papildomumo potencialas",
        "Theoretical method complementarity",
        lang
    ),pct)

    save(fig,"15_oracle_potential",lang)

    # 16 E2E metrics

    fig,ax = new((11,5.5))

    grouped_bars(
        ax,E,
        [
            "e2e_accuracy",
            "e2e_balanced_accuracy",
            "e2e_macro_f1",
            "positive_e2e"
        ],
        lang
    )

    finish(ax,tr(
        "Visos klasifikavimo grandinės rezultatai – TEST501",
        "End-to-end classification results – TEST501",
        lang
    ),pct)

    save(fig,"16_e2e_metrics",lang)

    # 17 E2E error decomposition

    a = errors[
        errors.dataset.eq("TEST501")
    ].set_index("method").loc[methods]

    fig,ax = new((10,5.5))

    bottom = np.zeros(8)

    categories = [
        ("DIAGNOSTIC_FN","Neaptiktas lūžis",
         "Missed fracture","#b91c1c"),
        ("DIAGNOSTIC_FP","Klaidingai aptiktas lūžis",
         "False fracture detection","#d97706"),
        ("ZONE_UNCERTAIN","Nenustatyta zona",
         "Uncertain zone","#64748b"),
        ("ZONE_INCORRECT","Neteisinga zona",
         "Incorrect zone","#2563eb")
    ]

    for key,lt,en,color in categories:

        ax.bar(
            methods,a[key],bottom=bottom,
            color=color,label=tr(lt,en,lang)
        )

        bottom += a[key].to_numpy()

    ax.legend(fontsize=8,ncol=2)

    finish(ax,tr(
        "Visos grandinės klaidų struktūra – TEST501",
        "End-to-end error decomposition – TEST501",
        lang
    ),count)

    save(fig,"17_e2e_error_decomposition",lang)

    # 18 Grouped diagnostic confidence intervals

    a = gci[
        gci.dataset.eq("TEST1016")
        &gci.reference.isin(["V6","MIX_G"])
        &gci.candidate.isin(["K2","K5"])
        &gci.metric.eq("f1")
    ].copy()

    if len(a)!=4:

        possible = a.groupby("subset").images.max()
        selected_subset = possible.idxmax()

        a = a[
            a.subset.eq(selected_subset)
        ].copy()

    assert len(a)==4
    assert a.images.eq(1016).all()

    a["display"] = (
        a.candidate+" − "+a.reference
    )

    fig,ax = new((8,4))

    forest(ax,a,lang,tr(
        "F1 skirtumai ir grupiniai 95 % PI",
        "F1 differences and grouped 95% CIs",
        lang
    ))

    save(fig,"18_grouped_f1_intervals",lang)

    # 19 E2E confidence intervals

    a = eci[
        eci.dataset.eq("TEST501")
        &eci.reference.isin(["V6","MIX_G"])
        &eci.candidate.isin(["K2","K5"])
    ].copy()

    units = a.bootstrap_unit.astype(str).unique()

    grouped_units = [
        x for x in units
        if "group" in x.lower() or "patient" in x.lower()
    ]

    assert len(grouped_units)==1,units

    a = a[
        a.bootstrap_unit.eq(grouped_units[0])
    ].copy()

    assert len(a)==8

    a["display"] = (
        a.candidate+" − "+a.reference+
        " / "+a.endpoint.astype(str)
    )

    fig,ax = new((9,5))

    forest(ax,a,lang,tr(
        "E2E skirtumai ir grupiniai 95 % PI",
        "E2E differences and grouped 95% CIs",
        lang
    ))

    save(fig,"19_e2e_intervals",lang)

    # 20 Overlap sensitivity

    a = overlap[
        overlap.original_dataset.eq("TEST1016")
    ].set_index("candidate").loc[methods]

    fig,ax = new((10,5))

    x = np.arange(8)
    cols = [
        "delta_accuracy","delta_sensitivity",
        "delta_specificity","delta_f1"
    ]

    for j,c in enumerate(cols):

        ax.bar(
            x+(j-1.5)*.19,
            a[c]*100,.19,
            label=ml(c.removeprefix("delta_"),lang)
        )

    ax.axhline(0,color="black",linewidth=.8)
    ax.set_xticks(x,methods)
    ax.legend(ncol=2,fontsize=8)

    finish(ax,tr(
        "Rodiklių pokyčiai pašalinus 11 persidengiančių vaizdų",
        "Metric changes after excluding 11 overlapping images",
        lang
    ),tr("Pokytis (proc. p.)","Change (percentage points)",lang))

    save(fig,"20_overlap_sensitivity",lang)

    # 21 Patient identity subsets

    a = grouped[
        grouped.dataset.eq("TEST1016")
    ].copy()

    subsets = a.groupby("subset").images.max()

    subgroup_names = subsets[
        subsets.lt(1016)
    ].index.tolist()

    assert len(subgroup_names)==2
    assert subsets.loc[subgroup_names].sum()==1016

    a = a[
        a.subset.isin(subgroup_names)
    ].pivot(
        index="candidate",columns="subset",values="f1"
    ).loc[methods]

    fig,ax = new((10,5))

    grouped_bars(ax,a,list(a.columns),lang)

    finish(ax,tr(
        "F1 pagal paciento identifikavimo galimybę",
        "F1 by patient identity availability",
        lang
    ),"F1 (%)")

    save(fig,"21_patient_identity_subsets",lang)

    # 22 Priority scenarios

    a = priority.pivot(
        index="method",columns="scenario",values="rank"
    ).loc[methods]

    fig,ax = new((9,5.5))

    heatmap(
        ax,a,cmap="RdYlGn_r",fmt=".0f",
        vmin=1,vmax=8
    )

    ax.set_title(tr(
        "Metodų reitingai pagal vertinimo prioritetus",
        "Method rankings under priority scenarios",
        lang
    ))

    save(fig,"22_priority_rankings",lang)

    # 23 Weight sensitivity

    a = weights.set_index("method").loc[methods]

    fig,ax = new((10,5))

    x = np.arange(8)

    ax.bar(
        x-.18,a.first_place_fraction*100,.36,
        label=tr("Pirma vieta","First place",lang)
    )

    ax.bar(
        x+.18,a.top3_fraction*100,.36,
        label=tr("Pirmos trys vietos","Top three",lang)
    )

    ax.set_xticks(x,methods)
    ax.set_ylim(0,105)
    ax.legend()

    finish(ax,tr(
        "Reitingų jautrumas kriterijų svoriams",
        "Ranking sensitivity to criterion weights",
        lang
    ),tr("Svorių kombinacijų dalis (%)",
          "Weight combinations (%)",lang))

    save(fig,"23_weight_sensitivity",lang)

    # 24 Decision benchmark

    a = bench.set_index("candidate").loc[
        ["K2","K3","K4","K5","K6"]
    ]

    fig,ax = new((9,5))

    x = np.arange(len(a))

    ax.bar(
        x,a.single_median_ms,
        color=[colors[m] for m in a.index]
    )

    for i,v in enumerate(a.single_median_ms):
        ax.text(
            i,v,f"{v:.3f}",
            ha="center",va="bottom"
        )

    ax.set_xticks(x,a.index)

    finish(ax,tr(
        "Diagnostinio derinimo algoritmo vykdymo mediana",
        "Median diagnostic fusion model latency",
        lang
    ),tr("Trukmė (ms)","Latency (ms)",lang))

    save(fig,"24_decision_latency",lang)

    # 25 Final V6 versus V7

    cols = [
        "accuracy","sensitivity","specificity",
        "f1","e2e_accuracy",
        "e2e_balanced_accuracy","positive_e2e"
    ]

    a = F.loc[["V6","K5"],cols].T*100

    fig,ax = new((10,6))

    y = np.arange(len(a))

    ax.barh(
        y-.18,a.V6,.36,
        color=colors["V6"],label="Full Fusion V6"
    )

    ax.barh(
        y+.18,a.K5,.36,
        color=colors["K5"],label="Full Fusion V7 (K5)"
    )

    for i in range(len(a)):

        ax.text(
            a.V6.iloc[i]+.5,i-.18,
            f"{a.V6.iloc[i]:.2f}",
            va="center",fontsize=8
        )

        ax.text(
            a.K5.iloc[i]+.5,i+.18,
            f"{a.K5.iloc[i]:.2f}",
            va="center",fontsize=8
        )

    ax.set_yticks(y,[ml(c,lang) for c in cols])
    ax.set_xlim(0,110)
    ax.invert_yaxis()
    ax.legend(loc="lower right")

    ax.set_xlabel(pct)

    ax.set_title(tr(
        "Galutinis Full Fusion V6 ir V7 palyginimas",
        "Final comparison of Full Fusion V6 and V7",
        lang
    ))

    save(fig,"25_final_V6_V7_comparison",lang)

    print(
        f"{lang} figures generated:",
        len([x for x in figure_records
             if x["language"]==lang])
    )

# ============================================================
# 6. Final scientific catalog
# ============================================================

fig_catalog = pd.DataFrame(figure_records)
table_catalog = pd.DataFrame(table_records)

assert fig_catalog.figure.nunique()==25
assert len(fig_catalog)==150
assert len(table_catalog)==24

assert not fig_catalog.duplicated(
    ["figure","language","format"]
).any()

fig_catalog.to_csv(
    OUT/"final_figure_catalog.csv",index=False
)

table_catalog.to_csv(
    OUT/"final_table_catalog.csv",index=False
)

for row in fig_catalog.itertuples(index=False):
    assert sha(OUT/row.path)==row.sha256

for row in table_catalog.itertuples(index=False):
    assert sha(OUT/row.path)==row.sha256

for row in catalog.itertuples(index=False):
    assert sha(V7/row.relative_path)==row.sha256

assert sha(lock_path)==LOCK_SHA

report = {
    "status":"FINAL_SCIENTIFIC_RESULTS_GENERATED",
    "selected_candidate":"V7_K5_ABCD_HGB",
    "final_method_lock_sha256":LOCK_SHA,
    "original_source_tables":106,
    "scientific_tables":len(table_catalog),
    "distinct_figures":25,
    "figure_files":len(fig_catalog),
    "languages":["LT","EN"],
    "formats":["PNG","SVG","PDF"],
    "png_dpi":600,
    "figure_catalog_sha256":sha(
        OUT/"final_figure_catalog.csv"
    ),
    "table_catalog_sha256":sha(
        OUT/"final_table_catalog.csv"
    ),
    "source_files_modified":False,
    "model_parameters_modified":False,
    "retrospective_selection":True,
    "independent_confirmation":False,
    "live_pipeline_validated":False,
    "runtime_seconds":time.perf_counter()-t0
}

(OUT/"final_scientific_results_report.json").write_text(
    json.dumps(report,indent=2),
    encoding="utf-8"
)

print("\n"+"="*70)
print("FINAL SCIENTIFIC RESULTS GENERATED")
print("Scientific tables:",len(table_catalog))
print("Distinct figures:",fig_catalog.figure.nunique())
print("Figure files:",len(fig_catalog))
print("Languages: LT / EN")
print("Formats: PNG 600 DPI / SVG / PDF")
print("Original source integrity: PASS")
print("Final V7 method lock: PASS")
print("Runtime:",round(report["runtime_seconds"],2),"s")
print("="*70)
