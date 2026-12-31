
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
import joblib
import sklearn
import ast

from sklearn.model_selection import (
    StratifiedGroupKFold,
    ParameterGrid
)

P = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
V7 = P / "Full_Fusion_V7_Experimental"

OUT = V7 / "results/frozen_candidates"

if (OUT/"freeze_manifest.json").exists():
    raise RuntimeError(
        "Candidates already frozen. Refusing overwrite."
    )

OUT.mkdir(parents=True,exist_ok=True)

START = time.perf_counter()

FEATURE_PATH = V7/"data/valid518_unified_features.csv"

df = pd.read_csv(FEATURE_PATH)

y = df.label.to_numpy(dtype=int)
groups = df.global_patient_group.to_numpy()

assert len(df)==518
assert df.sha256.is_unique
assert len(np.unique(groups))==437
assert set(np.unique(y))=={0,1}

def sha(p):
    return hashlib.sha256(
        Path(p).read_bytes()
    ).hexdigest()

def save_json(path,data):
    path.write_text(
        json.dumps(data,indent=2),
        encoding="utf-8"
    )

print("="*70)
print("FULL FUSION V7 - FINAL CANDIDATE FREEZE")
print("="*70)

print("\n[1] LOAD VERIFIED EXPERIMENT DEFINITIONS")

source = V7/"scripts/evaluate_v7_extended_learned.py"

tree = ast.parse(
    source.read_text(encoding="utf-8-sig")
)

required = {
    "metrics",
    "build_model",
    "GRIDS",
    "THRESHOLDS"
}

nodes = []

for node in tree.body:

    if isinstance(node,ast.Import):
        nodes.append(node)

    elif isinstance(node,ast.ImportFrom):
        nodes.append(node)

    elif isinstance(node,ast.FunctionDef):
        if node.name in required:
            nodes.append(node)

    elif isinstance(node,ast.Assign):

        names = {
            t.id for t in node.targets
            if isinstance(t,ast.Name)
        }

        if names & required:
            nodes.append(node)

namespace = {}

exec(
    compile(
        ast.Module(body=nodes,type_ignores=[]),
        str(source),
        "exec"
    ),
    namespace
)

metrics = namespace["metrics"]
build_model = namespace["build_model"]
GRIDS = namespace["GRIDS"]
THRESHOLDS = namespace["THRESHOLDS"]

FEATURE_SETS = json.loads(
    (
        V7/"results/extended_learned_diagnosis"
        /"feature_sets.json"
    ).read_text(encoding="utf-8-sig")
)

splits = list(
    StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    ).split(df,y,groups)
)

for tr,va in splits:

    assert not set(groups[tr]) & set(groups[va])

    assert len(np.unique(y[tr]))==2
    assert len(np.unique(y[va]))==2

print("Development images:",len(df))
print("Patient groups:",len(np.unique(groups)))
print("Grouped folds:",len(splits))
print("Experiment definitions: PASS")

registry = []
search_rows = []

print("\n[2] FREEZE MATHEMATICAL CANDIDATE")

c1 = df.cls_V5_ConvNeXtTiny.to_numpy()
c2 = df.cls_V5_EfficientNetV2S.to_numpy()

math_registry = json.loads(
    (
        V7/"results/extended_mathematical_diagnosis"
        /"configuration_registry.json"
    ).read_text(encoding="utf-8-sig")
)

adaptive = [
    cfg for cfg in math_registry
    if cfg["family"]=="ADAPTIVE"
]

results = []

for cfg in adaptive:

    w = np.clip(
        0.5
        +cfg["direction"]
        *cfg["alpha"]
        *abs(c1-c2),
        0,1
    )

    score = w*c1+(1-w)*c2

    pred = (
        score>=cfg["threshold"]
    ).astype(int)

    values = [
        metrics(y[va],pred[va])["objective"]
        for tr,va in splits
    ]

    row = {
        **cfg,
        "cv_objective":float(np.mean(values)),
        "cv_std":float(np.std(values))
    }

    results.append(row)

    search_rows.append({
        "candidate":"V7_K1_ADAPTIVE",
        **row
    })

best = sorted(
    results,
    key=lambda r:(
        -r["cv_objective"],
        r["cv_std"],
        r["id"]
    )
)[0]

config = {
    "candidate":"V7_K1_ADAPTIVE",
    "type":"MATHEMATICAL",
    "features":[
        "cls_V5_ConvNeXtTiny",
        "cls_V5_EfficientNetV2S"
    ],
    "alpha":best["alpha"],
    "direction":best["direction"],
    "threshold":best["threshold"],
    "cv_objective":best["cv_objective"],
    "cv_std":best["cv_std"]
}

path = OUT/"V7_K1_ADAPTIVE.json"

save_json(path,config)

registry.append({
    **config,
    "config_file":path.name,
    "config_sha256":sha(path)
})

print(
    "V7_K1_ADAPTIVE",
    "| alpha:",config["alpha"],
    "| direction:",config["direction"],
    "| threshold:",config["threshold"],
    "| CV:",round(config["cv_objective"],6)
)

print("\n[3] FIT AND FREEZE LEARNED CANDIDATES")

candidates = [
    (
        "V7_K2_DETECTOR_L1",
        "B_DETECTOR",
        "LOGISTIC_L1"
    ),
    (
        "V7_K3_AB_L2",
        "AB_CLASSIFIER_DETECTOR",
        "LOGISTIC_L2"
    ),
    (
        "V7_K4_ABC_HGB",
        "ABC_ANATOMY",
        "HIST_GRADIENT_BOOSTING"
    ),
    (
        "V7_K5_ABCD_HGB",
        "ABCD_FULL",
        "HIST_GRADIENT_BOOSTING"
    ),
    (
        "V7_K6_ABCD_RF",
        "ABCD_FULL",
        "RANDOM_FOREST"
    )
]

for name,fs,algorithm in candidates:

    t0 = time.perf_counter()

    cols = FEATURE_SETS[fs]

    assert not set(cols) & {
        "sha256","label","source",
        "cohort","global_patient_group"
    }

    X = df[cols].to_numpy(dtype=float)

    assert np.isfinite(X).all()

    results = []

    for params in ParameterGrid(GRIDS[algorithm]):

        fold_scores = []

        for tr,va in splits:

            model = build_model(
                algorithm,params
            )

            model.fit(X[tr],y[tr])

            prob = model.predict_proba(
                X[va]
            )[:,1]

            fold_scores.append((va,prob))

        for threshold in THRESHOLDS:

            values = [
                metrics(
                    y[va],
                    (prob>=threshold).astype(int)
                )["objective"]
                for va,prob in fold_scores
            ]

            row = {
                "candidate":name,
                "params":json.dumps(
                    params,sort_keys=True
                ),
                "threshold":float(threshold),
                "cv_objective":float(np.mean(values)),
                "cv_std":float(np.std(values))
            }

            results.append(row)
            search_rows.append(row.copy())

    best = sorted(
        results,
        key=lambda r:(
            -r["cv_objective"],
            r["cv_std"],
            abs(r["threshold"]-0.5),
            r["params"]
        )
    )[0]

    params = json.loads(best["params"])

    model = build_model(algorithm,params)

    model.fit(X,y)

    model_path = OUT/(name+".joblib")

    joblib.dump(model,model_path,compress=3)

    restored = joblib.load(model_path)

    assert np.allclose(
        model.predict_proba(X),
        restored.predict_proba(X),
        atol=1e-12,
        rtol=0
    )

    config = {
        "candidate":name,
        "type":"LEARNED",
        "algorithm":algorithm,
        "feature_set":fs,
        "features":cols,
        "feature_count":len(cols),
        "params":params,
        "threshold":best["threshold"],
        "cv_objective":best["cv_objective"],
        "cv_std":best["cv_std"],
        "model_file":model_path.name,
        "model_sha256":sha(model_path)
    }

    config_path = OUT/(name+".json")

    save_json(config_path,config)

    registry.append({
        **config,
        "config_file":config_path.name,
        "config_sha256":sha(config_path)
    })

    print(
        name,
        "| features:",len(cols),
        "| threshold:",best["threshold"],
        "| CV:",round(best["cv_objective"],6),
        "| seconds:",round(time.perf_counter()-t0,2),
        flush=True
    )

    print("  Parameters:",params)

print("\n[4] SAVE FROZEN REGISTRY")

pd.DataFrame(search_rows).to_csv(
    OUT/"final_parameter_search.csv",
    index=False
)

pd.DataFrame(registry).drop(
    columns=["features"],
    errors="ignore"
).to_csv(
    OUT/"frozen_candidate_summary.csv",
    index=False
)

assert len(registry)==6

manifest = {
    "status":"V7_CANDIDATES_FROZEN",
    "candidate_count":len(registry),
    "development_images":len(df),
    "patient_groups":len(np.unique(groups)),
    "development_feature_sha256":sha(FEATURE_PATH),
    "learned_experiment_script_sha256":sha(source),
    "feature_generator_sha256":sha(
        V7/"scripts/build_v7_unified_features.py"
    ),
    "selection_folds":5,
    "selection_random_state":42,
    "selection_objective":
        "0.5*balanced_accuracy+0.5*F1",
    "primary_candidate":"V7_K2_DETECTOR_L1",
    "full_fusion_candidate":"V7_K5_ABCD_HGB",
    "control_threshold":0.68,
    "sklearn_version":sklearn.__version__,
    "protected_test_used":False,
    "base_neural_networks_retrained":False,
    "independent_validation_confirmed":False,
    "candidates":registry,
    "runtime_seconds":time.perf_counter()-START
}

save_json(
    OUT/"freeze_manifest.json",
    manifest
)

print("\n[5] VERIFY FROZEN ARTIFACTS")

for cfg in registry:

    assert sha(
        OUT/cfg["config_file"]
    )==cfg["config_sha256"]

    if cfg["type"]=="LEARNED":

        assert sha(
            OUT/cfg["model_file"]
        )==cfg["model_sha256"]

print("Mathematical candidates: 1")
print("Learned candidates: 5")
print("Artifact integrity: PASS")
print("Freeze manifest SHA256:",sha(
    OUT/"freeze_manifest.json"
))
print("Runtime seconds:",round(
    manifest["runtime_seconds"],2
))

print("\n"+"="*70)
print("ALL SIX V7 CANDIDATES FROZEN")
print("NO PROTECTED TEST USED")
print("V6 REMAINS UNCHANGED")
print("="*70)
