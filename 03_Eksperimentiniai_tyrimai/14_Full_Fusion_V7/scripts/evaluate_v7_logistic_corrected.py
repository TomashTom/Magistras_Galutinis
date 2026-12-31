
from pathlib import Path
import json
import hashlib
import warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import (
    StratifiedGroupKFold,
    GridSearchCV
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier
)

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    make_scorer
)

warnings.filterwarnings("ignore", category=FutureWarning)

V7 = Path(__file__).resolve().parents[1]
OUT = V7 / "results" / "learned_diagnosis_corrected"
OUT.mkdir(parents=True, exist_ok=True)

DATA = V7 / "data" / "valid154_features.csv"
df = pd.read_csv(DATA)

y = df.label.to_numpy(int)
groups = df.global_patient_group.to_numpy()
folds = df.cam_fold.to_numpy()
baseline = (df.cls_b_score.to_numpy(float) >= 0.56).astype(int)

assert len(df) == 154
assert df.sha256.is_unique

F1 = [
    "cls_b_score",
    "cls_g_score"
]

F2 = F1 + [
    "cls_disagreement",
    "cls_positive_vote_fraction",
    "cls_probability_std",
    "cls_probability_range",
    "cls_bg_absolute_difference",
    "cls_v4_v5_difference"
] + [
    c for c in df.columns
    if c.startswith("cls_V4_")
    or c.startswith("cls_V5_")
]

F3 = F2 + [
    "loc_available",
    "loc_detector_score",
    "loc_consensus",
    "loc_consensus50",
    "det_individual_mean_score",
    "det_individual_score_std",
    "det_individual_max_score",
    "det_MIX_FULL_HYBRID_max_score"
]

F4 = F3 + [
    "loc_cam_a_support",
    "loc_cam_a_top1_inside",
    "loc_cam_a_rank_support"
]

F5 = F4 + [
    "loc_anatomy_available",
    "loc_anatomy_support",
    "loc_anatomy_bbox_fraction",
    "loc_anatomy_center_distance"
]

feature_sets = {
    "F1_CLASSIFIER_MIX": F1,
    "F2_CLASSIFIER_DETAIL": F2,
    "F3_CLASSIFIER_DETECTOR": F3,
    "F4_CLASSIFIER_DETECTOR_CAM": F4,
    "F5_ALL_COMPONENTS": F5
}

for name, cols in feature_sets.items():
    assert len(cols) == len(set(cols))
    assert set(cols).issubset(df.columns)

models = {
    "LOGISTIC_L2": (
        LogisticRegression(
            l1_ratio=0.0,
            solver="saga",
            max_iter=20000,
            random_state=42
        ),
        {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__class_weight": [None, "balanced"]
        }
    ),

    "LOGISTIC_L1": (
        LogisticRegression(
            l1_ratio=1.0,
            solver="saga",
            max_iter=20000,
            random_state=42
        ),
        {
            "model__C": [0.01, 0.1, 1.0, 10.0],
            "model__class_weight": [None, "balanced"]
        }
    ),

    "RANDOM_FOREST": (
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=1
        ),
        {
            "model__max_depth": [2, 3],
            "model__min_samples_leaf": [5, 10],
            "model__class_weight": [None, "balanced"]
        }
    ),

    "EXTRA_TREES": (
        ExtraTreesClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=1
        ),
        {
            "model__max_depth": [2, 3],
            "model__min_samples_leaf": [5, 10],
            "model__class_weight": [None, "balanced"]
        }
    ),

    "GRADIENT_BOOSTING": (
        GradientBoostingClassifier(
            random_state=42
        ),
        {
            "model__n_estimators": [30, 60],
            "model__learning_rate": [0.03, 0.1],
            "model__max_depth": [1, 2],
            "model__min_samples_leaf": [5]
        }
    ),

    "HIST_GRADIENT_BOOSTING": (
        HistGradientBoostingClassifier(
            random_state=42,
            early_stopping=False
        ),
        {
            "model__max_iter": [30, 60],
            "model__learning_rate": [0.03, 0.1],
            "model__max_leaf_nodes": [3, 5],
            "model__min_samples_leaf": [10]
        }
    )
}


models = {
    name: value
    for name, value in models.items()
    if name in {"LOGISTIC_L1", "LOGISTIC_L2"}
}

assert len(models) == 2

def objective(y_true, y_pred):
    return (
        0.5 * balanced_accuracy_score(y_true, y_pred)
        + 0.5 * f1_score(y_true, y_pred, zero_division=0)
    )

scorer = make_scorer(objective)

outer = []
selected = []
search_results = []

print("=" * 70)
print("FULL FUSION V7 - LEARNED DIAGNOSIS")
print("=" * 70)

print("Images:", len(df))
print("Patient groups:", len(np.unique(groups)))
print("Algorithms:", len(models))
print("Feature sets:", len(feature_sets))

for name, cols in feature_sets.items():
    print(f"{name}: {len(cols)} features")

for fold in sorted(np.unique(folds)):

    train = folds != fold
    valid = folds == fold

    assert not (
        set(groups[train]) & set(groups[valid])
    )

    inner = StratifiedGroupKFold(
        n_splits=3,
        shuffle=True,
        random_state=42 + int(fold)
    )

    inner_splits = list(
        inner.split(
            np.zeros(train.sum()),
            y[train],
            groups[train]
        )
    )

    for it, iv in inner_splits:
        assert len(np.unique(y[train][it])) == 2
        assert len(np.unique(y[train][iv])) == 2

        assert not (
            set(groups[train][it])
            & set(groups[train][iv])
        )

    for feature_name, cols in feature_sets.items():

        X = df[cols].apply(
            pd.to_numeric,
            errors="coerce"
        ).replace(
            [np.inf, -np.inf],
            np.nan
        ).to_numpy(float)

        for model_name, (model, grid) in models.items():

            pipeline = Pipeline([
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median",
                        keep_empty_features=True
                    )
                ),
                ("scaler", StandardScaler()),
                ("model", model)
            ])

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=grid,
                scoring=scorer,
                cv=inner_splits,
                n_jobs=1,
                refit=True,
                error_score="raise",
                return_train_score=False
            )

            search.fit(X[train], y[train])

            prob = search.predict_proba(
                X[valid]
            )[:, 1]

            pred = (prob >= 0.5).astype(int)

            selected.append({
                "outer_fold": int(fold),
                "algorithm": model_name,
                "feature_set": feature_name,
                "inner_objective": float(
                    search.best_score_
                ),
                "parameters": json.dumps(
                    search.best_params_
                )
            })

            for params, score in zip(
                search.cv_results_["params"],
                search.cv_results_["mean_test_score"]
            ):
                search_results.append({
                    "outer_fold": int(fold),
                    "algorithm": model_name,
                    "feature_set": feature_name,
                    "parameters": json.dumps(params),
                    "inner_objective": float(score)
                })

            for k, j in enumerate(
                np.flatnonzero(valid)
            ):
                outer.append({
                    "sha256": df.sha256.iloc[j],
                    "source": df.source.iloc[j],
                    "patient_group": groups[j],
                    "fold": int(fold),
                    "algorithm": model_name,
                    "feature_set": feature_name,
                    "label": int(y[j]),
                    "score": float(prob[k]),
                    "decision": int(pred[k]),
                    "v6_decision": int(baseline[j])
                })

    print(f"Outer fold {fold}: COMPLETE", flush=True)

outer = pd.DataFrame(outer)

def evaluate(part):
    yy = part.label.to_numpy(int)
    pp = part.decision.to_numpy(int)
    ss = part.score.to_numpy(float)
    bb = part.v6_decision.to_numpy(int)

    return {
        "images": len(part),
        "accuracy": accuracy_score(yy, pp),
        "balanced_accuracy": balanced_accuracy_score(yy, pp),
        "sensitivity": recall_score(yy, pp),
        "specificity": recall_score(yy, pp, pos_label=0),
        "precision": precision_score(yy, pp, zero_division=0),
        "f1": f1_score(yy, pp, zero_division=0),
        "roc_auc": roc_auc_score(yy, ss),
        "average_precision": average_precision_score(yy, ss),
        "objective": objective(yy, pp),
        "fn": int(((yy == 1) & (pp == 0)).sum()),
        "fp": int(((yy == 0) & (pp == 1)).sum()),
        "rescued_errors": int(
            ((bb != yy) & (pp == yy)).sum()
        ),
        "introduced_errors": int(
            ((bb == yy) & (pp != yy)).sum()
        )
    }

summary = []

for (model, features), part in outer.groupby(
    ["algorithm", "feature_set"]
):
    assert len(part) == len(df)
    assert part.sha256.is_unique

    summary.append({
        "algorithm": model,
        "feature_set": features,
        **evaluate(part)
    })

control = pd.DataFrame({
    "label": y,
    "decision": baseline,
    "score": df.cls_b_score,
    "v6_decision": baseline
})

summary.append({
    "algorithm": "V6_BASELINE",
    "feature_set": "ORIGINAL",
    **evaluate(control)
})

summary = pd.DataFrame(summary).sort_values(
    ["objective", "f1", "balanced_accuracy"],
    ascending=False
)

outer.to_csv(
    OUT / "outer_predictions.csv",
    index=False
)

summary.to_csv(
    OUT / "algorithm_summary.csv",
    index=False
)

pd.DataFrame(selected).to_csv(
    OUT / "selected_fold_configurations.csv",
    index=False
)

pd.DataFrame(search_results).to_csv(
    OUT / "inner_search_results.csv",
    index=False
)

(OUT / "feature_sets.json").write_text(
    json.dumps(feature_sets, indent=2),
    encoding="utf-8"
)

report = {
    "status": "LOGISTIC_CORRECTION_COMPLETED",
    "images": len(df),
    "algorithms": len(models),
    "feature_sets": len(feature_sets),
    "inner_search_configurations": len(search_results),
    "outer_folds": 5,
    "inner_folds": 3,
    "decision_threshold": 0.5,
    "selection_objective": "0.5*balanced_accuracy+0.5*F1",
    "validation_sha256": hashlib.sha256(
        DATA.read_bytes()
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

print("\nTOP 15 RESULTS")

cols = [
    "algorithm",
    "feature_set",
    "accuracy",
    "f1",
    "fn",
    "fp",
    "rescued_errors",
    "introduced_errors",
    "objective"
]

print(
    summary[cols]
    .head(15)
    .round(4)
    .to_string(index=False)
)

print("\nInner search configurations:", len(search_results))
print("Results saved:", OUT)
print("EXPERIMENT COMPLETE")
print("V6 REMAINS UNCHANGED")
