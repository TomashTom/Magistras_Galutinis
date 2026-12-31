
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
from scipy.ndimage import distance_transform_edt

P = Path(str(_V7_ROOT / 'Magistras_Naujas_Nepriklausomas_Tyrimas'))
V7 = P / "Full_Fusion_V7_Experimental"

BASES = [
    P / "results/fusion_v6/final_zone_inference",
    V7 / "results/final_zone_inference",
    V7 / "results/primary108_inference"
]

IND = [
    "YOLO11s_V5_C",
    "YOLO26s_V5_C",
    "YOLOv8s_V5_C",
    "FasterRCNN_V5_A"
]

MIX = [
    "MIX_FAST",
    "MIX_FULL_HYBRID",
    "MIX_FULL_NO_ANATOMY",
    "MIX_FULL_PRE",
    "MIX_FULL_RAW"
]

CLS = [
    "V5_ConvNeXtTiny",
    "V5_EfficientNetV2S"
]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def verified(path, digest):
    p = Path(path)
    assert p.is_file(), p
    assert sha(p) == digest, p
    return p

def read_json(p):
    return json.loads(
        Path(p).read_text(encoding="utf-8-sig")
    )

def load(component, filename):
    frames = [
        pd.read_csv(b / component / filename, low_memory=False)
        for b in BASES
    ]
    assert all(
        list(x.columns) == list(frames[0].columns)
        for x in frames
    )
    return pd.concat(frames, ignore_index=True)

def iou(box, boxes):
    if len(boxes) == 0:
        return np.zeros(0)

    lo = np.maximum(box[:2], boxes[:, :2])
    hi = np.minimum(box[2:], boxes[:, 2:])
    inter = np.maximum(hi-lo, 0).prod(axis=1)

    area1 = np.maximum(box[2:]-box[:2], 0).prod()
    area2 = np.maximum(
        boxes[:, 2:]-boxes[:, :2], 0
    ).prod(axis=1)

    return inter / np.maximum(
        area1 + area2 - inter, 1e-12
    )

def unpack(obj, h, w):
    boxes = np.asarray(
        obj["boxes"], dtype=float
    ).reshape(-1, 4)

    scores = np.asarray(
        obj["scores"], dtype=float
    ).reshape(-1)

    assert len(boxes) == len(scores)
    assert len(boxes) == obj["detection_count"]
    assert np.isfinite(boxes).all()
    assert np.isfinite(scores).all()

    frame = str(obj["coordinate_frame"]).upper()

    # Do not guess unknown coordinate conventions.
    assert "XYXY" in frame, (
        "Unsupported box coordinate frame", frame
    )

    if "NORMALIZED" in frame:
        pass
    elif "PIXEL" in frame:
        boxes = boxes / np.array([w, h, w, h])
    else:
        raise ValueError(
            f"Unsupported coordinate frame: {frame}"
        )

    assert np.all(boxes >= -1e-4)
    assert np.all(boxes <= 1.0001)
    assert np.all(boxes[:, 2:] >= boxes[:, :2])

    return np.clip(boxes, 0, 1), scores

def region(box, h, w):
    x1 = max(0, min(w-1, int(np.floor(box[0]*w))))
    y1 = max(0, min(h-1, int(np.floor(box[1]*h))))
    x2 = max(x1+1, min(w, int(np.ceil(box[2]*w))))
    y2 = max(y1+1, min(h, int(np.ceil(box[3]*h))))

    return np.s_[y1:y2, x1:x2]

def energy_fraction(heat, selection):
    total = float(heat.sum())
    if total <= 0:
        return 0.0
    return float(heat[selection].sum() / total)

def inside(points, box):
    return (
        (points[:, 0] >= box[0])
        & (points[:, 0] <= box[2])
        & (points[:, 1] >= box[1])
        & (points[:, 1] <= box[3])
    )

def main():
    print("="*70)
    print("FULL FUSION V7 - UNIFIED FEATURE GENERATION")
    print("="*70)

    previous = pd.read_csv(
        V7 / "data/valid518_common_core_features.csv"
    )

    meta = [
        "sha256", "label", "source",
        "global_patient_group", "cohort"
    ]

    expected = set(previous.sha256)

    assert len(expected) == 518

    print("\n[1] LOAD ALL PREDICTION REGISTRIES")

    registries = {}

    for component in [
        "classifier", "detector", "anatomy", "gradcam"
    ]:
        df = load(
            component,
            f"{component}_prediction_manifest.csv"
        )

        df = df[df.sha256.isin(expected)].copy()

        if component == "classifier":
            df = df[df.method.eq("MIX_G")]

        assert len(df) == 518, component
        assert df.sha256.is_unique
        assert set(df.sha256) == expected

        registries[component] = df.set_index("sha256")

        print(component, "518/518 PASS")

    individual = load(
        "classifier",
        "individual_classifier_predictions.csv"
    )

    individual = individual[
        individual.sha256.isin(expected)
        & individual.method.eq("MIX_G")
        & individual.model_id.isin(CLS)
    ]

    assert len(individual) == 1036
    assert not individual.duplicated(
        ["sha256", "model_id"]
    ).any()

    probabilities = individual.pivot(
        index="sha256",
        columns="model_id",
        values="probability"
    )

    print("\n[2] GENERATE UNIFIED FEATURES")

    records = []

    for idx, row in enumerate(
        previous[meta].itertuples(index=False), 1
    ):
        digest = row.sha256
        rec = row._asdict()

        # A - Classifier features

        c1, c2 = [
            float(probabilities.loc[digest, m])
            for m in CLS
        ]

        c = (c1+c2)/2

        cm = registries["classifier"].loc[digest]

        assert abs(c-cm.fracture_probability) < 1e-5

        rec.update({
            "cls_V5_ConvNeXtTiny": c1,
            "cls_V5_EfficientNetV2S": c2,
            "cls_g_score": c,
            "cls_g_margin": c-0.68,
            "cls_g_decision": int(c >= 0.68),
            "cls_pair_min": min(c1,c2),
            "cls_pair_max": max(c1,c2),
            "cls_pair_range": abs(c1-c2),
            "cls_pair_std": abs(c1-c2)/2,
            "cls_pair_product": c1*c2,
            "cls_pair_vote_fraction":
                (int(c1>=0.5)+int(c2>=0.5))/2
        })

        # Load verified detector predictions.

        dm = registries["detector"].loc[digest]

        detector = read_json(
            verified(
                dm.prediction_path,
                dm.prediction_sha256
            )
        )

        assert detector["sha256"] == digest

        h, w = detector["image_shape"]

        # B - Detector features

        predictions = {}
        maxima = []

        for model in IND + MIX:
            group = (
                "individual" if model in IND else "fused"
            )

            boxes, scores = unpack(
                detector[group][model], h, w
            )

            predictions[model] = (boxes, scores)

            prefix = f"det_{model}_"

            rec[prefix+"available"] = int(len(boxes)>0)
            rec[prefix+"count"] = len(boxes)
            rec[prefix+"max_score"] = (
                float(scores.max()) if len(scores) else 0.0
            )
            rec[prefix+"top3_mean"] = (
                float(np.sort(scores)[-3:].mean())
                if len(scores) else 0.0
            )

            if model in IND:
                maxima.append(rec[prefix+"max_score"])

        rec.update({
            "det_individual_max_score": max(maxima),
            "det_individual_min_score": min(maxima),
            "det_individual_mean_score": np.mean(maxima),
            "det_individual_score_std": np.std(maxima),
            "det_individual_available_count": sum(
                len(predictions[m][0])>0 for m in IND
            )
        })

        boxes, scores = predictions["MIX_FULL_HYBRID"]

        available = len(boxes)>0

        box = (
            boxes[np.argmax(scores)]
            if available else None
        )

        rec["loc_available"] = int(available)
        rec["loc_detector_score"] = (
            float(scores.max()) if available else 0.0
        )

        support = []

        for model in IND:
            other = predictions[model][0]

            overlap = (
                iou(box, other)
                if available else np.zeros(0)
            )

            best = (
                float(overlap.max())
                if len(overlap) else 0.0
            )

            rec[f"loc_iou_{model}"] = best
            support.append(best)

        rec["loc_consensus"] = np.mean(support)
        rec["loc_consensus50"] = np.mean(
            np.asarray(support)>=0.50
        )
        rec["loc_consensus75"] = np.mean(
            np.asarray(support)>=0.75
        )
        rec["loc_box_area"] = (
            float(np.prod(box[2:]-box[:2]))
            if available else 0.0
        )

        # C - Anatomy features

        am = registries["anatomy"].loc[digest]

        assert detector["anatomy_mask_sha256"] == am.mask_sha256

        with np.load(
            verified(am.mask_path, am.mask_sha256),
            allow_pickle=False
        ) as z:
            masks = z["masks"].astype(bool)
            union = z["union_mask"].astype(bool)

        assert union.shape == (h,w)
        assert masks.shape == (3,h,w)

        rec["anat_available"] = int(union.any())
        rec["anat_union_fraction"] = float(union.mean())

        for k, zone in enumerate(
            ["distal", "proximal", "shaft"]
        ):
            rec[f"anat_{zone}_fraction"] = float(
                masks[k].mean()
            )

        rec["anat_bbox_overlap"] = 0.0
        rec["anat_center_inside"] = 0
        rec["anat_center_distance"] = 0.0
        rec["anat_geometry_available"] = 0

        for zone in ["distal", "proximal", "shaft"]:
            rec[f"anat_bbox_{zone}_overlap"] = 0.0

        if available and union.any():
            r = region(box,h,w)

            center = (box[:2]+box[2:])/2

            x = min(w-1,int(center[0]*w))
            y = min(h-1,int(center[1]*h))

            rec["anat_geometry_available"] = 1
            rec["anat_bbox_overlap"] = float(union[r].mean())
            rec["anat_center_inside"] = int(union[y,x])

            distance = distance_transform_edt(
                ~union,
                sampling=(1/h,1/w)
            )

            rec["anat_center_distance"] = float(
                distance[y,x]
            )

            for k, zone in enumerate(
                ["distal", "proximal", "shaft"]
            ):
                rec[f"anat_bbox_{zone}_overlap"] = float(
                    masks[k][r].mean()
                )

        # D - CAM_A features

        gm = registries["gradcam"].loc[digest]

        points_json = read_json(
            verified(gm.points_path, gm.points_sha256)
        )

        assert points_json["sha256"] == digest
        assert points_json["anatomy_mask_sha256"] == am.mask_sha256

        assert points_json["coordinate_frame"] == (
            "ORIGINAL_IMAGE_NORMALIZED"
        )

        raw_points = points_json["methods"]["CAM_A"]["points"]

        points = np.asarray(
            [[p["x"],p["y"]] for p in raw_points],
            dtype=float
        ).reshape(-1,2)

        assert np.isfinite(points).all()
        assert np.all((points>=0)&(points<=1))

        with np.load(
            verified(gm.heatmap_path, gm.heatmap_sha256),
            allow_pickle=False
        ) as z:
            heat = z["CAM_A"].astype(float)

        assert np.isfinite(heat).all()
        assert heat.min() >= -1e-6

        heat = np.maximum(heat,0)
        hh, hw = heat.shape

        rec["cam_available"] = int(
            len(points)>0 and heat.sum()>0
        )
        rec["cam_point_count"] = len(points)

        hits = (
            inside(points,box)
            if available else np.zeros(len(points))
        )

        for k in [1,3,5]:
            rec[f"cam_top{k}_bbox_support"] = (
                float(hits[:k].mean())
                if len(hits) else 0.0
            )

        rec["cam_bbox_energy"] = (
            energy_fraction(heat,region(box,hh,hw))
            if available else 0.0
        )

        # Resample anatomy by nearest pixel center.

        yy = np.minimum(
            h-1,
            ((np.arange(hh)+0.5)*h/hh).astype(int)
        )

        xx = np.minimum(
            w-1,
            ((np.arange(hw)+0.5)*w/hw).astype(int)
        )

        small_union = union[np.ix_(yy,xx)]

        rec["cam_anatomy_energy"] = energy_fraction(
            heat, small_union
        )

        # E - Cross-component features

        d = rec["loc_detector_score"]

        rec.update({
            "cls_detector_absolute_difference": abs(c-d),
            "cls_detector_min_score": min(c,d),
            "cls_detector_max_score": max(c,d),
            "cls_detector_product": c*d
        })

        records.append(rec)

        if idx % 100 == 0 or idx == 518:
            print(f"IMAGE {idx}/518")

    features = pd.DataFrame(records)

    print("\n[3] VALIDATE GENERATED FEATURES")

    predictors = [
        c for c in features.columns if c not in meta
    ]

    assert len(features)==518
    assert features.sha256.is_unique
    assert np.isfinite(
        features[predictors].to_numpy(dtype=float)
    ).all()

    print("Images:",len(features))
    print("Predictors:",len(predictors))
    print("Missing values:",features[predictors].isna().sum().sum())

    print("\n[4] COMPARE PREVIOUS CORE FEATURES")

    old = previous.set_index("sha256")
    new = features.set_index("sha256").reindex(old.index)

    comparison = []

    for col in predictors:
        if col not in old.columns:
            continue

        delta = abs(
            new[col].astype(float)-old[col].astype(float)
        )

        comparison.append({
            "feature": col,
            "max_absolute_difference": float(delta.max()),
            "mean_absolute_difference": float(delta.mean()),
            "different_images": int((delta>1e-5).sum())
        })

    comparison = pd.DataFrame(comparison)

    print(
        comparison.sort_values(
            "max_absolute_difference",
            ascending=False
        ).head(12).to_string(index=False)
    )

    print("\n[5] SAVE UNIFIED DATASET")

    out = V7 / "data/valid518_unified_features.csv"

    features.to_csv(out,index=False)

    comparison.to_csv(
        V7 / "reports/unified_feature_comparison.csv",
        index=False
    )

    groups = {
        "A_CLASSIFIER": [
            c for c in predictors if c.startswith("cls_")
            and not c.startswith("cls_detector_")
        ],
        "B_DETECTOR": [
            c for c in predictors
            if c.startswith(("det_","loc_","cls_detector_"))
        ],
        "C_ANATOMY": [
            c for c in predictors if c.startswith("anat_")
        ],
        "D_GRADCAM": [
            c for c in predictors if c.startswith("cam_")
        ]
    }

    assert set(sum(groups.values(),[])) == set(predictors)

    report = {
        "status": "V7_UNIFIED_FEATURES_COMPLETE",
        "images": len(features),
        "predictors": len(predictors),
        "feature_groups": groups,
        "feature_table": str(out),
        "feature_table_sha256": sha(out),
        "metadata_columns": meta,
        "ground_truth_geometry_used": False,
        "source_used_as_predictor": False,
        "development_only": True,
        "independent_validation_confirmed": False
    }

    (V7 / "reports/unified_feature_report.json").write_text(
        json.dumps(report,indent=2),
        encoding="utf-8"
    )

    for name, cols in groups.items():
        print(name,len(cols))

    print("\nSaved:",out.name)
    print("="*70)
    print("UNIFIED FEATURE GENERATION COMPLETE")
    print("V6 REMAINS UNCHANGED")
    print("="*70)

if __name__ == "__main__":
    main()
