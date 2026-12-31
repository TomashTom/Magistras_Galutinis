"""Feature calculations extracted from the original frozen V7 research code."""
import numpy as np
from scipy.ndimage import distance_transform_edt

SOURCE_SCRIPT_SHA256 = "8d4ab788aa665f0253cdeeeb19aea0e19ebe940c3e9e5c3c7a3932e42019e96c"

IND = ['YOLO11s_V5_C', 'YOLO26s_V5_C', 'YOLOv8s_V5_C', 'FasterRCNN_V5_A']
MIX = ['MIX_FAST', 'MIX_FULL_HYBRID', 'MIX_FULL_NO_ANATOMY', 'MIX_FULL_PRE', 'MIX_FULL_RAW']
CLS = ['V5_ConvNeXtTiny', 'V5_EfficientNetV2S']

def iou(box, boxes):
    if len(boxes) == 0:
        return np.zeros(0)
    lo = np.maximum(box[:2], boxes[:, :2])
    hi = np.minimum(box[2:], boxes[:, 2:])
    inter = np.maximum(hi - lo, 0).prod(axis=1)
    area1 = np.maximum(box[2:] - box[:2], 0).prod()
    area2 = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(axis=1)
    return inter / np.maximum(area1 + area2 - inter, 1e-12)

def unpack(obj, h, w):
    boxes = np.asarray(obj['boxes'], dtype=float).reshape(-1, 4)
    scores = np.asarray(obj['scores'], dtype=float).reshape(-1)
    assert len(boxes) == len(scores)
    assert len(boxes) == obj['detection_count']
    assert np.isfinite(boxes).all()
    assert np.isfinite(scores).all()
    frame = str(obj['coordinate_frame']).upper()
    assert 'XYXY' in frame, ('Unsupported box coordinate frame', frame)
    if 'NORMALIZED' in frame:
        pass
    elif 'PIXEL' in frame:
        boxes = boxes / np.array([w, h, w, h])
    else:
        raise ValueError(f'Unsupported coordinate frame: {frame}')
    assert np.all(boxes >= -0.0001)
    assert np.all(boxes <= 1.0001)
    assert np.all(boxes[:, 2:] >= boxes[:, :2])
    return (np.clip(boxes, 0, 1), scores)

def region(box, h, w):
    x1 = max(0, min(w - 1, int(np.floor(box[0] * w))))
    y1 = max(0, min(h - 1, int(np.floor(box[1] * h))))
    x2 = max(x1 + 1, min(w, int(np.ceil(box[2] * w))))
    y2 = max(y1 + 1, min(h, int(np.ceil(box[3] * h))))
    return np.s_[y1:y2, x1:x2]

def energy_fraction(heat, selection):
    total = float(heat.sum())
    if total <= 0:
        return 0.0
    return float(heat[selection].sum() / total)

def inside(points, box):
    return (points[:, 0] >= box[0]) & (points[:, 0] <= box[2]) & (points[:, 1] >= box[1]) & (points[:, 1] <= box[3])

def build_features(c1, c2, detector, masks, union, raw_points, heat):
    rec = {}
    c1 = float(c1)
    c2 = float(c2)
    masks = np.asarray(masks, dtype=bool)
    union = np.asarray(union, dtype=bool)
    heat = np.asarray(heat, dtype=float)

    if not np.array_equal(masks.any(axis=0), union):
        raise ValueError("Anatomy union mismatch")

    c = (c1 + c2) / 2
    rec.update({'cls_V5_ConvNeXtTiny': c1, 'cls_V5_EfficientNetV2S': c2, 'cls_g_score': c, 'cls_g_margin': c - 0.68, 'cls_g_decision': int(c >= 0.68), 'cls_pair_min': min(c1, c2), 'cls_pair_max': max(c1, c2), 'cls_pair_range': abs(c1 - c2), 'cls_pair_std': abs(c1 - c2) / 2, 'cls_pair_product': c1 * c2, 'cls_pair_vote_fraction': (int(c1 >= 0.5) + int(c2 >= 0.5)) / 2})
    h, w = detector['image_shape']
    predictions = {}
    maxima = []
    for model in IND + MIX:
        group = 'individual' if model in IND else 'fused'
        boxes, scores = unpack(detector[group][model], h, w)
        predictions[model] = (boxes, scores)
        prefix = f'det_{model}_'
        rec[prefix + 'available'] = int(len(boxes) > 0)
        rec[prefix + 'count'] = len(boxes)
        rec[prefix + 'max_score'] = float(scores.max()) if len(scores) else 0.0
        rec[prefix + 'top3_mean'] = float(np.sort(scores)[-3:].mean()) if len(scores) else 0.0
        if model in IND:
            maxima.append(rec[prefix + 'max_score'])
    rec.update({'det_individual_max_score': max(maxima), 'det_individual_min_score': min(maxima), 'det_individual_mean_score': np.mean(maxima), 'det_individual_score_std': np.std(maxima), 'det_individual_available_count': sum((len(predictions[m][0]) > 0 for m in IND))})
    boxes, scores = predictions['MIX_FULL_HYBRID']
    available = len(boxes) > 0
    box = boxes[np.argmax(scores)] if available else None
    rec['loc_available'] = int(available)
    rec['loc_detector_score'] = float(scores.max()) if available else 0.0
    support = []
    for model in IND:
        other = predictions[model][0]
        overlap = iou(box, other) if available else np.zeros(0)
        best = float(overlap.max()) if len(overlap) else 0.0
        rec[f'loc_iou_{model}'] = best
        support.append(best)
    rec['loc_consensus'] = np.mean(support)
    rec['loc_consensus50'] = np.mean(np.asarray(support) >= 0.5)
    rec['loc_consensus75'] = np.mean(np.asarray(support) >= 0.75)
    rec['loc_box_area'] = float(np.prod(box[2:] - box[:2])) if available else 0.0
    assert union.shape == (h, w)
    assert masks.shape == (3, h, w)
    rec['anat_available'] = int(union.any())
    rec['anat_union_fraction'] = float(union.mean())
    for k, zone in enumerate(['distal', 'proximal', 'shaft']):
        rec[f'anat_{zone}_fraction'] = float(masks[k].mean())
    rec['anat_bbox_overlap'] = 0.0
    rec['anat_center_inside'] = 0
    rec['anat_center_distance'] = 0.0
    rec['anat_geometry_available'] = 0
    for zone in ['distal', 'proximal', 'shaft']:
        rec[f'anat_bbox_{zone}_overlap'] = 0.0
    if available and union.any():
        r = region(box, h, w)
        center = (box[:2] + box[2:]) / 2
        x = min(w - 1, int(center[0] * w))
        y = min(h - 1, int(center[1] * h))
        rec['anat_geometry_available'] = 1
        rec['anat_bbox_overlap'] = float(union[r].mean())
        rec['anat_center_inside'] = int(union[y, x])
        distance = distance_transform_edt(~union, sampling=(1 / h, 1 / w))
        rec['anat_center_distance'] = float(distance[y, x])
        for k, zone in enumerate(['distal', 'proximal', 'shaft']):
            rec[f'anat_bbox_{zone}_overlap'] = float(masks[k][r].mean())
    points = np.asarray([[p['x'], p['y']] for p in raw_points], dtype=float).reshape(-1, 2)
    assert np.isfinite(points).all()
    assert np.all((points >= 0) & (points <= 1))
    assert np.isfinite(heat).all()
    assert heat.min() >= -1e-06
    heat = np.maximum(heat, 0)
    hh, hw = heat.shape
    rec['cam_available'] = int(len(points) > 0 and heat.sum() > 0)
    rec['cam_point_count'] = len(points)
    hits = inside(points, box) if available else np.zeros(len(points))
    for k in [1, 3, 5]:
        rec[f'cam_top{k}_bbox_support'] = float(hits[:k].mean()) if len(hits) else 0.0
    rec['cam_bbox_energy'] = energy_fraction(heat, region(box, hh, hw)) if available else 0.0
    yy = np.minimum(h - 1, ((np.arange(hh) + 0.5) * h / hh).astype(int))
    xx = np.minimum(w - 1, ((np.arange(hw) + 0.5) * w / hw).astype(int))
    small_union = union[np.ix_(yy, xx)]
    rec['cam_anatomy_energy'] = energy_fraction(heat, small_union)
    d = rec['loc_detector_score']
    rec.update({'cls_detector_absolute_difference': abs(c - d), 'cls_detector_min_score': min(c, d), 'cls_detector_max_score': max(c, d), 'cls_detector_product': c * d})
    return rec
