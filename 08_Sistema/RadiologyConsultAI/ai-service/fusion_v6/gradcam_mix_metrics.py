import numpy as np

from scipy.ndimage import maximum_filter
from sklearn.metrics import average_precision_score

EPS = 1e-12


def xywh_to_xyxy(boxes):

    boxes = np.asarray(
        boxes, dtype=np.float64
    ).reshape(-1, 4)

    result = np.empty_like(boxes)

    result[:, :2] = boxes[:, :2] - boxes[:, 2:] / 2
    result[:, 2:] = boxes[:, :2] + boxes[:, 2:] / 2

    return np.clip(result, 0.0, 1.0)


def coordinate_grid(shape):

    height, width = shape

    y = (np.arange(height) + 0.5) / height
    x = (np.arange(width) + 0.5) / width

    return np.meshgrid(x, y)


def boxes_to_mask(boxes, shape):

    boxes = np.asarray(
        boxes, dtype=np.float64
    ).reshape(-1, 4)

    xx, yy = coordinate_grid(shape)

    mask = np.zeros(shape, dtype=bool)

    for x1, y1, x2, y2 in boxes:

        mask |= (
            (xx >= x1)
            & (xx <= x2)
            & (yy >= y1)
            & (yy <= y2)
        )

    return mask


def point_inside_boxes(point, boxes):

    x, y = point

    boxes = np.asarray(boxes).reshape(-1, 4)

    if not len(boxes):
        return False

    return bool((
        (boxes[:, 0] <= x)
        & (boxes[:, 2] >= x)
        & (boxes[:, 1] <= y)
        & (boxes[:, 3] >= y)
    ).any())


def extract_peaks(
    heatmap,
    k=5,
    minimum_distance=0.05
):

    cam = np.asarray(
        heatmap, dtype=np.float64
    )

    assert cam.ndim == 2
    assert np.isfinite(cam).all()

    if cam.max() <= EPS:
        return []

    height, width = cam.shape

    maximum = maximum_filter(
        cam, size=3, mode="nearest"
    )

    candidates = np.argwhere(
        (cam == maximum) & (cam > EPS)
    )

    scores = cam[
        candidates[:, 0],
        candidates[:, 1]
    ]

    order = np.argsort(
        -scores, kind="stable"
    )

    selected = []

    for index in order:

        py, px = candidates[index]

        x = (px + 0.5) / width
        y = (py + 0.5) / height

        score = float(cam[py, px])

        if any(
            np.hypot(
                x - old["x"],
                y - old["y"]
            ) < minimum_distance
            for old in selected
        ):
            continue

        selected.append({
            "x": float(x),
            "y": float(y),
            "score": score
        })

        if len(selected) == k:
            break

    return selected


def distance_to_boxes(point, boxes):

    if point is None or not len(boxes):
        return float("nan")

    x, y = point

    boxes = np.asarray(boxes).reshape(-1, 4)

    dx = np.maximum(
        np.maximum(
            boxes[:, 0] - x,
            x - boxes[:, 2]
        ),
        0
    )

    dy = np.maximum(
        np.maximum(
            boxes[:, 1] - y,
            y - boxes[:, 3]
        ),
        0
    )

    return float(np.hypot(dx, dy).min())


def distance_to_centers(point, boxes):

    if point is None or not len(boxes):
        return float("nan")

    x, y = point

    boxes = np.asarray(boxes).reshape(-1, 4)

    centers = (
        boxes[:, :2] + boxes[:, 2:]
    ) / 2

    return float(
        np.hypot(
            centers[:, 0] - x,
            centers[:, 1] - y
        ).min()
    )


def evaluate_heatmap(
    heatmap,
    boxes_xyxy,
    anatomy_mask=None,
    minimum_peak_distance=0.05,
    gt_mask=None
):

    cam = np.asarray(
        heatmap, dtype=np.float64
    )

    assert cam.ndim == 2
    assert np.isfinite(cam).all()
    assert cam.min() >= 0

    boxes = np.asarray(
        boxes_xyxy, dtype=np.float64
    ).reshape(-1, 4)

    total_energy = float(cam.sum())

    empty = (
        total_energy <= EPS
        or cam.max() <= EPS
    )

    if gt_mask is None:

        mask = boxes_to_mask(
            boxes, cam.shape
        )

    else:

        mask = np.asarray(
            gt_mask, dtype=bool
        )

        assert mask.shape == cam.shape

    gt_area = float(mask.mean())

    peaks = extract_peaks(
        cam,
        k=5,
        minimum_distance=minimum_peak_distance
    )

    hits = [
        point_inside_boxes(
            (peak["x"], peak["y"]),
            boxes
        )
        for peak in peaks
    ]

    top1 = int(any(hits[:1]))
    top3 = int(any(hits[:3]))
    top5 = int(any(hits[:5]))

    point = (
        (peaks[0]["x"], peaks[0]["y"])
        if peaks else None
    )

    energy_inside = (
        float(cam[mask].sum() / total_energy)
        if not empty else 0.0
    )

    if empty or gt_area <= 0:

        enrichment = 0.0

    else:

        enrichment = energy_inside / gt_area

    if mask.any() and (~mask).any():

        pixel_ap = (
            float(
                average_precision_score(
                    mask.ravel(),
                    cam.ravel()
                )
            )
            if not empty else 0.0
        )

    else:

        pixel_ap = float("nan")

    anatomy_energy = float("nan")
    anatomy_available = False

    if anatomy_mask is not None:

        anatomy = np.asarray(
            anatomy_mask, dtype=bool
        )

        assert anatomy.shape == cam.shape

        anatomy_available = bool(anatomy.any())

        if anatomy_available and not empty:

            anatomy_energy = float(
                cam[anatomy].sum() / total_energy
            )

    return {

        "empty_map": empty,

        "top1_hit": top1,

        "top3_hit": top3,

        "top5_hit": top5,

        "peak_count": len(peaks),

        "peak_x":
            point[0] if point is not None
            else float("nan"),

        "peak_y":
            point[1] if point is not None
            else float("nan"),

        "energy_inside_gt":
            energy_inside,

        "gt_area_fraction":
            gt_area,

        "energy_enrichment":
            enrichment,

        "distance_to_gt":
            distance_to_boxes(point, boxes),

        "distance_to_gt_center":
            distance_to_centers(point, boxes),

        "pixel_ap":
            pixel_ap,

        "anatomy_available":
            anatomy_available,

        "anatomy_energy":
            anatomy_energy,

        "map_mean":
            float(cam.mean()),

        "map_max":
            float(cam.max())
    }

