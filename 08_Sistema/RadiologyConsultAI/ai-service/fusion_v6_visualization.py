from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


ZONES = ("Distal", "Proximal", "Shaft")

ZONE_COLORS = {
    "Distal": (75, 210, 165),
    "Proximal": (75, 185, 245),
    "Shaft": (245, 210, 95),
}

MIN_DISPLAY_SIZE = 1400

ANATOMY_ALPHA = 0.34
COMBINED_ANATOMY_ALPHA = 0.11

CAM_ALPHA = 0.55
COMBINED_CAM_ALPHA = 0.40


def resize_array(array, width, height, nearest=False):

    interpolation = (
        cv2.INTER_NEAREST
        if nearest
        else cv2.INTER_LINEAR
    )

    return cv2.resize(
        np.asarray(array, dtype=np.float32),
        (width, height),
        interpolation=interpolation
    )


def prepare_display_image(image):

    height, width = image.shape[:2]

    scale = max(
        1.0,
        MIN_DISPLAY_SIZE / min(width, height)
    )

    # Avoid excessive enlargement.
    scale = min(scale, 4.0)

    if scale <= 1.0:
        return image.copy()

    return cv2.resize(
        image,
        (
            round(width * scale),
            round(height * scale)
        ),
        interpolation=cv2.INTER_CUBIC
    )


def draw_bbox(image, result):

    output = image.copy()

    box = result.get("bbox")

    if box is None:
        return output

    height, width = output.shape[:2]
    size = min(width, height)

    x1, y1, x2, y2 = box

    x1 = int(np.clip(x1 * width, 0, width - 1))
    x2 = int(np.clip(x2 * width, 0, width - 1))
    y1 = int(np.clip(y1 * height, 0, height - 1))
    y2 = int(np.clip(y2 * height, 0, height - 1))

    if x2 <= x1 or y2 <= y1:
        return output

    confirmed = bool(result["fractureDetected"])

    # RGB display colors.
    # Green: positive V6 classification.
    # Orange: localization candidate with negative classification.
    color = (
        (34, 197, 94)
        if confirmed
        else (251, 146, 60)
    )

    thickness = max(2, round(size / 500))

    def solid_rectangle(canvas, stroke, line_width):
        cv2.rectangle(
            canvas,
            (x1, y1),
            (x2, y2),
            stroke,
            line_width,
            cv2.LINE_AA
        )

    def dashed_rectangle(canvas, stroke, line_width):

        dash = max(16, round(size * (16 / 600)))
        gap = max(14, round(size * (14 / 600)))

        def dashed_line(start, end):

            sx, sy = start
            ex, ey = end

            dx = ex - sx
            dy = ey - sy

            length = float(np.hypot(dx, dy))

            if length <= 0:
                return

            for offset in range(0, int(np.ceil(length)), dash + gap):

                a = offset / length
                b = min(offset + dash, length) / length

                p1 = (
                    round(sx + dx * a),
                    round(sy + dy * a)
                )

                p2 = (
                    round(sx + dx * b),
                    round(sy + dy * b)
                )

                cv2.line(
                    canvas,
                    p1,
                    p2,
                    stroke,
                    line_width,
                    cv2.LINE_AA
                )

        dashed_line((x1, y1), (x2, y1))
        dashed_line((x2, y1), (x2, y2))
        dashed_line((x2, y2), (x1, y2))
        dashed_line((x1, y2), (x1, y1))

    draw_outline = (
        solid_rectangle
        if confirmed
        else dashed_rectangle
    )

    shadow = output.copy()

    draw_outline(
        shadow,
        (15, 15, 20),
        thickness + 2
    )

    output = cv2.addWeighted(
        output, 0.65,
        shadow, 0.35,
        0
    )

    draw_outline(
        output,
        color,
        thickness
    )

    return output


def draw_anatomy_previous(image, masks, alpha=ANATOMY_ALPHA):

    output = image.copy()

    height, width = image.shape[:2]

    thickness = max(
        1,
        round(min(width, height) / 500)
    )

    for index, zone in enumerate(ZONES):

        # Original model masks are never modified.
        source_mask = (
            np.asarray(masks[index]) > 0.5
        ).astype(np.float32)

        # Linear interpolation is used only for display.
        soft_mask = resize_array(
            source_mask,
            width,
            height,
            nearest=False
        )

        # Display-only contour smoothing.
        sigma = max(0.8, min(width, height) * 0.002)

        soft_mask = cv2.GaussianBlur(
            soft_mask,
            (0, 0),
            sigmaX=sigma,
            sigmaY=sigma
        )

        soft_mask = np.clip(soft_mask, 0, 1)

        color = np.asarray(
            ZONE_COLORS[zone],
            dtype=np.float32
        )

        opacity = soft_mask[..., None] * alpha

        output = (
            output.astype(np.float32) * (1 - opacity)
            + color * opacity
        ).clip(0, 255).astype(np.uint8)

        display_mask = (
            soft_mask >= 0.5
        ).astype(np.uint8)

        contours, _ = cv2.findContours(
            display_mask,
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_NONE
        )

        for contour in contours:

            if len(contour) < 3:
                continue

            # Minimal display-only contour simplification.
            # Maximum deviation is below one display pixel.
            contour = cv2.approxPolyDP(
                contour,
                epsilon=0.75,
                closed=True
            )

            cv2.polylines(
                output,
                [contour],
                True,
                ZONE_COLORS[zone],
                thickness,
                cv2.LINE_AA
            )

    return output



def draw_anatomy_raw(image, masks):

    output = image.copy()
    height, width = image.shape[:2]

    for index, zone in enumerate(ZONES):

        mask = resize_array(
            masks[index], width, height, nearest=True
        ) > 0.5

        color = np.asarray(
            ZONE_COLORS[zone], dtype=np.float32
        )

        output[mask] = (
            output[mask].astype(np.float32) * 0.80
            + color * 0.20
        ).astype(np.uint8)

        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_LIST,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            output, contours, -1,
            ZONE_COLORS[zone], 2, cv2.LINE_AA
        )

    return output




def draw_anatomy(image, masks, alpha=ANATOMY_ALPHA):

    from scipy.ndimage import distance_transform_edt

    height, width = image.shape[:2]
    size = min(width, height)

    sigma = max(1.0, size * 0.006)

    # Maximum display-only gap correction radius.
    radius = max(1, round(size * 0.004))

    original_masks = []
    smooth_masks = []

    for index in range(len(ZONES)):

        source = (
            np.asarray(masks[index]) > 0.5
        ).astype(np.float32)

        original = resize_array(
            source,
            width,
            height,
            nearest=True
        ) > 0.5

        soft = resize_array(
            source,
            width,
            height
        )

        soft = cv2.GaussianBlur(
            soft,
            (0, 0),
            sigmaX=sigma
        )

        original_masks.append(original)
        smooth_masks.append(soft)

    original_masks = np.stack(original_masks)
    smooth_masks = np.stack(smooth_masks)

    original_union = np.any(
        original_masks,
        axis=0
    )

    if not original_union.any():
        return image.copy()

    # Smooth the outer display boundary.
    union_soft = cv2.GaussianBlur(
        original_union.astype(np.float32),
        (0, 0),
        sigmaX=sigma
    )

    smooth_union = union_soft >= 0.5

    # Close only narrow gaps in the display mask.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (radius * 2 + 1, radius * 2 + 1)
    )

    closed_union = cv2.morphologyEx(
        smooth_union.astype(np.uint8),
        cv2.MORPH_CLOSE,
        kernel
    ).astype(bool)

    # Limit additions to pixels near original support.
    distance_to_original = distance_transform_edt(
        ~original_union
    )

    display_union = (
        closed_union
        & (distance_to_original <= radius)
    )

    # Assign every display pixel to one anatomical zone.
    scores = []

    for index in range(len(ZONES)):

        if not original_masks[index].any():

            scores.append(
                np.full(
                    (height, width),
                    -1e9,
                    dtype=np.float32
                )
            )

            continue

        distance = distance_transform_edt(
            ~original_masks[index]
        )

        score = (
            smooth_masks[index]
            - distance / max(radius * 4, 1)
        )

        scores.append(score)

    winners = np.argmax(
        np.stack(scores),
        axis=0
    )

    labels = np.where(
        display_union,
        winners + 1,
        0
    ).astype(np.uint8)

    # Smooth anti-aliased color layers.
    weights = []

    edge_sigma = max(0.7, size * 0.0008)

    for index in range(len(ZONES)):

        mask = (
            labels == index + 1
        ).astype(np.float32)

        weight = cv2.GaussianBlur(
            mask,
            (0, 0),
            sigmaX=edge_sigma
        )

        weights.append(weight)

    weights = np.stack(weights)

    total = weights.sum(axis=0)

    normalized = weights / np.maximum(
        total,
        1e-8
    )

    color_layer = np.zeros(
        (height, width, 3),
        dtype=np.float32
    )

    for index, zone in enumerate(ZONES):

        color = np.asarray(
            ZONE_COLORS[zone],
            dtype=np.float32
        )

        color_layer += (
            normalized[index, ..., None]
            * color
        )

    opacity = (
        np.clip(total, 0, 1)
        * alpha
    )[..., None]

    output = (
        image.astype(np.float32) * (1 - opacity)
        + color_layer * opacity
    )

    # Subtle outer outline, without double zone borders.
    edge = cv2.morphologyEx(
        display_union.astype(np.uint8),
        cv2.MORPH_GRADIENT,
        np.ones((3, 3), dtype=np.uint8)
    ).astype(np.float32)

    edge = cv2.GaussianBlur(
        edge,
        (0, 0),
        sigmaX=0.65
    )

    edge_alpha = (
        np.clip(edge, 0, 1) * 0.40
    )[..., None]

    output = (
        output * (1 - edge_alpha)
        + color_layer * edge_alpha
    )

    return output.clip(0, 255).astype(np.uint8)


def draw_gradcam(image, heatmap, alpha=CAM_ALPHA):

    height, width = image.shape[:2]

    heatmap = resize_array(
        heatmap,
        width,
        height
    )

    heatmap = np.nan_to_num(
        heatmap,
        nan=0.0,
        posinf=1.0,
        neginf=0.0
    )

    heatmap = np.clip(heatmap, 0, 1)

    # Display-only suppression of weak activation.
    strength = np.clip(
        (heatmap - 0.15) / 0.85,
        0,
        1
    )

    strength = strength ** 1.15

    # Sequential warm palette:
    # weak -> amber
    # medium -> orange
    # strong -> red

    stops = np.array(
        [0.0, 0.35, 0.65, 1.0],
        dtype=np.float32
    )

    colors = np.array([
        [255, 195, 75],
        [255, 145, 35],
        [255, 75, 35],
        [235, 25, 45],
    ], dtype=np.float32)

    colored = np.stack([
        np.interp(
            strength,
            stops,
            colors[:, channel]
        )
        for channel in range(3)
    ], axis=-1).astype(np.float32)

    opacity = (
        strength[..., None] * alpha
    )

    output = (
        image.astype(np.float32) * (1 - opacity)
        + colored * opacity
    )

    return output.clip(0, 255).astype(np.uint8)


def draw_points(image, points):

    output = image.copy()

    height, width = output.shape[:2]
    size = min(width, height)

    radius = max(3, round(size * 0.0045))

    font = cv2.FONT_HERSHEY_SIMPLEX

    font_scale = max(
        0.69,
        size / 1280
    )

    font_thickness = max(
        1,
        round(size / 1100)
    )

    for index, point in enumerate(points):

        x = int(np.clip(
            point["x"] * width,
            0,
            width - 1
        ))

        y = int(np.clip(
            point["y"] * height,
            0,
            height - 1
        ))

        cv2.circle(
            output,
            (x, y),
            radius + 2,
            (20, 20, 25),
            -1,
            cv2.LINE_AA
        )

        cv2.circle(
            output,
            (x, y),
            radius,
            (255, 255, 255),
            -1,
            cv2.LINE_AA
        )

        label = str(index + 1)

        (tw, th), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            font_thickness
        )

        tx = x + radius + 5
        ty = y - radius - 4

        tx = int(np.clip(
            tx, 2, max(2, width - tw - 3)
        ))

        ty = int(np.clip(
            ty, th + 2, max(th + 2, height - baseline - 3)
        ))

        cv2.putText(
            output,
            label,
            (tx, ty),
            font,
            font_scale,
            (15, 15, 20),
            font_thickness + 3,
            cv2.LINE_AA
        )

        cv2.putText(
            output,
            label,
            (tx, ty),
            font,
            font_scale,
            (255, 255, 255),
            font_thickness,
            cv2.LINE_AA
        )

    return output


def save_image(image, path):

    Image.fromarray(image).save(
        path,
        format="PNG"
    )

    return Path(path)


def generate_visualizations(image_path, result, output_dir):

    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with Image.open(image_path) as source:

        image = np.array(
            ImageOps.exif_transpose(source).convert("RGB")
        )

    image = prepare_display_image(image)

    arrays = result.get("arrays") or {}

    masks = arrays.get("anatomy_masks")

    heatmap = arrays.get("gradcam_heatmap")

    points = result.get("gradcam_points") or []

    cam_available = (
        bool(result.get("gradcam_available"))
        and heatmap is not None
    )

    anatomy_available = (
        bool(result.get("anatomy_available"))
        and masks is not None
    )

    paths = {}

    combined = image.copy()

    if cam_available:

        cam_image = draw_gradcam(
            image,
            heatmap,
            CAM_ALPHA
        )

        paths["gradCamPath"] = save_image(
            draw_points(cam_image, points),
            output_dir / "gradcam.png"
        )

        combined = draw_gradcam(
            combined,
            heatmap,
            COMBINED_CAM_ALPHA
        )

    if anatomy_available:

        save_image(
            draw_anatomy_raw(image, masks),
            output_dir / "anatomy_zones_raw.png"
        )


        paths["anatomyMaskPath"] = save_image(
            draw_anatomy(image, masks),
            output_dir / "anatomy_zones.png"
        )

        combined = draw_anatomy(
            combined,
            masks,
            COMBINED_ANATOMY_ALPHA
        )

    if result.get("localization_available"):

        paths["boundingBoxPath"] = save_image(
            draw_bbox(image, result),
            output_dir / "fracture_bbox.png"
        )

        combined = draw_bbox(combined, result)

    if cam_available:

        combined = draw_points(
            combined,
            points
        )

    paths["combinedResultPath"] = save_image(
        combined,
        output_dir / "combined_result.png"
    )

    return paths
