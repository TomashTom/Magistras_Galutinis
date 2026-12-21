from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


ZONES = ("Distal", "Proximal", "Shaft")

ZONE_COLORS = {
    "Distal": (70, 180, 255),
    "Proximal": (255, 170, 50),
    "Shaft": (70, 220, 100),
}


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


def draw_bbox(image, result):

    output = image.copy()

    box = result.get("bbox")

    if box is None:
        return output

    height, width = output.shape[:2]

    x1, y1, x2, y2 = box

    x1 = int(np.clip(x1 * width, 0, width - 1))
    x2 = int(np.clip(x2 * width, 0, width - 1))
    y1 = int(np.clip(y1 * height, 0, height - 1))
    y2 = int(np.clip(y2 * height, 0, height - 1))

    confirmed = bool(result["fractureDetected"])

    color = (
        (255, 60, 60)
        if confirmed
        else (255, 190, 40)
    )

    thickness = max(2, round(min(width, height) / 180))

    cv2.rectangle(
        output,
        (x1, y1),
        (x2, y2),
        color,
        thickness
    )

    return output


def draw_anatomy(image, masks):

    output = image.copy()

    height, width = image.shape[:2]

    for index, zone in enumerate(ZONES):

        mask = resize_array(
            masks[index],
            width,
            height,
            nearest=True
        ) > 0.5

        color = np.asarray(
            ZONE_COLORS[zone],
            dtype=np.float32
        )

        output[mask] = (
            output[mask].astype(np.float32) * 0.65
            + color * 0.35
        ).astype(np.uint8)

        contours, _ = cv2.findContours(
            mask.astype(np.uint8),
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        cv2.drawContours(
            output,
            contours,
            -1,
            ZONE_COLORS[zone],
            2
        )

    return output


def draw_gradcam(image, heatmap):

    height, width = image.shape[:2]

    heatmap = resize_array(
        heatmap,
        width,
        height
    )

    heatmap = np.nan_to_num(heatmap)

    heatmap = np.clip(heatmap, 0, 1)

    colored = cv2.applyColorMap(
        (heatmap * 255).astype(np.uint8),
        cv2.COLORMAP_JET
    )

    colored = cv2.cvtColor(
        colored,
        cv2.COLOR_BGR2RGB
    )

    alpha = heatmap[..., None] * 0.55

    return (
        image.astype(np.float32) * (1 - alpha)
        + colored.astype(np.float32) * alpha
    ).clip(0, 255).astype(np.uint8)


def draw_points(image, points):

    output = image.copy()

    height, width = output.shape[:2]

    radius = max(3, round(min(width, height) / 100))

    for index, point in enumerate(points):

        x = int(np.clip(point["x"] * width, 0, width - 1))
        y = int(np.clip(point["y"] * height, 0, height - 1))

        cv2.circle(
            output,
            (x, y),
            radius,
            (255, 255, 255),
            -1
        )

        cv2.circle(
            output,
            (x, y),
            radius,
            (20, 20, 20),
            1
        )

        cv2.putText(
            output,
            str(index + 1),
            (x + radius, y - radius),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return output


def save_image(image, path):

    Image.fromarray(image).save(path)

    return Path(path)


def generate_visualizations(image_path, result, output_dir):

    output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(image_path) as source:
        image = np.array(
            ImageOps.exif_transpose(source).convert("RGB")
        )

    arrays = result["arrays"]

    masks = arrays["anatomy_masks"]
    heatmap = arrays["gradcam_heatmap"]

    points = result.get("gradcam_points", [])

    paths = {}

    combined = image.copy()

    if result.get("gradcam_available"):

        cam_image = draw_gradcam(image, heatmap)

        paths["gradCamPath"] = save_image(
            draw_points(cam_image, points),
            output_dir / "gradcam.png"
        )

        combined = cam_image.copy()

    if result.get("anatomy_available"):

        paths["anatomyMaskPath"] = save_image(
            draw_anatomy(image, masks),
            output_dir / "anatomy_zones.png"
        )

        combined = draw_anatomy(combined, masks)

    if result.get("localization_available"):

        paths["boundingBoxPath"] = save_image(
            draw_bbox(image, result),
            output_dir / "fracture_bbox.png"
        )

        combined = draw_bbox(combined, result)

    if result.get("gradcam_available"):
        combined = draw_points(combined, points)

    paths["combinedResultPath"] = save_image(
        combined,
        output_dir / "combined_result.png"
    )

    return paths

