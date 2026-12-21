import json
import hashlib
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np

from PIL import Image, ImageOps

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

EXP = Path(__file__).resolve().parent
FUSION = EXP / "results/fusion_v6"
QUALITY = FUSION / "unused_zone_annotation_quality"

OUT = FUSION / "unused_zone_duplicate_review"
OUT.mkdir(parents=True, exist_ok=True)

DECISIONS = OUT / "duplicate_review_decisions.json"

print("=" * 80)
print("FUSION V6 - FINAL DUPLICATE PAIR REVIEW")
print("=" * 80)


def sha256_file(path):
    h = hashlib.sha256()

    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)

    return h.hexdigest()


def read_json(path):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


def verify(item):
    path = Path(item["path"])
    assert sha256_file(path) == item["sha256"], path
    return path


report = read_json(
    QUALITY / "annotation_quality_report.json"
)

assert report["status"] == (
    "NEW_ZONE_ANNOTATION_QUALITY_AUDIT_COMPLETE"
)

pairs = pd.read_csv(
    verify(report["suspicious_pairs"])
)

boxes = pd.read_csv(
    verify(report["quality_audit"])
)

lookup = boxes.set_index("sha256")

assert len(pairs) == 2

print("Suspicious pairs:", len(pairs))

decisions = {}

if DECISIONS.exists():
    decisions = read_json(DECISIONS)


def save():
    temp = DECISIONS.with_suffix(".tmp")

    temp.write_text(
        json.dumps(decisions, indent=2),
        encoding="utf-8"
    )

    temp.replace(DECISIONS)


class PairReview:

    def __init__(self):

        self.index = next(
            (
                i for i in range(len(pairs))
                if str(i) not in decisions
            ),
            0
        )

        for key in list(plt.rcParams):
            if key.startswith("keymap."):
                plt.rcParams[key] = []

        self.fig, self.axes = plt.subplots(
            1, 2, figsize=(15, 9)
        )

        self.fig.subplots_adjust(
            top=0.85,
            bottom=0.12,
            wspace=0.04
        )

        self.fig.canvas.manager.set_window_title(
            "Fusion V6 - Duplicate Review"
        )

        self.fig.text(
            0.5,
            0.035,

            "1 - Different images, both valid | "
            "2 - Duplicate, keep LEFT | "
            "3 - Duplicate, keep RIGHT\n"
            "4 - Both uncertain / exclude | "
            "5 - Annotation correction required | "
            "Left/Right - Navigate | Q - Exit",

            ha="center",
            fontsize=11
        )

        self.fig.canvas.mpl_connect(
            "key_press_event",
            self.on_key
        )

        self.render()

    def render(self):

        pair = pairs.iloc[self.index]

        digests = [
            pair.sha256_a,
            pair.sha256_b
        ]

        for i, (ax, digest) in enumerate(
            zip(self.axes, digests)
        ):

            ax.clear()

            row = lookup.loc[digest]

            assert sha256_file(
                row.image_path
            ) == digest

            with Image.open(row.image_path) as source:

                image = np.asarray(
                    ImageOps.autocontrast(
                        source.convert("L")
                    )
                )

            height, width = image.shape

            ax.imshow(image, cmap="gray")

            ax.add_patch(
                Rectangle(
                    (row.x1*width, row.y1*height),
                    (row.x2-row.x1)*width,
                    (row.y2-row.y1)*height,
                    edgecolor="lime",
                    facecolor="none",
                    linewidth=2.5
                )
            )

            side = "LEFT" if i == 0 else "RIGHT"

            ax.set_title(
                f"{side} | {row.manual_zone}\n"
                f"ID: {digest[:12]}",
                fontsize=13
            )

            ax.set_axis_off()

        current = decisions.get(
            str(self.index), {}
        ).get("decision", "NOT REVIEWED")

        self.fig.suptitle(

            f"PAIR {self.index+1}/{len(pairs)}\n"
            f"Same patient: {pair.same_patient} | "
            f"pHash: {pair.phash_distance} | "
            f"dHash: {pair.dhash_distance}\n"
            f"Current decision: {current}",

            fontsize=14
        )

        self.fig.canvas.draw_idle()

    def on_key(self, event):

        options = {
            "1": "DIFFERENT_BOTH_VALID",
            "2": "DUPLICATE_KEEP_LEFT",
            "3": "DUPLICATE_KEEP_RIGHT",
            "4": "EXCLUDE_BOTH",
            "5": "ANNOTATION_CORRECTION_REQUIRED"
        }

        if event.key in options:

            pair = pairs.iloc[self.index]

            decisions[str(self.index)] = {

                "sha256_a": pair.sha256_a,

                "sha256_b": pair.sha256_b,

                "decision": options[event.key],

                "reviewed_at":
                    datetime.now().astimezone().isoformat()
            }

            save()

            print(
                f"Pair {self.index+1}: "
                f"{options[event.key]}",
                flush=True
            )

            remaining = [
                i for i in range(len(pairs))
                if str(i) not in decisions
            ]

            if remaining:
                self.index = remaining[0]

            else:
                print("ALL PAIRS REVIEWED")

            self.render()

        elif event.key == "left":

            self.index = (
                self.index-1
            ) % len(pairs)

            self.render()

        elif event.key == "right":

            self.index = (
                self.index+1
            ) % len(pairs)

            self.render()

        elif event.key in ["q", "escape"]:

            save()
            plt.close(self.fig)


app = PairReview()

plt.show()

save()

print("\nFINAL SUMMARY")

print(json.dumps({

    "status": (
        "DUPLICATE_REVIEW_COMPLETE"
        if len(decisions) == len(pairs)
        else "DUPLICATE_REVIEW_IN_PROGRESS"
    ),

    "total_pairs": len(pairs),

    "reviewed_pairs": len(decisions),

    "decisions": decisions,

    "original_annotations_modified": False,

    "test_images_used": False

}, indent=2))

print("\nRESULTS:", OUT)

