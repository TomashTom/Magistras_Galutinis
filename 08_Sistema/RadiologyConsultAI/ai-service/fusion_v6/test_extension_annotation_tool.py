import sys
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from PIL import Image, ImageEnhance
from PIL.ImageQt import ImageQt

from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import (
    QPixmap,
    QPen,
    QColor,
    QShortcut,
    QKeySequence,
    QPainter
)
from PySide6.QtWidgets import (
    QApplication,
    QMainWindow,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QGridLayout,
    QPushButton,
    QLabel,
    QComboBox,
    QGraphicsView,
    QGraphicsScene,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QSlider,
    QCheckBox,
    QMessageBox,
    QProgressBar,
    QTextEdit,
    QSpinBox
)

EXP = Path(__file__).resolve().parent

TEST = (
    EXP / "results/fusion_v6/final_test_evaluation"
    / "TEST_EXTENSION"
)

REVIEW = TEST / "visual_review"
OUT = TEST / "manual_annotation"

OUT.mkdir(parents=True, exist_ok=True)

STATE = OUT / "annotation_progress.json"

GROUPS = {
    "01_BONEFRACT_POSITIVE": "BoneFract | Positive candidates",
    "02_BONEFRACT_NEGATIVE": "BoneFract | Negative candidates",
    "03_FRACATLAS_NEGATIVE": "FracAtlas | Negative candidates",
    "04_FRACATLAS_POSITIVE_HAND": "FracAtlas | Positive candidates"
}

ZONES = ["Proximal", "Shaft", "Distal"]

ZONE_COLORS = {
    "Proximal": "#00e676",
    "Shaft": "#29b6f6",
    "Distal": "#ffca28",
    "Unassigned": "#ffffff"
}

DECISIONS = [
    "PENDING",
    "No fracture",
    "Proximal",
    "Shaft",
    "Distal",
    "MULTI_ZONE",
    "UNCERTAIN",
    "REJECT"
]


def sha256(path):
    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def read_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def now():
    return datetime.now(timezone.utc).isoformat()


def parse_boxes(value):
    if not value:
        return []

    try:
        data = json.loads(value)

        result = []

        for box in data:
            if isinstance(box, list) and len(box) == 4:
                result.append(
                    [float(v) for v in box]
                )

        return result

    except Exception:
        return []


def default_annotation(row):

    return {
        "review_id": row["review_id"],
        "sha256": row["sha256"],
        "source": row["source"],
        "decision": "PENDING",
        "boxes": [],
        "notes": "",
        "reviewed": False,
        "expert_verified": False,
        "approved_for_test_extension": False,
        "updated_at": ""
    }


def load_candidates():

    groups = {}

    for folder in GROUPS:

        path = REVIEW / folder / "review_decisions.csv"

        if not path.exists():
            raise FileNotFoundError(path)

        frame = read_csv(path)

        assert frame.review_id.is_unique
        assert frame.sha256.is_unique

        groups[folder] = frame.to_dict("records")

    return groups


def load_state():

    if STATE.exists():

        return json.loads(
            STATE.read_text(encoding="utf-8-sig")
        )

    return {
        "schema_version": 1,
        "annotations": {},
        "positions": {}
    }


def atomic_json(path, data):

    temp = path.with_suffix(
        path.suffix + ".tmp"
    )

    temp.write_text(
        json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    temp.replace(path)


class ImageView(QGraphicsView):

    def __init__(self, parent=None):

        super().__init__(parent)

        self.scene_obj = QGraphicsScene(self)
        self.setScene(self.scene_obj)

        self.setRenderHint(
            QPainter.RenderHint.SmoothPixmapTransform
        )

        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )

        self.setBackgroundBrush(
            QColor("#101010")
        )

        self.image_item = None
        self.original_rects = []
        self.manual_rects = []

        self.draw_mode = False

        self.start_point = None
        self.preview_rect = None

        self.image_width = 0
        self.image_height = 0

        self.on_box_created = None

        self.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag
        )

    def set_image(self, image):

        self.scene_obj.clear()

        self.original_rects = []
        self.manual_rects = []
        self.preview_rect = None

        pixmap = QPixmap.fromImage(
            ImageQt(image)
        )

        self.image_item = QGraphicsPixmapItem(pixmap)

        self.scene_obj.addItem(
            self.image_item
        )

        self.image_width = image.width
        self.image_height = image.height

        self.scene_obj.setSceneRect(
            QRectF(
                0, 0,
                image.width,
                image.height
            )
        )

        self.fit_image()

    def update_image(self, image):

        if self.image_item is not None:

            self.image_item.setPixmap(
                QPixmap.fromImage(
                    ImageQt(image)
                )
            )

    def fit_image(self):

        if self.image_item is not None:

            self.fitInView(
                self.image_item,
                Qt.AspectRatioMode.KeepAspectRatio
            )

    def set_draw_mode(self, enabled):

        self.draw_mode = enabled

        self.setDragMode(
            QGraphicsView.DragMode.NoDrag
            if enabled
            else QGraphicsView.DragMode.ScrollHandDrag
        )

    def wheelEvent(self, event):

        factor = (
            1.20
            if event.angleDelta().y() > 0
            else 1 / 1.20
        )

        self.scale(factor, factor)

    def bounded_point(self, position):

        point = self.mapToScene(
            position.toPoint()
        )

        point.setX(
            max(
                0,
                min(self.image_width, point.x())
            )
        )

        point.setY(
            max(
                0,
                min(self.image_height, point.y())
            )
        )

        return point

    def mousePressEvent(self, event):

        if (
            self.draw_mode
            and self.image_item is not None
            and event.button() == Qt.MouseButton.LeftButton
        ):

            self.start_point = self.bounded_point(
                event.position()
            )

            self.preview_rect = QGraphicsRectItem(
                QRectF(
                    self.start_point,
                    self.start_point
                )
            )

            pen = QPen(QColor("#00e676"))
            pen.setWidth(2)
            pen.setCosmetic(True)

            self.preview_rect.setPen(pen)
            self.preview_rect.setZValue(100)

            self.scene_obj.addItem(
                self.preview_rect
            )

            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):

        if self.preview_rect is not None:

            end = self.bounded_point(
                event.position()
            )

            self.preview_rect.setRect(
                QRectF(
                    self.start_point,
                    end
                ).normalized()
            )

            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):

        if self.preview_rect is not None:

            end = self.bounded_point(
                event.position()
            )

            rect = QRectF(
                self.start_point,
                end
            ).normalized()

            self.scene_obj.removeItem(
                self.preview_rect
            )

            self.preview_rect = None
            self.start_point = None

            if (
                rect.width() >= 3
                and rect.height() >= 3
                and self.on_box_created
            ):

                self.on_box_created([
                    rect.left(),
                    rect.top(),
                    rect.right(),
                    rect.bottom()
                ])

            return

        super().mouseReleaseEvent(event)

    def clear_rects(self, items):

        for item in items:

            self.scene_obj.removeItem(item)

        items.clear()

    def add_rect(self, box, color, dashed=False):

        x1, y1, x2, y2 = box

        rect = QGraphicsRectItem(
            QRectF(
                x1,
                y1,
                x2-x1,
                y2-y1
            )
        )

        pen = QPen(QColor(color))
        pen.setWidth(2)
        pen.setCosmetic(True)

        if dashed:

            pen.setStyle(
                Qt.PenStyle.DashLine
            )

        rect.setPen(pen)
        rect.setZValue(10)

        self.scene_obj.addItem(rect)

        return rect

    def show_original(self, boxes):

        self.clear_rects(
            self.original_rects
        )

        for box in boxes:

            rect = self.add_rect(
                box,
                "#ff3030",
                dashed=True
            )

            self.original_rects.append(rect)

    def show_manual(self, boxes):

        self.clear_rects(
            self.manual_rects
        )

        for box in boxes:

            rect = self.add_rect(
                box["xyxy"],
                ZONE_COLORS.get(
                    box["zone"],
                    "#ffffff"
                )
            )

            self.manual_rects.append(rect)


class AnnotationTool(QMainWindow):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "TEST EXTENSION | Humerus Annotation Tool"
        )

        self.resize(1500, 950)

        self.groups = load_candidates()
        self.state = load_state()

        self.group = list(GROUPS)[0]
        self.index = 0

        self.current_row = None
        self.annotation = None

        self.original_image = None
        self.original_boxes = []

        self.loading = False

        self.build_ui()
        self.load_current()

    def build_ui(self):

        central = QWidget()
        self.setCentralWidget(central)

        main = QHBoxLayout(central)

        left = QVBoxLayout()
        right = QVBoxLayout()

        main.addLayout(left, 4)
        main.addLayout(right, 1)

        self.group_selector = QComboBox()

        for key, name in GROUPS.items():

            self.group_selector.addItem(name, key)

        self.group_selector.currentIndexChanged.connect(
            self.change_group
        )

        left.addWidget(self.group_selector)

        self.info = QLabel()
        self.info.setWordWrap(True)

        left.addWidget(self.info)

        self.viewer = ImageView()
        self.viewer.on_box_created = self.add_manual_box

        left.addWidget(self.viewer, 1)

        navigation = QHBoxLayout()

        previous = QPushButton("Previous [Left]")
        previous.clicked.connect(
            lambda: self.navigate(-1)
        )

        following = QPushButton("Next [Right]")
        following.clicked.connect(
            lambda: self.navigate(1)
        )

        self.jump = QSpinBox()
        self.jump.setMinimum(1)
        self.jump.editingFinished.connect(
            self.jump_to
        )

        fit = QPushButton("Fit image")
        fit.clicked.connect(
            self.viewer.fit_image
        )

        navigation.addWidget(previous)
        navigation.addWidget(self.jump)
        navigation.addWidget(following)
        navigation.addWidget(fit)

        left.addLayout(navigation)

        self.progress = QProgressBar()
        left.addWidget(self.progress)

        self.total_progress = QLabel()
        left.addWidget(self.total_progress)

        title = QLabel("ANNOTATION")

        title.setStyleSheet(
            "font-size:20px; font-weight:bold;"
        )

        right.addWidget(title)

        self.status_label = QLabel("PENDING")

        self.status_label.setStyleSheet(
            "font-size:18px; font-weight:bold;"
        )

        right.addWidget(self.status_label)

        decision_layout = QGridLayout()

        options = [
            ("No fracture [0]", "No fracture", "#455a64"),
            ("Proximal [1]", "Proximal", "#137c46"),
            ("Shaft [2]", "Shaft", "#1565c0"),
            ("Distal [3]", "Distal", "#8a6700"),
            ("Uncertain [U]", "UNCERTAIN", "#a05b00"),
            ("Reject [R]", "REJECT", "#a62929")
        ]

        for i, (text, decision, color) in enumerate(options):

            button = QPushButton(text)

            button.setMinimumHeight(44)

            button.setStyleSheet(
                f"background:{color};"
                "color:white;font-weight:bold;"
            )

            button.clicked.connect(
                lambda checked=False, d=decision:
                    self.set_decision(d)
            )

            decision_layout.addWidget(
                button,
                i//2,
                i%2
            )

        right.addLayout(decision_layout)

        right.addWidget(QLabel("Bounding boxes"))

        self.zone_selector = QComboBox()
        self.zone_selector.addItems(ZONES)

        right.addWidget(self.zone_selector)

        self.draw_check = QCheckBox(
            "Draw BBox [B]"
        )

        self.draw_check.toggled.connect(
            self.viewer.set_draw_mode
        )

        right.addWidget(self.draw_check)

        self.show_original_check = QCheckBox(
            "Show original BBox (red)"
        )

        self.show_original_check.setChecked(True)

        self.show_original_check.toggled.connect(
            self.refresh_boxes
        )

        right.addWidget(self.show_original_check)

        copy_box = QPushButton(
            "Copy original BBox into annotation"
        )

        copy_box.clicked.connect(
            self.copy_original_boxes
        )

        right.addWidget(copy_box)

        self.box_selector = QComboBox()
        right.addWidget(self.box_selector)

        assign_zone = QPushButton(
            "Assign selected BBox zone"
        )

        assign_zone.clicked.connect(
            self.assign_box_zone
        )

        right.addWidget(assign_zone)

        remove_box = QPushButton(
            "Delete selected BBox"
        )

        remove_box.clicked.connect(
            self.remove_selected_box
        )

        right.addWidget(remove_box)

        clear = QPushButton("Clear manual BBoxes")
        clear.clicked.connect(self.clear_boxes)

        right.addWidget(clear)

        right.addWidget(QLabel("Brightness"))

        self.brightness = QSlider(
            Qt.Orientation.Horizontal
        )

        self.brightness.setRange(50, 180)
        self.brightness.setValue(100)

        self.brightness.valueChanged.connect(
            self.adjust_image
        )

        right.addWidget(self.brightness)

        right.addWidget(QLabel("Contrast"))

        self.contrast = QSlider(
            Qt.Orientation.Horizontal
        )

        self.contrast.setRange(50, 250)
        self.contrast.setValue(100)

        self.contrast.valueChanged.connect(
            self.adjust_image
        )

        right.addWidget(self.contrast)

        reset = QPushButton("Reset display")
        reset.clicked.connect(self.reset_display)

        right.addWidget(reset)

        right.addWidget(QLabel("Review notes"))

        self.notes = QTextEdit()
        self.notes.setMaximumHeight(100)

        self.notes.textChanged.connect(
            self.save_notes
        )

        right.addWidget(self.notes)

        self.integrity_label = QLabel()
        self.integrity_label.setWordWrap(True)

        right.addWidget(self.integrity_label)

        save_next = QPushButton(
            "Save & Next [Enter]"
        )

        save_next.setMinimumHeight(42)

        save_next.clicked.connect(
            self.save_and_next
        )

        right.addWidget(save_next)

        export = QPushButton(
            "Export annotations"
        )

        export.clicked.connect(
            self.export_annotations
        )

        right.addWidget(export)

        right.addStretch()

        self.shortcuts = []

        bindings = {
            "Left": lambda: self.navigate(-1),
            "Right": lambda: self.navigate(1),
            "0": lambda: self.set_decision("No fracture"),
            "1": lambda: self.set_decision("Proximal"),
            "2": lambda: self.set_decision("Shaft"),
            "3": lambda: self.set_decision("Distal"),
            "U": lambda: self.set_decision("UNCERTAIN"),
            "R": lambda: self.set_decision("REJECT"),
            "B": lambda: self.draw_check.toggle(),
            "Return": self.save_and_next
        }

        for key, action in bindings.items():

            shortcut = QShortcut(
                QKeySequence(key),
                self
            )

            shortcut.activated.connect(
                lambda a=action: self.run_shortcut(a)
            )

            self.shortcuts.append(shortcut)

        self.setStyleSheet("""
            QWidget {
                background: #20242a;
                color: #eeeeee;
                font-size: 13px;
            }

            QPushButton {
                background: #343b44;
                border: 1px solid #59616b;
                border-radius: 5px;
                padding: 8px;
            }

            QPushButton:hover {
                background: #46505c;
            }

            QComboBox, QSpinBox, QTextEdit {
                background: #303740;
                border: 1px solid #59616b;
                padding: 5px;
            }

            QProgressBar {
                border: 1px solid #59616b;
                text-align: center;
            }

            QProgressBar::chunk {
                background: #16834b;
            }
        """)

    def run_shortcut(self, action):

        if isinstance(
            QApplication.focusWidget(),
            (QTextEdit, QSpinBox)
        ):
            return

        action()

    def change_group(self):

        self.save_state()

        self.group = (
            self.group_selector.currentData()
        )

        self.index = int(
            self.state["positions"].get(
                self.group, 0
            )
        )

        self.load_current()

    def load_current(self):

        self.loading = True

        rows = self.groups[self.group]

        self.index = max(
            0,
            min(len(rows)-1, self.index)
        )

        self.current_row = rows[self.index]

        row = self.current_row

        review_id = row["review_id"]

        self.annotation = self.state[
            "annotations"
        ].setdefault(
            review_id,
            default_annotation(row)
        )

        assert (
            self.annotation["sha256"]
            == row["sha256"]
        ), review_id

        self.original_image = None

        self.original_boxes = parse_boxes(
            row.get("original_bbox_json", "")
        )

        self.viewer.scene_obj.clear()
        self.viewer.image_item = None
        self.viewer.original_rects = []
        self.viewer.manual_rects = []
        self.viewer.preview_rect = None

        self.info.setText(
            f"{review_id} | "
            f"{self.index+1}/{len(rows)} | "
            f"{Path(row['image_path']).name}"
        )

        try:

            path = Path(row["image_path"])

            if sha256(path) != row["sha256"]:

                raise ValueError("SHA256 mismatch")

            with Image.open(path) as image:

                self.original_image = (
                    image.convert("RGB")
                )

            self.viewer.set_image(
                self.original_image
            )

            self.integrity_label.setText(
                "SHA256: PASS\n"
                f"Resolution: "
                f"{self.original_image.width} x "
                f"{self.original_image.height}"
            )

        except Exception as exc:

            self.integrity_label.setText(
                f"IMAGE ERROR: {exc}"
            )

        self.brightness.setValue(100)
        self.contrast.setValue(100)

        self.notes.setPlainText(
            self.annotation.get("notes", "")
        )

        self.jump.setMaximum(len(rows))
        self.jump.setValue(self.index+1)

        decision = self.annotation["decision"]

        if decision in ZONES:

            self.zone_selector.setCurrentText(
                decision
            )

        self.loading = False

        self.refresh_boxes()
        self.update_status()
        self.save_state()

    def adjust_image(self):

        if (
            self.loading
            or self.original_image is None
        ):
            return

        image = ImageEnhance.Brightness(
            self.original_image
        ).enhance(
            self.brightness.value()/100
        )

        image = ImageEnhance.Contrast(
            image
        ).enhance(
            self.contrast.value()/100
        )

        self.viewer.update_image(image)

    def reset_display(self):

        self.brightness.setValue(100)
        self.contrast.setValue(100)

        self.viewer.fit_image()

    def refresh_boxes(self):

        if self.annotation is None:
            return

        self.viewer.show_original(

            self.original_boxes

            if self.show_original_check.isChecked()
            else []
        )

        self.viewer.show_manual(
            self.annotation["boxes"]
        )

        selected = self.box_selector.currentIndex()

        self.box_selector.clear()

        for i, box in enumerate(
            self.annotation["boxes"]
        ):

            self.box_selector.addItem(
                f"BBox {i+1} | {box['zone']}"
            )

        if self.box_selector.count():

            self.box_selector.setCurrentIndex(
                max(
                    0,
                    min(
                        selected,
                        self.box_selector.count()-1
                    )
                )
            )

    def add_manual_box(self, coords):

        if self.original_image is None:
            return

        self.annotation["boxes"].append({
            "xyxy": [
                round(float(v), 4)
                for v in coords
            ],
            "zone": self.zone_selector.currentText(),
            "origin": "MANUAL"
        })

        self.annotation["reviewed"] = False

        self.refresh_boxes()
        self.save_state()

    def copy_original_boxes(self):

        if not self.original_boxes:
            return

        if (
            self.current_row.get(
                "original_annotation_status"
            ) != "OK"
        ):

            QMessageBox.warning(
                self,
                "Invalid original annotation",
                "Original annotation has technical issues."
            )

            return

        for box in self.original_boxes:

            candidate = {
                "xyxy": box,
                "zone": "Unassigned",
                "origin": "ORIGINAL_FRACATLAS"
            }

            if not any(
                existing["xyxy"] == box
                for existing in self.annotation["boxes"]
            ):

                self.annotation["boxes"].append(
                    candidate
                )

        self.annotation["reviewed"] = False

        self.refresh_boxes()
        self.save_state()

    def assign_box_zone(self):

        index = self.box_selector.currentIndex()

        if index < 0:
            return

        self.annotation["boxes"][index]["zone"] = (
            self.zone_selector.currentText()
        )

        self.annotation["reviewed"] = False

        self.refresh_boxes()
        self.save_state()

    def remove_selected_box(self):

        index = self.box_selector.currentIndex()

        if index < 0:
            return

        del self.annotation["boxes"][index]

        self.annotation["reviewed"] = False

        self.refresh_boxes()
        self.save_state()

    def clear_boxes(self):

        self.annotation["boxes"] = []
        self.annotation["reviewed"] = False

        self.refresh_boxes()
        self.save_state()

    def set_decision(self, decision):

        if (
            self.original_image is None
            and decision not in [
                "REJECT", "UNCERTAIN"
            ]
        ):

            QMessageBox.warning(
                self,
                "Image error",
                "Unreadable image cannot be accepted."
            )

            return

        if decision in ZONES:

            self.zone_selector.setCurrentText(
                decision
            )

        if (
            decision == "No fracture"
            and self.annotation["boxes"]
        ):

            answer = QMessageBox.question(
                self,
                "Remove bounding boxes?",
                "No fracture requires no fracture BBoxes. "
                "Remove the current manual boxes?"
            )

            if answer != QMessageBox.StandardButton.Yes:
                return

            self.annotation["boxes"] = []

        self.annotation["decision"] = decision
        self.annotation["reviewed"] = False

        self.refresh_boxes()
        self.update_status()
        self.save_state()

    def save_notes(self):

        if (
            self.loading
            or self.annotation is None
        ):
            return

        self.annotation["notes"] = (
            self.notes.toPlainText()
        )

        self.save_state()

    def validate_annotation(self):

        decision = self.annotation["decision"]
        boxes = self.annotation["boxes"]

        if decision == "PENDING":

            return False, "Select a decision."

        if decision in ["REJECT", "UNCERTAIN"]:

            return True, ""

        if self.original_image is None:

            return False, "Image is unreadable."

        if decision == "No fracture":

            if boxes:

                return False, "Negative case must have no BBoxes."

            return True, ""

        if not boxes:

            return False, "Positive case requires at least one BBox."

        if any(
            box["zone"] not in ZONES
            for box in boxes
        ):

            return False, "Assign anatomical zone to every BBox."

        width = self.original_image.width
        height = self.original_image.height

        for box in boxes:

            x1,y1,x2,y2 = box["xyxy"]

            if not (
                0 <= x1 < x2 <= width
                and 0 <= y1 < y2 <= height
            ):

                return False, "Invalid BBox coordinates."

        zones = {
            box["zone"] for box in boxes
        }

        if len(zones) > 1:

            self.annotation["decision"] = (
                "MULTI_ZONE"
            )

        elif decision != next(iter(zones)):

            return False, (
                "Image decision and BBox zone "
                "must match."
            )

        return True, ""

    def save_and_next(self):

        valid, reason = (
            self.validate_annotation()
        )

        if not valid:

            QMessageBox.warning(
                self,
                "Incomplete annotation",
                reason
            )

            return

        self.annotation["reviewed"] = True

        self.annotation["updated_at"] = now()

        self.save_state()
        self.update_status()

        self.navigate(1)

    def navigate(self, direction):

        self.save_state()

        new_index = self.index+direction

        if 0 <= new_index < len(
            self.groups[self.group]
        ):

            self.index = new_index
            self.load_current()

    def jump_to(self):

        if self.loading:
            return

        self.index = self.jump.value()-1

        self.load_current()

    def save_state(self):

        if self.annotation is not None:

            self.annotation["updated_at"] = now()

        self.state["positions"][self.group] = (
            self.index
        )

        atomic_json(
            STATE,
            self.state
        )

    def update_status(self):

        decision = self.annotation["decision"]

        reviewed = self.annotation["reviewed"]

        self.status_label.setText(
            f"{decision} | "
            f"{'REVIEWED' if reviewed else 'DRAFT'}"
        )

        rows = self.groups[self.group]

        done = sum(

            self.state["annotations"]
            .get(
                row["review_id"],
                {}
            )
            .get(
                "reviewed",
                False
            )

            for row in rows
        )

        total = sum(
            len(rows)
            for rows in self.groups.values()
        )

        total_done = sum(
            item.get("reviewed", False)
            for item in self.state[
                "annotations"
            ].values()
        )

        self.progress.setMaximum(
            len(rows)
        )

        self.progress.setValue(done)

        self.progress.setFormat(
            f"Group reviewed: {done}/{len(rows)}"
        )

        self.total_progress.setText(
            f"Total reviewed: {total_done}/{total}"
        )

    def export_annotations(self):

        self.save_state()

        records = []
        all_data = []

        export_labels = OUT / "yolo_labels"
        export_labels.mkdir(exist_ok=True)

        for rows in self.groups.values():

            for row in rows:

                item = self.state[
                    "annotations"
                ].get(
                    row["review_id"]
                )

                if item is None:
                    continue

                record = {
                    **item,
                    "image_path": row["image_path"],
                    "bbox_count": len(
                        item["boxes"]
                    ),
                    "boxes_json": json.dumps(
                        item["boxes"]
                    )
                }

                all_data.append(record)

                csv_record = {
                    k:v
                    for k,v in record.items()
                    if k != "boxes"
                }

                records.append(csv_record)

                label_path = (
                    export_labels
                    / f"{row['sha256']}.txt"
                )

                if label_path.exists():
                    label_path.unlink()

                if not item["reviewed"]:
                    continue

                decision = item["decision"]

                if decision in [
                    "REJECT",
                    "UNCERTAIN",
                    "PENDING"
                ]:
                    continue

                path = Path(row["image_path"])

                if sha256(path) != row["sha256"]:
                    raise ValueError(
                        f"SHA256 mismatch: {path}"
                    )

                with Image.open(path) as image:

                    width,height = image.size

                lines = []

                for box in item["boxes"]:

                    x1,y1,x2,y2 = box["xyxy"]

                    xc = (x1+x2)/2/width
                    yc = (y1+y2)/2/height

                    bw = (x2-x1)/width
                    bh = (y2-y1)/height

                    # Single-class fracture detection.

                    lines.append(
                        f"0 {xc:.8f} {yc:.8f} "
                        f"{bw:.8f} {bh:.8f}"
                    )

                label_path.write_text(
                    "\n".join(lines),
                    encoding="utf-8"
                )

        pd.DataFrame(records).to_csv(
            OUT / "manual_annotations.csv",
            index=False,
            encoding="utf-8-sig"
        )

        atomic_json(
            OUT / "manual_annotations.json",
            all_data
        )

        QMessageBox.information(
            self,
            "Export complete",
            f"Exported records: {len(records)}\n\n"
            f"{OUT}\n\n"
            "Annotations remain preliminary."
        )

    def closeEvent(self, event):

        self.save_state()

        event.accept()


if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = AnnotationTool()

    window.showMaximized()

    sys.exit(app.exec())

