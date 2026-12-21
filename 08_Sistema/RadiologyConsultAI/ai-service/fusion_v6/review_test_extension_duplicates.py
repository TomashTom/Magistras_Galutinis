import os
import sys
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd

from PySide6.QtCore import Qt
from PySide6.QtGui import (
    QPixmap, QImageReader, QShortcut, QKeySequence
)
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton,
    QVBoxLayout, QHBoxLayout, QGraphicsView,
    QGraphicsScene, QMessageBox, QCheckBox
)

ROOT = (
    Path(__file__).resolve().parent
    / "results/fusion_v6/final_test_evaluation"
    / "TEST_EXTENSION/visual_duplicate_final_audit"
)

INPUT = ROOT / "suspected_duplicate_pairs.csv"
OUTPUT = ROOT / "manual_duplicate_decisions.csv"

DECISIONS = {
    "1": "DUPLICATE",
    "2": "DIFFERENT",
    "3": "UNCERTAIN"
}


class ImageViewer(QGraphicsView):

    def __init__(self):
        super().__init__()

        self.scene_object = QGraphicsScene(self)
        self.setScene(self.scene_object)

        self.setDragMode(
            QGraphicsView.DragMode.ScrollHandDrag
        )

        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )

        self.setStyleSheet(
            "background: #151515; border: 1px solid #444;"
        )

        self.item = None
        self.zoomed = False

    def load_image(self, path, mirror=False):

        self.scene_object.clear()
        self.item = None

        reader = QImageReader(str(path))
        reader.setAutoTransform(True)

        image = reader.read()

        if image.isNull():
            self.scene_object.addText(
                "IMAGE LOADING ERROR"
            )
            return

        if mirror:
            image = image.mirrored(True, False)

        self.item = self.scene_object.addPixmap(
            QPixmap.fromImage(image)
        )

        self.scene_object.setSceneRect(
            self.item.boundingRect()
        )

        self.reset_view()

    def reset_view(self):

        self.zoomed = False
        self.resetTransform()

        if self.item is not None:

            self.fitInView(
                self.item,
                Qt.AspectRatioMode.KeepAspectRatio
            )

    def wheelEvent(self, event):

        factor = (
            1.2 if event.angleDelta().y() > 0 else 1 / 1.2
        )

        self.scale(factor, factor)
        self.zoomed = True
        event.accept()

    def resizeEvent(self, event):

        super().resizeEvent(event)

        if not self.zoomed:
            self.reset_view()


class ReviewApp(QWidget):

    def __init__(self):

        super().__init__()

        self.setWindowTitle(
            "TEST EXTENSION - Visual Duplicate Review"
        )

        self.resize(1500, 950)

        original = pd.read_csv(
            INPUT,
            dtype=str,
            keep_default_na=False
        )

        self.df = original.copy()

        self.df["manual_decision"] = "PENDING"
        self.df["reviewed_at"] = ""

        if OUTPUT.exists():

            previous = pd.read_csv(
                OUTPUT,
                dtype=str,
                keep_default_na=False
            )

            assert previous["pair_id"].tolist() == (
                original["pair_id"].tolist()
            )

            for col in [
                "candidate_sha256",
                "reference_sha256"
            ]:

                assert previous[col].tolist() == (
                    original[col].tolist()
                )

            self.df["manual_decision"] = (
                previous["manual_decision"]
            )

            self.df["reviewed_at"] = previous["reviewed_at"]

        pending = self.df.index[
            self.df.manual_decision.eq("PENDING")
        ]

        self.index = int(pending[0]) if len(pending) else 0
        self.choice = None

        self.header = QLabel()
        self.details = QLabel()
        self.progress = QLabel()

        self.header.setStyleSheet(
            "font-size: 21px; font-weight: bold;"
        )

        self.details.setWordWrap(True)

        self.left = ImageViewer()
        self.right = ImageViewer()

        left_layout = QVBoxLayout()
        left_layout.addWidget(
            QLabel("LEFT: NEW TEST CANDIDATE")
        )
        left_layout.addWidget(self.left)

        right_layout = QVBoxLayout()
        right_layout.addWidget(
            QLabel("RIGHT: REFERENCE IMAGE")
        )
        right_layout.addWidget(self.right)

        image_layout = QHBoxLayout()
        image_layout.addLayout(left_layout, 1)
        image_layout.addLayout(right_layout, 1)

        self.mirror = QCheckBox(
            "Mirror right image"
        )

        self.mirror.stateChanged.connect(
            self.show_reference
        )

        reset = QPushButton("Reset zoom")
        reset.clicked.connect(self.reset_zoom)

        tools = QHBoxLayout()
        tools.addWidget(self.mirror)
        tools.addWidget(reset)
        tools.addStretch()

        self.buttons = {}

        choices = QHBoxLayout()

        for key, title, color in [
            ("1", "1 - DUPLICATE", "#973535"),
            ("2", "2 - DIFFERENT", "#287342"),
            ("3", "3 - UNCERTAIN", "#957021")
        ]:

            button = QPushButton(title)

            button.setStyleSheet(
                f"background: {color}; color: white;"
                "font-weight: bold; padding: 14px;"
            )

            button.clicked.connect(
                lambda checked=False, k=key: self.select(k)
            )

            self.buttons[key] = button
            choices.addWidget(button)

            QShortcut(
                QKeySequence(key), self
            ).activated.connect(
                lambda k=key: self.select(k)
            )

        self.status = QLabel()

        self.status.setStyleSheet(
            "font-size: 18px; font-weight: bold;"
        )

        back = QPushButton("Previous")
        forward = QPushButton("Next")
        save = QPushButton("Save & Next (Enter)")

        back.clicked.connect(lambda: self.move(-1))
        forward.clicked.connect(lambda: self.move(1))
        save.clicked.connect(self.save_and_next)

        nav = QHBoxLayout()
        nav.addWidget(back)
        nav.addWidget(forward)
        nav.addWidget(save)

        for key, action in [
            ("Return", self.save_and_next),
            ("Enter", self.save_and_next),
            ("Left", lambda: self.move(-1)),
            ("Right", lambda: self.move(1))
        ]:

            QShortcut(
                QKeySequence(key), self
            ).activated.connect(action)

        layout = QVBoxLayout(self)

        layout.addWidget(self.header)
        layout.addWidget(self.progress)
        layout.addWidget(self.details)
        layout.addLayout(image_layout, 1)
        layout.addLayout(tools)
        layout.addLayout(choices)
        layout.addWidget(self.status)
        layout.addLayout(nav)

        self.show_pair()

    def show_pair(self):

        row = self.df.iloc[self.index]

        self.choice = None

        self.header.setText(
            f'{row.pair_id} | '
            f'{self.index + 1}/{len(self.df)}'
        )

        completed = int(
            self.df.manual_decision.ne("PENDING").sum()
        )

        self.progress.setText(
            f"Reviewed: {completed}/{len(self.df)} | "
            f"Remaining: {len(self.df) - completed}"
        )

        self.details.setText(
            f'Candidate: {row.candidate_id} | '
            f'Scope: {row.scope} | '
            f'pHash: {row.phash_distance} | '
            f'dHash: {row.dhash_distance}'
        )

        self.left.load_image(row.candidate_path)

        self.mirror.blockSignals(True)
        self.mirror.setChecked(False)
        self.mirror.blockSignals(False)

        self.show_reference()

        self.status.setText(
            f'Saved decision: {row.manual_decision}'
        )

    def show_reference(self, *args):

        row = self.df.iloc[self.index]

        self.right.load_image(
            row.reference_path,
            mirror=self.mirror.isChecked()
        )

    def reset_zoom(self):

        self.left.reset_view()
        self.right.reset_view()

    def select(self, key):

        self.choice = DECISIONS[key]

        self.status.setText(
            f"Selected: {self.choice} | Press Enter to save"
        )

    def move(self, offset):

        if self.choice is not None:

            QMessageBox.warning(
                self,
                "Unsaved decision",
                "Press Enter to save the selected decision."
            )

            return

        new_index = self.index + offset

        if 0 <= new_index < len(self.df):

            self.index = new_index
            self.show_pair()

    def save_and_next(self):

        if self.choice is None:
            return

        old_decision = self.df.at[
            self.index, "manual_decision"
        ]

        old_time = self.df.at[
            self.index, "reviewed_at"
        ]

        self.df.at[
            self.index, "manual_decision"
        ] = self.choice

        self.df.at[
            self.index, "reviewed_at"
        ] = datetime.now(timezone.utc).isoformat()

        try:

            temporary = OUTPUT.with_suffix(".tmp")

            self.df.to_csv(temporary, index=False)

            os.replace(temporary, OUTPUT)

        except Exception as error:

            self.df.at[
                self.index, "manual_decision"
            ] = old_decision

            self.df.at[
                self.index, "reviewed_at"
            ] = old_time

            QMessageBox.critical(
                self, "Save error", str(error)
            )

            return

        self.choice = None

        pending = self.df.index[
            self.df.manual_decision.eq("PENDING")
        ]

        if not len(pending):

            self.show_pair()

            QMessageBox.information(
                self,
                "Complete",
                "All pair decisions saved successfully."
            )

            return

        following = pending[pending > self.index]

        self.index = int(
            following[0] if len(following) else pending[0]
        )

        self.show_pair()

    def closeEvent(self, event):

        if self.choice is not None:

            QMessageBox.warning(
                self,
                "Unsaved decision",
                "Press Enter before closing."
            )

            event.ignore()

        else:
            event.accept()


if __name__ == "__main__":

    app = QApplication(sys.argv)

    window = ReviewApp()
    window.showMaximized()

    sys.exit(app.exec())
