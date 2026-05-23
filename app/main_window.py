from __future__ import annotations

import os

import cv2
import numpy as np
from PyQt6.QtCore import Qt, pyqtSlot
from PyQt6.QtGui import QImage, QKeyEvent, QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .camera_thread import CameraThread
from .gemini_client import GeminiThread
from .inferencer import Inferencer
from .segmenter import SignSegmenter

# ── Styles ────────────────────────────────────────────────────────────────────

_WORD_CHIP_STYLE = """
    QFrame {{
        background: {bg};
        border: 1.5px solid {border};
        border-radius: 14px;
        padding: 2px 6px;
    }}
"""
_BTN_STYLE = """
    QPushButton {{
        background: {bg};
        color: {fg};
        border: none;
        border-radius: 6px;
        padding: 6px 14px;
        font-weight: bold;
    }}
    QPushButton:hover {{ background: {hover}; }}
    QPushButton:disabled {{ background: #cccccc; color: #888; }}
"""
_GENERATE_BTN = _BTN_STYLE.format(bg="#1976d2", fg="white", hover="#1565c0")
_CLEAR_BTN    = _BTN_STYLE.format(bg="#e53935", fg="white", hover="#c62828")
_DEL_BTN      = _BTN_STYLE.format(bg="#f57c00", fg="white", hover="#e65100")
_MODE_BTN     = _BTN_STYLE.format(bg="#388e3c", fg="white", hover="#2e7d32")


# ── Word chip widget ───────────────────────────────────────────────────────────

class WordChip(QFrame):
    def __init__(self, word: str, confidence: float, on_remove, parent=None):
        super().__init__(parent)
        self.word = word
        self.confidence = confidence

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 4, 6, 4)
        layout.setSpacing(4)

        word_lbl = QLabel(word)
        word_lbl.setStyleSheet("font-weight: bold; font-size: 13px;")

        conf_lbl = QLabel(f"{confidence:.0%}")
        conf_lbl.setStyleSheet("color: #555; font-size: 11px;")

        remove_btn = QPushButton("×")
        remove_btn.setFixedSize(18, 18)
        remove_btn.setStyleSheet(
            "QPushButton { background: transparent; color: #888; border: none; font-size: 14px; }"
            "QPushButton:hover { color: #c00; }"
        )
        remove_btn.clicked.connect(lambda: on_remove(self))

        layout.addWidget(word_lbl)
        layout.addWidget(conf_lbl)
        layout.addWidget(remove_btn)

        # Colour by confidence
        if confidence >= 0.7:
            bg, border = "#e8f5e9", "#43a047"
        elif confidence >= 0.5:
            bg, border = "#e3f2fd", "#1e88e5"
        else:
            bg, border = "#fff8e1", "#fb8c00"

        self.setStyleSheet(_WORD_CHIP_STYLE.format(bg=bg, border=border))
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)


# ── Main window ────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self, checkpoint: str, camera_idx: int, confidence_threshold: float):
        super().__init__()
        self.setWindowTitle("ASL Sign Language Recogniser")
        self.resize(1100, 780)

        self._words: list[tuple[str, float]] = []   # (word, confidence)
        self._gemini_key: str = os.getenv("GEMINI_API_KEY", "")
        self._gemini_thread: GeminiThread | None = None
        self._space_held = False

        # Build model + segmenter
        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._inferencer = Inferencer(checkpoint, device)
        self._segmenter = SignSegmenter(mode="auto")

        # Camera thread
        self._cam_thread = CameraThread(
            camera_idx=camera_idx,
            inferencer=self._inferencer,
            segmenter=self._segmenter,
            confidence_threshold=confidence_threshold,
        )
        self._cam_thread.frame_ready.connect(self._on_frame)
        self._cam_thread.sign_detected.connect(self._on_sign_detected)
        self._cam_thread.recording_changed.connect(self._on_recording_changed)
        self._cam_thread.fps_updated.connect(self._on_fps)
        self._cam_thread.error.connect(self._on_error)

        self._build_ui()
        self._cam_thread.start()
        self.statusBar().showMessage(
            f"Model loaded — {self._inferencer.num_classes} classes | "
            "Auto mode active | Space = manual sign | Enter = generate sentence"
        )

    # ── UI construction ────────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setSpacing(8)
        root.setContentsMargins(10, 10, 10, 10)

        # ── Top row: camera + info panel ──────────────────────────────────────
        top_row = QHBoxLayout()
        top_row.setSpacing(10)

        self._camera_lbl = QLabel()
        self._camera_lbl.setMinimumSize(640, 480)
        self._camera_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._camera_lbl.setStyleSheet("background: #111; border-radius: 6px;")
        top_row.addWidget(self._camera_lbl, stretch=3)

        top_row.addLayout(self._build_info_panel(), stretch=1)
        root.addLayout(top_row)

        # ── Word bar ──────────────────────────────────────────────────────────
        root.addWidget(self._build_section_label("Detected words"))
        self._word_scroll = QScrollArea()
        self._word_scroll.setFixedHeight(64)
        self._word_scroll.setWidgetResizable(True)
        self._word_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._word_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._word_scroll.setStyleSheet("QScrollArea { border: 1px solid #ddd; border-radius: 6px; }")

        self._word_container = QWidget()
        self._word_layout = QHBoxLayout(self._word_container)
        self._word_layout.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._word_layout.setSpacing(6)
        self._word_layout.setContentsMargins(8, 4, 8, 4)
        self._word_scroll.setWidget(self._word_container)
        root.addWidget(self._word_scroll)

        # ── Sentence panel ────────────────────────────────────────────────────
        root.addWidget(self._build_section_label("Generated sentence"))
        self._sentence_box = QTextEdit()
        self._sentence_box.setReadOnly(True)
        self._sentence_box.setFixedHeight(100)
        self._sentence_box.setPlaceholderText(
            "Sign some words, then press Enter (or the Generate button) to create a sentence…"
        )
        self._sentence_box.setStyleSheet(
            "QTextEdit { border: 1px solid #ddd; border-radius: 6px; "
            "padding: 6px; font-size: 14px; }"
        )
        root.addWidget(self._sentence_box)

        # ── Button bar ────────────────────────────────────────────────────────
        root.addLayout(self._build_button_bar())

    def _build_info_panel(self) -> QVBoxLayout:
        layout = QVBoxLayout()
        layout.setSpacing(6)

        self._mode_lbl = QLabel("Mode: AUTO")
        self._mode_lbl.setStyleSheet("font-weight: bold; font-size: 13px; color: #1976d2;")

        self._rec_lbl = QLabel("● IDLE")
        self._rec_lbl.setStyleSheet("font-size: 12px; color: #888;")

        self._fps_lbl = QLabel("FPS: —")
        self._fps_lbl.setStyleSheet("font-size: 12px; color: #555;")

        classes_lbl = QLabel(f"Classes: {self._inferencer.num_classes}")
        classes_lbl.setStyleSheet("font-size: 12px; color: #555;")

        sep = QFrame()
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setStyleSheet("color: #ddd;")

        self._pred_lbl = QLabel("Predictions:")
        self._pred_lbl.setStyleSheet("font-weight: bold; font-size: 12px;")

        self._pred_list = QLabel("—")
        self._pred_list.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self._pred_list.setWordWrap(True)
        self._pred_list.setStyleSheet("font-size: 12px; color: #333; font-family: monospace;")

        layout.addWidget(self._mode_lbl)
        layout.addWidget(self._rec_lbl)
        layout.addWidget(self._fps_lbl)
        layout.addWidget(classes_lbl)
        layout.addWidget(sep)
        layout.addWidget(self._pred_lbl)
        layout.addWidget(self._pred_list)
        layout.addStretch()
        return layout

    def _build_button_bar(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.setSpacing(8)

        self._generate_btn = QPushButton("Generate Sentence  [Enter]")
        self._generate_btn.setStyleSheet(_GENERATE_BTN)
        self._generate_btn.clicked.connect(self._generate_sentence)

        clear_btn = QPushButton("Clear All  [C]")
        clear_btn.setStyleSheet(_CLEAR_BTN)
        clear_btn.clicked.connect(self._clear_words)

        del_btn = QPushButton("Delete Last  [Backspace]")
        del_btn.setStyleSheet(_DEL_BTN)
        del_btn.clicked.connect(self._delete_last_word)

        self._mode_btn = QPushButton("Switch to Manual  [M]")
        self._mode_btn.setStyleSheet(_MODE_BTN)
        self._mode_btn.clicked.connect(self._toggle_mode)

        api_btn = QPushButton("Set Gemini Key")
        api_btn.setStyleSheet(_BTN_STYLE.format(bg="#7b1fa2", fg="white", hover="#6a1b9a"))
        api_btn.clicked.connect(self._set_api_key)

        layout.addWidget(self._generate_btn)
        layout.addWidget(del_btn)
        layout.addWidget(clear_btn)
        layout.addWidget(self._mode_btn)
        layout.addWidget(api_btn)
        return layout

    @staticmethod
    def _build_section_label(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet("font-weight: bold; font-size: 12px; color: #444;")
        return lbl

    # ── Slots ──────────────────────────────────────────────────────────────────

    @pyqtSlot(np.ndarray)
    def _on_frame(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        qimg = QImage(rgb.data.tobytes(), w, h, 3 * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg).scaled(
            self._camera_lbl.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._camera_lbl.setPixmap(pixmap)

    @pyqtSlot(str, float, list)
    def _on_sign_detected(self, word: str, confidence: float, top5: list):
        self._words.append((word, confidence))
        self._rebuild_word_bar()
        # Update predictions panel
        lines = "\n".join(
            f"{i+1}. {w:<14} {c:.1%}" for i, (w, c) in enumerate(top5)
        )
        self._pred_list.setText(lines)

    @pyqtSlot(bool)
    def _on_recording_changed(self, recording: bool):
        if recording:
            self._rec_lbl.setText("● RECORDING")
            self._rec_lbl.setStyleSheet("font-size: 12px; color: #e53935; font-weight: bold;")
        else:
            self._rec_lbl.setText("● IDLE")
            self._rec_lbl.setStyleSheet("font-size: 12px; color: #888;")

    @pyqtSlot(float)
    def _on_fps(self, fps: float):
        self._fps_lbl.setText(f"FPS: {fps:.1f}")

    @pyqtSlot(str)
    def _on_error(self, msg: str):
        QMessageBox.critical(self, "Error", msg)

    # ── Word bar helpers ───────────────────────────────────────────────────────

    def _rebuild_word_bar(self):
        while self._word_layout.count():
            item = self._word_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for word, conf in self._words:
            chip = WordChip(word, conf, on_remove=self._remove_chip)
            self._word_layout.addWidget(chip)
        # Scroll to end
        self._word_scroll.horizontalScrollBar().setValue(
            self._word_scroll.horizontalScrollBar().maximum()
        )

    def _remove_chip(self, chip: WordChip):
        for i, (w, _) in enumerate(self._words):
            if w == chip.word:
                self._words.pop(i)
                break
        self._rebuild_word_bar()

    def _clear_words(self):
        self._words.clear()
        self._rebuild_word_bar()
        self._pred_list.setText("—")

    def _delete_last_word(self):
        if self._words:
            self._words.pop()
            self._rebuild_word_bar()

    # ── Gemini ─────────────────────────────────────────────────────────────────

    def _generate_sentence(self):
        if not self._words:
            return
        if not self._gemini_key:
            self._set_api_key()
            if not self._gemini_key:
                return

        words = [w for w, _ in self._words]
        self._sentence_box.setPlaceholderText("")
        self._sentence_box.setText("Generating…")
        self._generate_btn.setEnabled(False)

        self._gemini_thread = GeminiThread(words, self._gemini_key)
        self._gemini_thread.result_ready.connect(self._on_gemini_result)
        self._gemini_thread.error.connect(self._on_gemini_error)
        self._gemini_thread.start()

    @pyqtSlot(str)
    def _on_gemini_result(self, text: str):
        self._sentence_box.setText(text)
        self._generate_btn.setEnabled(True)

    @pyqtSlot(str)
    def _on_gemini_error(self, msg: str):
        self._sentence_box.setText(f"[Gemini error] {msg}")
        self._generate_btn.setEnabled(True)

    def _set_api_key(self):
        key, ok = QInputDialog.getText(
            self, "Gemini API Key",
            "Enter your Gemini API key:",
            text=self._gemini_key,
        )
        if ok and key.strip():
            self._gemini_key = key.strip()

    # ── Mode toggle ────────────────────────────────────────────────────────────

    def _toggle_mode(self):
        if self._segmenter.mode == "auto":
            self._segmenter.mode = "manual"
            self._segmenter.reset()
            self._mode_lbl.setText("Mode: MANUAL")
            self._mode_lbl.setStyleSheet("font-weight: bold; font-size: 13px; color: #e65100;")
            self._mode_btn.setText("Switch to Auto  [M]")
            self.statusBar().showMessage(
                "Manual mode — hold Space to record a sign, release to classify"
            )
        else:
            self._segmenter.mode = "auto"
            self._segmenter.reset()
            self._mode_lbl.setText("Mode: AUTO")
            self._mode_lbl.setStyleSheet("font-weight: bold; font-size: 13px; color: #1976d2;")
            self._mode_btn.setText("Switch to Manual  [M]")
            self.statusBar().showMessage(
                "Auto mode — motion detects sign boundaries automatically"
            )

    # ── Key events ─────────────────────────────────────────────────────────────

    def keyPressEvent(self, event: QKeyEvent):
        key = event.key()

        if key == Qt.Key.Key_Return or key == Qt.Key.Key_Enter:
            self._generate_sentence()

        elif key == Qt.Key.Key_C:
            self._clear_words()

        elif key == Qt.Key.Key_Backspace:
            self._delete_last_word()

        elif key == Qt.Key.Key_M:
            self._toggle_mode()

        elif key == Qt.Key.Key_Space and not event.isAutoRepeat():
            if self._segmenter.mode == "manual" and not self._space_held:
                self._space_held = True
                self._segmenter.start_manual()

        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent):
        if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat():
            if self._segmenter.mode == "manual" and self._space_held:
                self._space_held = False
                self._cam_thread.trigger_manual_stop()
        else:
            super().keyReleaseEvent(event)

    # ── Cleanup ────────────────────────────────────────────────────────────────

    def closeEvent(self, event):
        self._cam_thread.stop()
        event.accept()
