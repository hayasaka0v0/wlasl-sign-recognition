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
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from pathlib import Path

from .camera_thread import CameraThread
from .inferencer import Inferencer
from .llm_client import PROVIDERS, LLMThread

# ── Available model checkpoints ───────────────────────────────────────────────
# Only entries whose path exists on disk are shown in the picker.
_CHECKPOINTS = [
    {
        "label":   "ASL 100  — 82.3% top-1",
        "path":    Path("checkpoints/asl100_transformer_v4_no_weight_best.pt"),
        "classes": 100,
    },
    {
        "label":   "ASL 300  — 67.9% top-1",
        "path":    Path("checkpoints/asl300_transformer_v4_best.pt"),
        "classes": 300,
    },
    {
        "label":   "ASL 2000 — (no eval)",
        "path":    Path("checkpoints/asl2000_transformer_v1_best.pt"),
        "classes": 2000,
    },
]

# ── Palette ───────────────────────────────────────────────────────────────────
_BG      = "#0d1117"
_CARD    = "#161b2e"
_CARD2   = "#1c2340"
_BORDER  = "#252d45"
_ACCENT  = "#4f80f5"
_TEXT    = "#e2e8f0"
_MUTED   = "#64748b"
_DIM     = "#2a3555"
_GREEN   = "#22c55e"
_ORANGE  = "#f59e0b"
_RED     = "#ef4444"
_PURPLE  = "#a78bfa"

_GLOBAL_QSS = f"""
QMainWindow, QWidget      {{ background: {_BG}; color: {_TEXT}; }}
QScrollArea               {{ border: none; background: transparent; }}
QScrollBar:horizontal     {{ height: 5px; background: {_BORDER}; border-radius: 2px; margin: 0; }}
QScrollBar::handle:horizontal {{ background: {_ACCENT}; border-radius: 2px; min-width: 24px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0; height: 0; }}
QTextEdit                 {{ background: {_CARD2}; border: 1px solid {_BORDER};
                             border-radius: 8px; color: {_TEXT}; padding: 10px;
                             font-size: 13px; selection-background-color: {_ACCENT}; }}
QProgressBar              {{ background: {_BORDER}; border: none; border-radius: 2px; }}
QProgressBar::chunk       {{ background: {_ACCENT}; border-radius: 2px; }}
QStatusBar                {{ background: {_CARD}; color: {_MUTED};
                             border-top: 1px solid {_BORDER}; font-size: 11px; }}
QMessageBox               {{ background: {_CARD}; }}
QInputDialog              {{ background: {_CARD}; }}
QInputDialog QLabel       {{ color: {_TEXT}; }}
QInputDialog QLineEdit    {{ background: {_CARD2}; color: {_TEXT};
                             border: 1px solid {_BORDER}; border-radius: 5px; padding: 4px; }}
QInputDialog QListWidget  {{ background: {_CARD2}; color: {_TEXT};
                             border: 1px solid {_BORDER}; }}
QInputDialog QPushButton  {{ background: {_DIM}; color: {_TEXT}; border: none;
                             border-radius: 5px; padding: 5px 14px; }}
QInputDialog QPushButton:hover {{ background: {_ACCENT}; }}
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _card(object_name: str = "card") -> QFrame:
    f = QFrame()
    f.setObjectName(object_name)
    f.setStyleSheet(
        f"QFrame#{object_name} {{ background: {_CARD}; border: 1px solid {_BORDER}; border-radius: 10px; }}"
    )
    return f


def _lbl(text: str, color: str = _MUTED, size: int = 10, bold: bool = False) -> QLabel:
    lbl = QLabel(text)
    weight = "bold" if bold else "normal"
    lbl.setStyleSheet(
        f"color: {color}; font-size: {size}px; font-weight: {weight}; "
        "background: transparent; border: none;"
    )
    return lbl


def _section_header(text: str) -> QLabel:
    return _lbl(text.upper(), _MUTED, 10, bold=True)


def _sep() -> QFrame:
    s = QFrame()
    s.setObjectName("sep")
    s.setFrameShape(QFrame.Shape.HLine)
    s.setFixedHeight(1)
    s.setStyleSheet(f"QFrame#sep {{ background: {_BORDER}; border: none; }}")
    return s


def _btn(text: str, bg: str, hover: str, fg: str = _TEXT) -> QPushButton:
    b = QPushButton(text)
    b.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    b.setStyleSheet(f"""
        QPushButton {{
            background: {bg}; color: {fg}; border: none;
            border-radius: 7px; padding: 9px 18px;
            font-weight: 600; font-size: 12px;
        }}
        QPushButton:hover   {{ background: {hover}; }}
        QPushButton:disabled {{ background: {_DIM}; color: {_MUTED}; }}
    """)
    return b


# ── Prediction row widget ──────────────────────────────────────────────────────

class _PredRow(QWidget):
    def __init__(self, rank: int, parent=None):
        super().__init__(parent)
        self.setStyleSheet("background: transparent; border: none;")
        lo = QHBoxLayout(self)
        lo.setContentsMargins(0, 4, 0, 4)
        lo.setSpacing(8)

        is_top   = rank == 1
        fg_color = _TEXT  if is_top else _MUTED
        ac_color = _ACCENT if is_top else _DIM

        rank_lbl = _lbl(str(rank), _ACCENT if is_top else _MUTED, 10, bold=is_top)
        rank_lbl.setFixedWidth(14)
        rank_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._word = _lbl("—", fg_color, 12, bold=is_top)
        self._word.setMinimumWidth(72)

        self._bar = QProgressBar()
        self._bar.setRange(0, 100)
        self._bar.setValue(0)
        self._bar.setTextVisible(False)
        self._bar.setFixedHeight(4)
        self._bar.setStyleSheet(
            f"QProgressBar {{ background: {_BORDER}; border: none; border-radius: 2px; }}"
            f"QProgressBar::chunk {{ background: {ac_color}; border-radius: 2px; }}"
        )

        self._pct = _lbl("—", _ACCENT if is_top else _MUTED, 11, bold=is_top)
        self._pct.setFixedWidth(36)
        self._pct.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        lo.addWidget(rank_lbl)
        lo.addWidget(self._word)
        lo.addWidget(self._bar, stretch=1)
        lo.addWidget(self._pct)

    def set_pred(self, word: str, conf: float):
        self._word.setText(word)
        self._bar.setValue(int(conf * 100))
        self._pct.setText(f"{conf:.0%}")

    def clear(self):
        self._word.setText("—")
        self._bar.setValue(0)
        self._pct.setText("—")


# ── Word chip widget ───────────────────────────────────────────────────────────

class WordChip(QFrame):
    def __init__(self, word: str, confidence: float, on_remove, parent=None):
        super().__init__(parent)
        self.word = word

        lo = QHBoxLayout(self)
        lo.setContentsMargins(10, 4, 6, 4)
        lo.setSpacing(4)

        lo.addWidget(_lbl(word, _TEXT, 12, bold=True))
        lo.addWidget(_lbl(f"{confidence:.0%}", _MUTED, 10))

        x_btn = QPushButton("×")
        x_btn.setFixedSize(16, 16)
        x_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {_MUTED}; border: none; font-size: 13px; }}"
            f"QPushButton:hover {{ color: {_RED}; }}"
        )
        x_btn.clicked.connect(lambda: on_remove(self))
        lo.addWidget(x_btn)

        if confidence >= 0.7:
            bg, border = "#0d2a1a", _GREEN
        elif confidence >= 0.5:
            bg, border = "#0d1d38", _ACCENT
        else:
            bg, border = "#2a1d08", _ORANGE

        self.setStyleSheet(
            f"QFrame {{ background: {bg}; border: 1px solid {border}; border-radius: 14px; }}"
        )
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)


# ── Main window ────────────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self, checkpoint: str, camera_idx: int, confidence_threshold: float):
        super().__init__()
        self.setWindowTitle("ASL Recogniser")
        self.resize(1240, 820)
        self.setStyleSheet(_GLOBAL_QSS)

        self._words: list[tuple[str, float]] = []
        self._llm_provider: str = "gemini"
        self._llm_api_key: str = os.getenv("GEMINI_API_KEY", "")
        self._llm_thread: LLMThread | None = None
        self._ckpt_path: Path = Path(checkpoint)

        import torch
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._inferencer = Inferencer(checkpoint, device)

        self._cam_thread = CameraThread(
            camera_idx=camera_idx,
            inferencer=self._inferencer,
            confidence_threshold=confidence_threshold,
        )
        self._cam_thread.frame_ready.connect(self._on_frame)
        self._cam_thread.sign_detected.connect(self._on_sign_detected)
        self._cam_thread.predictions_updated.connect(self._on_predictions_updated)
        self._cam_thread.recording_changed.connect(self._on_recording_changed)
        self._cam_thread.countdown_updated.connect(self._on_countdown_updated)
        self._cam_thread.fps_updated.connect(self._on_fps)
        self._cam_thread.error.connect(self._on_error)

        self._build_ui()
        self._model_btn.setText(f"Model  [{self._inferencer.num_classes}]")
        self._cam_thread.start()
        self.statusBar().showMessage(
            f"{self._inferencer.num_classes} classes  ·  Auto mode  ·  "
            "M = manual  ·  Space = record  ·  Enter = generate"
        )

    # ── Build UI ───────────────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_topbar())

        body = QWidget()
        body_lo = QHBoxLayout(body)
        body_lo.setContentsMargins(14, 14, 14, 10)
        body_lo.setSpacing(12)
        body_lo.addWidget(self._build_camera_card(), stretch=3)
        body_lo.addWidget(self._build_right_panel())
        root.addWidget(body, stretch=1)

        footer = QWidget()
        footer_lo = QVBoxLayout(footer)
        footer_lo.setContentsMargins(14, 0, 14, 10)
        footer_lo.setSpacing(8)
        footer_lo.addWidget(self._build_words_card())
        footer_lo.addWidget(self._build_sentence_card())
        footer_lo.addWidget(self._build_btn_bar())
        root.addWidget(footer)

    # ── Top bar ────────────────────────────────────────────────────────────────

    def _build_topbar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("topbar")
        bar.setFixedHeight(54)
        bar.setStyleSheet(
            f"QFrame#topbar {{ background: {_CARD}; border-bottom: 1px solid {_BORDER}; border-radius: 0; }}"
        )
        lo = QHBoxLayout(bar)
        lo.setContentsMargins(20, 0, 20, 0)
        lo.setSpacing(14)

        title = _lbl("ASL Recogniser", _TEXT, 16, bold=True)

        self._mode_badge = QLabel("AUTO")
        self._mode_badge.setStyleSheet(
            f"QLabel {{ background: {_ACCENT}; color: white; border-radius: 10px; "
            "padding: 3px 12px; font-size: 11px; font-weight: bold; border: none; }}"
        )

        self._fps_lbl   = _lbl("FPS  —", _MUTED, 12)
        self._top_rec   = _lbl("● IDLE", _MUTED, 12)

        classes_lbl = _lbl(f"{self._inferencer.num_classes} classes", _DIM, 11)

        lo.addWidget(title)
        lo.addWidget(self._mode_badge)
        lo.addStretch()
        lo.addWidget(classes_lbl)
        lo.addWidget(self._fps_lbl)
        lo.addWidget(self._top_rec)

        return bar

    # ── Camera card ────────────────────────────────────────────────────────────

    def _build_camera_card(self) -> QFrame:
        card = _card("cam_card")
        lo = QVBoxLayout(card)
        lo.setContentsMargins(8, 8, 8, 8)

        self._camera_lbl = QLabel()
        self._camera_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._camera_lbl.setMinimumSize(480, 360)
        self._camera_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._camera_lbl.setStyleSheet(
            f"background: {_BG}; border-radius: 6px; border: none;"
        )
        lo.addWidget(self._camera_lbl)
        return card

    # ── Right panel (status + predictions) ────────────────────────────────────

    def _build_right_panel(self) -> QWidget:
        panel = QWidget()
        panel.setFixedWidth(272)
        panel.setStyleSheet("background: transparent;")
        lo = QVBoxLayout(panel)
        lo.setContentsMargins(0, 0, 0, 0)
        lo.setSpacing(10)
        lo.addWidget(self._build_status_card())
        lo.addWidget(self._build_pred_card(), stretch=1)
        return panel

    def _build_status_card(self) -> QFrame:
        card = _card("status_card")
        lo = QVBoxLayout(card)
        lo.setContentsMargins(16, 14, 16, 14)
        lo.setSpacing(10)

        lo.addWidget(_section_header("Status"))
        lo.addWidget(_sep())

        def _row(key: str, value_lbl: QLabel):
            row = QHBoxLayout()
            row.addWidget(_lbl(key, _MUTED, 12))
            row.addStretch()
            row.addWidget(value_lbl)
            lo.addLayout(row)

        self._mode_val = _lbl("AUTO", _ACCENT, 12, bold=True)
        _row("Mode", self._mode_val)

        self._state_lbl = _lbl("● IDLE", _MUTED, 12)
        _row("State", self._state_lbl)

        self._classes_val = _lbl(str(self._inferencer.num_classes), _TEXT, 12, bold=True)
        _row("Classes", self._classes_val)

        return card

    def _build_pred_card(self) -> QFrame:
        card = _card("pred_card")
        lo = QVBoxLayout(card)
        lo.setContentsMargins(16, 14, 16, 14)
        lo.setSpacing(6)

        lo.addWidget(_section_header("Live Predictions"))
        lo.addWidget(_sep())

        self._pred_rows: list[_PredRow] = []
        for i in range(5):
            row = _PredRow(i + 1)
            self._pred_rows.append(row)
            lo.addWidget(row)

        lo.addStretch()
        return card

    # ── Words card ─────────────────────────────────────────────────────────────

    def _build_words_card(self) -> QFrame:
        card = _card("words_card")
        card.setFixedHeight(64)
        lo = QHBoxLayout(card)
        lo.setContentsMargins(14, 0, 14, 0)
        lo.setSpacing(10)

        lo.addWidget(_section_header("Words"))

        self._word_scroll = QScrollArea()
        self._word_scroll.setWidgetResizable(True)
        self._word_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._word_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._word_scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")

        self._word_container = QWidget()
        self._word_container.setStyleSheet("background: transparent;")
        self._word_layout = QHBoxLayout(self._word_container)
        self._word_layout.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._word_layout.setSpacing(6)
        self._word_layout.setContentsMargins(0, 4, 8, 4)
        self._word_scroll.setWidget(self._word_container)

        lo.addWidget(self._word_scroll)
        return card

    # ── Sentence card ──────────────────────────────────────────────────────────

    def _build_sentence_card(self) -> QFrame:
        card = _card("sentence_card")
        card.setFixedHeight(90)
        lo = QHBoxLayout(card)
        lo.setContentsMargins(14, 10, 14, 10)
        lo.setSpacing(12)

        lo.addWidget(_section_header("Sentence"))

        self._sentence_box = QTextEdit()
        self._sentence_box.setReadOnly(True)
        self._sentence_box.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._sentence_box.setPlaceholderText(
            "Sign some words, then press Enter to generate a sentence…"
        )
        lo.addWidget(self._sentence_box)
        return card

    # ── Button bar ─────────────────────────────────────────────────────────────

    def _build_btn_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("btnbar")
        bar.setFixedHeight(48)
        bar.setStyleSheet("QFrame#btnbar { background: transparent; border: none; }")
        lo = QHBoxLayout(bar)
        lo.setContentsMargins(0, 0, 0, 0)
        lo.setSpacing(8)

        self._generate_btn = _btn("Generate  [Enter]", _ACCENT, "#3a6ae0")
        self._generate_btn.clicked.connect(self._generate_sentence)

        del_btn  = _btn("Delete  [⌫]",      _DIM,      "#354060")
        del_btn.clicked.connect(self._delete_last_word)

        clear_btn = _btn("Clear  [C]",       "#2d1010", "#4a1a1a", _RED)
        clear_btn.clicked.connect(self._clear_words)

        self._mode_btn = _btn("Manual  [M]", _DIM,      "#354060")
        self._mode_btn.clicked.connect(self._toggle_mode)

        self._model_btn = _btn("Model  [100]", "#0d2a2a", "#103a3a", "#2dd4bf")
        self._model_btn.clicked.connect(self._switch_model)

        ai_btn = _btn("AI Settings",         "#1e1535", "#2e2050", _PURPLE)
        ai_btn.clicked.connect(self._set_api_key)

        lo.addWidget(self._generate_btn, stretch=2)
        lo.addWidget(del_btn,            stretch=1)
        lo.addWidget(clear_btn,          stretch=1)
        lo.addWidget(self._mode_btn,     stretch=1)
        lo.addWidget(self._model_btn,    stretch=1)
        lo.addWidget(ai_btn,             stretch=1)
        return bar

    # ── Slots ──────────────────────────────────────────────────────────────────

    @pyqtSlot(np.ndarray)
    def _on_frame(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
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

    @pyqtSlot(list)
    def _on_predictions_updated(self, preds: list):
        for i, row in enumerate(self._pred_rows):
            if i < len(preds):
                row.set_pred(*preds[i])
            else:
                row.clear()

    @pyqtSlot(bool)
    def _on_recording_changed(self, recording: bool):
        if not recording:
            self._set_state("● IDLE", _MUTED)

    @pyqtSlot(int, int)
    def _on_countdown_updated(self, current: int, total: int):
        if current > 0:
            self._set_state(f"● REC  {current}/{total}", _RED)
        else:
            self._set_state("● IDLE", _MUTED)

    def _set_state(self, text: str, color: str):
        style = f"color: {color}; font-size: 12px; background: transparent; border: none;"
        bold  = color == _RED
        if bold:
            style += " font-weight: bold;"
        self._state_lbl.setText(text)
        self._state_lbl.setStyleSheet(style)
        self._top_rec.setText(text)
        self._top_rec.setStyleSheet(style)

    @pyqtSlot(float)
    def _on_fps(self, fps: float):
        self._fps_lbl.setText(f"FPS  {fps:.1f}")

    @pyqtSlot(str)
    def _on_error(self, msg: str):
        QMessageBox.critical(self, "Error", msg)

    # ── Word bar ───────────────────────────────────────────────────────────────

    def _rebuild_word_bar(self):
        while self._word_layout.count():
            item = self._word_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()
        for word, conf in self._words:
            self._word_layout.addWidget(WordChip(word, conf, on_remove=self._remove_chip))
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

    def _delete_last_word(self):
        if self._words:
            self._words.pop()
            self._rebuild_word_bar()

    # ── LLM ────────────────────────────────────────────────────────────────────

    def _generate_sentence(self):
        if not self._words:
            return
        if not self._llm_api_key:
            self._set_api_key()
            if not self._llm_api_key:
                return

        self._sentence_box.setPlaceholderText("")
        self._sentence_box.setText("Generating…")
        self._generate_btn.setEnabled(False)

        self._llm_thread = LLMThread(
            [w for w, _ in self._words], self._llm_provider, self._llm_api_key
        )
        self._llm_thread.result_ready.connect(self._on_llm_result)
        self._llm_thread.error.connect(self._on_llm_error)
        self._llm_thread.start()

    @pyqtSlot(str)
    def _on_llm_result(self, text: str):
        self._sentence_box.setText(text)
        self._generate_btn.setEnabled(True)

    @pyqtSlot(str)
    def _on_llm_error(self, msg: str):
        name = PROVIDERS.get(self._llm_provider, {}).get("name", self._llm_provider)
        self._sentence_box.setText(f"[{name} error] {msg}")
        self._generate_btn.setEnabled(True)

    def _set_api_key(self):
        names = [PROVIDERS[p]["name"] for p in PROVIDERS]
        ids   = list(PROVIDERS.keys())
        cur   = ids.index(self._llm_provider) if self._llm_provider in ids else 0

        chosen_name, ok = QInputDialog.getItem(
            self, "AI Provider", "Select provider:", names, cur, False
        )
        if not ok:
            return
        chosen_id = ids[names.index(chosen_name)]
        key, ok2 = QInputDialog.getText(
            self, f"{chosen_name} API Key",
            f"Enter your {chosen_name} API key:",
            text=self._llm_api_key,
        )
        if ok2 and key.strip():
            self._llm_provider = chosen_id
            self._llm_api_key  = key.strip()

    # ── Mode toggle ────────────────────────────────────────────────────────────

    def _toggle_mode(self):
        if self._cam_thread.mode == "auto":
            self._cam_thread.set_mode("manual")
            self._mode_badge.setText("MANUAL")
            self._mode_badge.setStyleSheet(
                f"QLabel {{ background: {_ORANGE}; color: {_BG}; border-radius: 10px; "
                "padding: 3px 12px; font-size: 11px; font-weight: bold; border: none; }}"
            )
            self._mode_val.setText("MANUAL")
            self._mode_val.setStyleSheet(
                f"color: {_ORANGE}; font-size: 12px; font-weight: bold; background: transparent; border: none;"
            )
            self._mode_btn.setText("Auto  [M]")
            self.statusBar().showMessage("Manual mode  ·  Space = start 2-second recording")
        else:
            self._cam_thread.set_mode("auto")
            self._mode_badge.setText("AUTO")
            self._mode_badge.setStyleSheet(
                f"QLabel {{ background: {_ACCENT}; color: white; border-radius: 10px; "
                "padding: 3px 12px; font-size: 11px; font-weight: bold; border: none; }}"
            )
            self._mode_val.setText("AUTO")
            self._mode_val.setStyleSheet(
                f"color: {_ACCENT}; font-size: 12px; font-weight: bold; background: transparent; border: none;"
            )
            self._mode_btn.setText("Manual  [M]")
            self.statusBar().showMessage("Auto mode  ·  live predictions every 5 frames")

    # ── Model switcher ─────────────────────────────────────────────────────────

    def _switch_model(self):
        available = [c for c in _CHECKPOINTS if c["path"].exists()]
        if not available:
            QMessageBox.warning(self, "No models found",
                                "No checkpoint files found in checkpoints/.")
            return

        labels  = [c["label"] for c in available]
        current = next(
            (i for i, c in enumerate(available) if c["path"] == self._ckpt_path), 0
        )
        chosen_label, ok = QInputDialog.getItem(
            self, "Switch Model", "Select checkpoint:", labels, current, False
        )
        if not ok:
            return

        chosen = available[labels.index(chosen_label)]
        if chosen["path"] == self._ckpt_path:
            return  # already loaded

        self._model_btn.setEnabled(False)
        self.statusBar().showMessage(f"Loading {chosen['path'].name} …")
        QWidget.repaint(self)  # flush the status bar update before blocking

        import torch
        try:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            new_inferencer = Inferencer(str(chosen["path"]), device)
        except Exception as e:
            QMessageBox.critical(self, "Load failed", str(e))
            self._model_btn.setEnabled(True)
            self.statusBar().showMessage("Model load failed.")
            return

        self._cam_thread.swap_inferencer(new_inferencer)
        self._inferencer  = new_inferencer
        self._ckpt_path   = chosen["path"]
        self._words.clear()
        self._rebuild_word_bar()

        n = new_inferencer.num_classes
        self._classes_val.setText(str(n))
        self._model_btn.setText(f"Model  [{n}]")
        self._model_btn.setEnabled(True)
        self.statusBar().showMessage(
            f"Loaded {chosen['path'].name}  ·  {n} classes"
        )

    # ── Key events ─────────────────────────────────────────────────────────────

    def keyPressEvent(self, event: QKeyEvent):
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._generate_sentence()
        elif key == Qt.Key.Key_C:
            self._clear_words()
        elif key == Qt.Key.Key_Backspace:
            self._delete_last_word()
        elif key == Qt.Key.Key_M:
            self._toggle_mode()
        elif key == Qt.Key.Key_Space and not event.isAutoRepeat():
            if self._cam_thread.mode == "manual":
                self._cam_thread.start_manual_countdown()
        else:
            super().keyPressEvent(event)

    # ── Cleanup ────────────────────────────────────────────────────────────────

    def closeEvent(self, event):
        self._cam_thread.stop()
        event.accept()
