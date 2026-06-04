from __future__ import annotations

import collections
import threading
import time

import cv2
import mediapipe as mp
import numpy as np
from PyQt6.QtCore import QThread, pyqtSignal

from live_demo import (
    create_landmarker,
    draw_landmarks,
    ensure_model_file,
    extract_landmark_vector,
)

from .inferencer import Inferencer


class CameraThread(QThread):
    frame_ready         = pyqtSignal(np.ndarray)
    sign_detected       = pyqtSignal(str, float, list)  # word, confidence, top5
    predictions_updated = pyqtSignal(list)               # top5 always, for live panel
    recording_changed   = pyqtSignal(bool)
    countdown_updated   = pyqtSignal(int, int)           # (current_frame, total_frames)
    fps_updated         = pyqtSignal(float)
    error               = pyqtSignal(str)

    PRED_INTERVAL    = 5     # run inference every N frames in auto mode
    MIN_FRAMES       = 20    # minimum frames before first auto inference
    WORD_COOLDOWN    = 5  # seconds between word-bar additions in auto mode
    COUNTDOWN_FRAMES = 60    # frames collected per manual recording

    def __init__(
        self,
        camera_idx: int,
        inferencer: Inferencer,
        confidence_threshold: float = 0.35,
        draw_lm: bool = True,
    ):
        super().__init__()
        self.camera_idx           = camera_idx
        self.inferencer           = inferencer
        self.confidence_threshold = confidence_threshold
        self.draw_lm              = draw_lm
        self._running             = False
        self.mode                 = "auto"   # "auto" | "manual"
        self._countdown_active    = False
        self._countdown_buffer: list = []
        self._lock                = threading.Lock()

    # ── Called from main thread ───────────────────────────────────────────────

    def set_mode(self, mode: str):
        with self._lock:
            self.mode = mode
            if mode == "auto":
                self._countdown_active = False
                self._countdown_buffer = []

    def start_manual_countdown(self):
        """Start a COUNTDOWN_FRAMES recording. No-op if one is already running."""
        with self._lock:
            if not self._countdown_active:
                self._countdown_active = True
                self._countdown_buffer = []

    def swap_inferencer(self, new_inferencer: Inferencer):
        """Hot-swap the model. Safe to call from the main thread at any time."""
        with self._lock:
            self.inferencer = new_inferencer

    # ── Camera loop ───────────────────────────────────────────────────────────

    def run(self):
        try:
            ensure_model_file()
        except Exception as e:
            self.error.emit(f"MediaPipe model download failed: {e}")
            return

        cap = cv2.VideoCapture(self.camera_idx)
        if not cap.isOpened():
            self.error.emit(f"Cannot open camera index {self.camera_idx}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        try:
            landmarker = create_landmarker()
        except Exception as e:
            cap.release()
            self.error.emit(f"MediaPipe landmarker init failed: {e}")
            return

        self._running   = True
        frame_count     = 0
        fps_count       = 0
        fps_start       = time.time()
        last_word_time  = 0.0
        prev_recording  = False
        rolling_buffer  = collections.deque(maxlen=self.COUNTDOWN_FRAMES)

        while self._running:
            ret, frame = cap.read()
            if not ret:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                data=np.ascontiguousarray(rgb))
            results  = landmarker.detect(mp_image)
            curr_lm  = extract_landmark_vector(results)
            frame_count += 1

            with self._lock:
                mode             = self.mode
                countdown_active = self._countdown_active

            recording = False

            if mode == "auto":
                rolling_buffer.append(curr_lm)

                if frame_count % self.PRED_INTERVAL == 0 and len(rolling_buffer) >= self.MIN_FRAMES:
                    preds = self.inferencer.predict(list(rolling_buffer), top_k=5)
                    if preds:
                        self.predictions_updated.emit(preds)
                        top_word, top_conf = preds[0]
                        now = time.time()
                        if (top_conf >= self.confidence_threshold
                                and (now - last_word_time) >= self.WORD_COOLDOWN):
                            last_word_time = now
                            self.sign_detected.emit(top_word, top_conf, preds)

            else:  # manual countdown
                if countdown_active:
                    with self._lock:
                        self._countdown_buffer.append(curr_lm.copy())
                        current = len(self._countdown_buffer)
                    recording = True
                    self.countdown_updated.emit(current, self.COUNTDOWN_FRAMES)

                    if current >= self.COUNTDOWN_FRAMES:
                        with self._lock:
                            buf = self._countdown_buffer[:]
                            self._countdown_active = False
                            self._countdown_buffer = []
                        recording = False
                        self.countdown_updated.emit(0, self.COUNTDOWN_FRAMES)
                        self._infer(buf)

            if recording != prev_recording:
                self.recording_changed.emit(recording)
                prev_recording = recording

            if self.draw_lm:
                draw_landmarks(frame, results)

            if recording:
                cv2.circle(frame, (20, 20), 10, (0, 0, 220), -1)
                cv2.putText(frame, "REC", (35, 27),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)
                with self._lock:
                    buf_len = len(self._countdown_buffer)
                bar_w = int(min(buf_len / self.COUNTDOWN_FRAMES, 1.0) * 200)
                cv2.rectangle(frame, (10, 40), (210, 52), (60, 60, 60), -1)
                cv2.rectangle(frame, (10, 40), (10 + bar_w, 52), (50, 200, 50), -1)
                cv2.putText(frame, f"{buf_len}/{self.COUNTDOWN_FRAMES}",
                            (215, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

            fps_count += 1
            if fps_count >= 30:
                elapsed = time.time() - fps_start
                self.fps_updated.emit(30.0 / elapsed if elapsed > 0 else 0.0)
                fps_count = 0
                fps_start = time.time()

            self.frame_ready.emit(frame.copy())

        cap.release()
        landmarker.close()

    def _infer(self, buffer: list):
        preds = self.inferencer.predict(buffer, top_k=5)
        if preds:
            self.predictions_updated.emit(preds)
            if preds[0][1] >= self.confidence_threshold:
                word, conf = preds[0]
                self.sign_detected.emit(word, conf, preds)

    def stop(self):
        self._running = False
        self.wait()
