from __future__ import annotations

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
from .segmenter import SignSegmenter


class CameraThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    sign_detected = pyqtSignal(str, float, list)   # word, confidence, top5 list
    recording_changed = pyqtSignal(bool)
    fps_updated = pyqtSignal(float)
    error = pyqtSignal(str)

    def __init__(
        self,
        camera_idx: int,
        inferencer: Inferencer,
        segmenter: SignSegmenter,
        confidence_threshold: float = 0.35,
        draw_lm: bool = True,
    ):
        super().__init__()
        self.camera_idx = camera_idx
        self.inferencer = inferencer
        self.segmenter = segmenter
        self.confidence_threshold = confidence_threshold
        self.draw_lm = draw_lm
        self._running = False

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

        self._running = True
        prev_lm = np.zeros(258, dtype=np.float32)
        prev_recording = False
        fps_count = 0
        fps_start = time.time()

        while self._running:
            ret, frame = cap.read()
            if not ret:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )
            results = landmarker.detect(mp_image)
            curr_lm = extract_landmark_vector(results)

            sign_buffer = self.segmenter.update(curr_lm, prev_lm)
            prev_lm = curr_lm.copy()

            recording = self.segmenter.is_recording
            if recording != prev_recording:
                self.recording_changed.emit(recording)
                prev_recording = recording

            if sign_buffer is not None:
                self._infer(sign_buffer)

            if self.draw_lm:
                draw_landmarks(frame, results)

            # Recording indicator
            if recording:
                cv2.circle(frame, (20, 20), 10, (0, 0, 220), -1)
                cv2.putText(frame, "REC", (35, 27),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 220), 2)

            # Buffer progress bar in auto mode
            if self.segmenter.mode == "auto" and recording:
                buf_len = self.segmenter.buffer_length
                bar_w = int(min(buf_len / 60, 1.0) * 200)
                cv2.rectangle(frame, (10, 40), (210, 52), (60, 60, 60), -1)
                cv2.rectangle(frame, (10, 40), (10 + bar_w, 52), (50, 200, 50), -1)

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
        if preds and preds[0][1] >= self.confidence_threshold:
            word, conf = preds[0]
            self.sign_detected.emit(word, conf, preds)

    def trigger_manual_stop(self):
        """Called from main thread when Space is released in manual mode."""
        buf = self.segmenter.stop_manual()
        if buf is not None:
            self._infer(buf)

    def stop(self):
        self._running = False
        self.wait()
