from __future__ import annotations

import numpy as np

# Indices of hand landmarks in the 258-dim MediaPipe vector (left + right hand)
_HAND_SLICE = slice(132, 258)


class SignSegmenter:
    """
    Detects individual sign boundaries from a stream of 258-dim landmark vectors.

    Modes:
      'auto'   — motion threshold detects start/end automatically.
      'manual' — caller controls recording via start_manual() / stop_manual().
    """

    def __init__(
        self,
        mode: str = "auto",
        motion_threshold: float = 0.015,
        min_sign_frames: int = 15,
        silence_frames: int = 12,
    ):
        self.mode = mode
        self.motion_threshold = motion_threshold
        self.min_sign_frames = min_sign_frames
        self.silence_frames = silence_frames

        self._buffer: list[np.ndarray] = []
        self._recording = False
        self._silence_count = 0
        self._manual_active = False

    @property
    def is_recording(self) -> bool:
        return self._manual_active if self.mode == "manual" else self._recording

    @property
    def buffer_length(self) -> int:
        return len(self._buffer)

    def _hand_motion(self, prev: np.ndarray, curr: np.ndarray) -> float:
        h_prev, h_curr = prev[_HAND_SLICE], curr[_HAND_SLICE]
        if np.abs(h_prev).sum() == 0 or np.abs(h_curr).sum() == 0:
            return 0.0
        return float(np.abs(h_curr - h_prev).mean())

    def update(self, curr_lm: np.ndarray, prev_lm: np.ndarray) -> list[np.ndarray] | None:
        """
        Feed the latest landmark vector. Returns completed sign buffer when a
        sign ends (auto mode only), otherwise None.
        """
        if self.mode == "manual":
            if self._manual_active:
                self._buffer.append(curr_lm.copy())
            return None

        motion = self._hand_motion(prev_lm, curr_lm)

        if not self._recording:
            if motion > self.motion_threshold:
                self._recording = True
                self._buffer = [curr_lm.copy()]
                self._silence_count = 0
        else:
            self._buffer.append(curr_lm.copy())
            if motion < self.motion_threshold:
                self._silence_count += 1
                if self._silence_count >= self.silence_frames:
                    return self._flush(trim_silence=True)
            else:
                self._silence_count = 0

        return None

    def start_manual(self):
        """Call when Space is pressed."""
        self._manual_active = True
        self._buffer = []

    def stop_manual(self) -> list[np.ndarray] | None:
        """Call when Space is released. Returns buffer if long enough."""
        self._manual_active = False
        return self._flush(trim_silence=False)

    def _flush(self, trim_silence: bool) -> list[np.ndarray] | None:
        buf = self._buffer[:]
        if trim_silence and self._silence_count > 0:
            buf = buf[: -self._silence_count]
        self._buffer = []
        self._recording = False
        self._silence_count = 0
        return buf if len(buf) >= self.min_sign_frames else None

    def reset(self):
        self._buffer = []
        self._recording = False
        self._silence_count = 0
        self._manual_active = False
