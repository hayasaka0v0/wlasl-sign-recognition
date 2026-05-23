from __future__ import annotations

from PyQt6.QtCore import QThread, pyqtSignal


class GeminiThread(QThread):
    result_ready = pyqtSignal(str)
    error = pyqtSignal(str)

    def __init__(self, words: list[str], api_key: str):
        super().__init__()
        self.words = words
        self.api_key = api_key

    def run(self):
        try:
            from google import genai

            client = genai.Client(api_key=self.api_key)
            prompt = (
                "These are individual ASL sign glosses detected in sequence: "
                f"{', '.join(self.words)}.\n"
                "Convert them into a natural, grammatically correct English sentence "
                "or sentences. Output only the sentence(s), nothing else."
            )
            response = client.models.generate_content(
                model="gemini-2.0-flash",
                contents=prompt,
            )
            self.result_ready.emit(response.text.strip())
        except Exception as e:
            self.error.emit(str(e))
