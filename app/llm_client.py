from __future__ import annotations

from PyQt6.QtCore import QThread, pyqtSignal

# Supported providers. Keys are the internal ID used throughout the app.
PROVIDERS: dict[str, dict] = {
    "gemini":   {"name": "Google Gemini", "model": "gemini-2.0-flash"},
    "deepseek": {"name": "DeepSeek",      "model": "deepseek-chat",   "base_url": "https://api.deepseek.com"},
    "openai":   {"name": "OpenAI",        "model": "gpt-4o-mini",     "base_url": "https://api.openai.com/v1"},
}

_PROMPT = (
    "These are individual ASL sign glosses detected in sequence: {words}.\n"
    "Convert them into a natural, grammatically correct English sentence or sentences. "
    "The words may be in topic-comment order without articles or 'be' verbs. Prefer using pronoun 'I'"
    "Output only the sentence(s), nothing else."
)


def _call_gemini(api_key: str, prompt: str) -> str:
    from google import genai
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=PROVIDERS["gemini"]["model"],
        contents=prompt,
    )
    return response.text.strip()


def _call_openai_compat(provider: str, api_key: str, prompt: str) -> str:
    from openai import OpenAI
    cfg = PROVIDERS[provider]
    client = OpenAI(api_key=api_key, base_url=cfg["base_url"])
    response = client.chat.completions.create(
        model=cfg["model"],
        messages=[{"role": "user", "content": prompt}],
    )
    return response.choices[0].message.content.strip()


class LLMThread(QThread):
    result_ready = pyqtSignal(str)
    error        = pyqtSignal(str)

    def __init__(self, words: list[str], provider: str, api_key: str):
        super().__init__()
        self.words    = words
        self.provider = provider
        self.api_key  = api_key

    def run(self):
        try:
            prompt = _PROMPT.format(words=", ".join(self.words))
            if self.provider == "gemini":
                text = _call_gemini(self.api_key, prompt)
            elif self.provider in ("deepseek", "openai"):
                text = _call_openai_compat(self.provider, self.api_key, prompt)
            else:
                raise ValueError(f"Unknown provider: {self.provider!r}")
            self.result_ready.emit(text)
        except Exception as e:
            self.error.emit(str(e))
