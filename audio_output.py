import time
import pyttsx3


class AudioSpeaker:
    def __init__(self, rate: int = 175, enabled: bool = True, cooldown_sec: float = 2.0) -> None:
        self.rate = rate
        self.enabled = enabled
        self.cooldown_sec = cooldown_sec
        self._last_spoken_text: str | None = None
        self._last_spoken_at: float = 0.0

    def speak(self, text: str, force: bool = False) -> None:
        cleaned = (text or "").strip()
        if not self.enabled or not cleaned:
            return

        now = time.monotonic()
        if not force and cleaned == self._last_spoken_text and (now - self._last_spoken_at) < self.cooldown_sec:
            return

        engine = pyttsx3.init()
        engine.setProperty("rate", self.rate)
        engine.say(cleaned)
        engine.runAndWait()
        engine.stop()

        self._last_spoken_text = cleaned
        self._last_spoken_at = now


def speak_text(text: str, rate: int = 175) -> None:
    AudioSpeaker(rate=rate, cooldown_sec=0.0).speak(text, force=True)


def interactive_console() -> None:
    speaker = AudioSpeaker(rate=175, cooldown_sec=0.0)
    print("Type text to hear it aloud. Type 'quit' or press Enter on an empty line to exit.")
    while True:
        user_text = input("> ").strip()
        if not user_text or user_text.lower() in {"quit", "exit"}:
            break
        speaker.speak(user_text, force=True)


if __name__ == "__main__":
    interactive_console()