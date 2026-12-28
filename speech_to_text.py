"""
SignSpeak - Speech-to-Text (Audio-to-Text) Module
=================================================

Captures spoken English from the laptop's built-in microphone (or a selected
input device) and converts it into written text using Google Speech Recognition
via the ``SpeechRecognition`` and ``PyAudio`` libraries.

Designed as a standalone, modular component of **SignSpeak – Real-Time Sign
Language Recognition & Audio Communication App** so it can run on its own or be
embedded directly into the main SignSpeak Tkinter application.

Usage (Standalone):
    python speech_to_text.py

Usage (Embedded in main SignSpeak app):
    from speech_to_text import SpeechToTextFrame, SpeechToTextEngine

    # Option A: Embed the ready-made UI panel inside any Tkinter parent widget
    stt_panel = SpeechToTextFrame(
        parent_frame,
        on_text_recognized=handle_recognized_text,
    )
    stt_panel.pack(fill="both", expand=True)

    # Option B: Use the headless engine with custom UI (e.g., Tkinter / Web / CLI)
    engine = SpeechToTextEngine(
        on_text=handle_recognized_text,
        on_status=handle_status,
        on_error=handle_error,
    )
    engine.start(language="en-US")
"""

from __future__ import annotations

import platform
import queue
import threading
import tkinter as tk
from dataclasses import dataclass
from datetime import datetime
from tkinter import messagebox, scrolledtext, ttk
from typing import Callable, List, Optional, Tuple

# SpeechRecognition is required; handle import gracefully so users see clear
# installation instructions instead of a raw traceback.
try:
    import speech_recognition as sr

    SR_IMPORT_ERROR: Optional[Exception] = None
except ImportError as exc:
    sr = None  # type: ignore[assignment]
    SR_IMPORT_ERROR = exc

# PyAudio is required by SpeechRecognition's Microphone class.
try:
    import pyaudio

    PYAUDIO_IMPORT_ERROR: Optional[Exception] = None
except ImportError as exc:
    pyaudio = None  # type: ignore[assignment]
    PYAUDIO_IMPORT_ERROR = exc


# ---------------------------------------------------------------------------
# SignSpeak visual theme (aligned with the Group 2 Prototype Document)
# ---------------------------------------------------------------------------
THEME = {
    "navy": "#0F2137",          # Primary brand header / dark accent
    "navy_light": "#1B3554",    # Hover / secondary dark surface
    "bg": "#F1F5F9",            # Soft slate application background
    "card": "#FFFFFF",          # Crisp white card surface
    "border": "#E2E8F0",        # Subtle card & input border
    "border_strong": "#CBD5E1", # Button / focus border
    "text": "#0F172A",          # Primary body text
    "text_muted": "#64748B",    # Secondary labels & hints
    "teal": "#0D9488",          # SignSpeak active module accent
    "emerald": "#059669",       # Start Recording primary CTA
    "emerald_hover": "#047857",
    "emerald_bg": "#ECFDF5",
    "red": "#DC2626",           # Stop Recording / Error indicator
    "red_hover": "#B91C1C",
    "red_bg": "#FEF2F2",
    "amber": "#D97706",         # Calibrating / No speech / Warning
    "amber_bg": "#FFFBEB",
    "blue": "#1D4ED8",          # Processing / Badge accent
    "blue_bg": "#DBEAFE",
    "slate_btn": "#1E293B",     # Secondary dark button (Copy)
    "slate_btn_hover": "#334155",
    "gray_dot": "#94A3B8",      # Idle / Stopped indicator dot
    "disabled_bg": "#CBD5E1",
    "disabled_fg": "#64748B",
}

SUPPORTED_LANGUAGES: List[Tuple[str, str]] = [
    ("English (US)", "en-US"),
    ("English (India)", "en-IN"),
    ("English (UK)", "en-GB"),
    ("English (Australia)", "en-AU"),
]


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StatusUpdate:
    """Represents a live microphone / recognition state update."""

    state: str   # "idle", "calibrating", "listening", "processing", "warning", "stopping", "stopped", "error"
    message: str


@dataclass(frozen=True)
class RecognitionError:
    """Structured error emitted by SpeechToTextEngine."""

    code: str     # "missing_dependency", "no_microphone", "permission_error", "network_error", "api_error"
    message: str


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------
def _pick_font_family() -> str:
    """Choose a clean cross-platform sans-serif font family."""
    system = platform.system()
    if system == "Windows":
        return "Segoe UI"
    if system == "Darwin":
        return "SF Pro Text"
    return "DejaVu Sans"


def _enable_windows_dpi_awareness() -> None:
    """Improve Tkinter sharpness on high-DPI Windows laptops."""
    if platform.system() != "Windows":
        return
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        try:
            import ctypes

            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def check_dependencies() -> Tuple[bool, str]:
    """Verify that SpeechRecognition and PyAudio are installed and usable."""
    missing = []
    if SR_IMPORT_ERROR is not None:
        missing.append("SpeechRecognition")
    if PYAUDIO_IMPORT_ERROR is not None:
        missing.append("PyAudio")
    if not missing:
        return True, ""

    pkg_list = ", ".join(missing)
    install_cmd = "pip install " + " ".join(missing)
    return (
        False,
        f"Missing required package(s): {pkg_list}.\n"
        f"Install them in your terminal with:\n    {install_cmd}",
    )


def list_input_microphones() -> List[Tuple[int, str]]:
    """Return available audio input devices as ``(device_index, name)`` pairs.

    Returns an empty list if PyAudio is unavailable or no microphones exist.
    """
    if sr is None or pyaudio is None:
        return []

    devices: List[Tuple[int, str]] = []
    pa = None
    try:
        pa = pyaudio.PyAudio()
        count = pa.get_device_count()
        for index in range(count):
            try:
                info = pa.get_device_info_by_index(index)
                if int(info.get("maxInputChannels", 0)) > 0:
                    name = str(info.get("name", f"Microphone {index}")).strip()
                    devices.append((index, name))
            except Exception:
                continue
    except Exception:
        return []
    finally:
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass
    return devices


# ---------------------------------------------------------------------------
# Core headless Speech-to-Text engine (thread-safe, UI-independent)
# ---------------------------------------------------------------------------
class SpeechToTextEngine:
    """Continuous Speech-to-Text engine powered by Google Speech Recognition.

    Runs microphone capture and recognition on a background daemon thread so
    calling GUIs (such as Tkinter) never freeze.

    Callbacks (invoked from the background thread — GUI consumers should
    marshal them onto the main thread using a queue or ``after()``):
        on_text(text: str)                  Called for each recognized phrase.
        on_status(update: StatusUpdate)     Called when listener state changes.
        on_error(error: RecognitionError)   Called on hardware, permission, or API errors.
    """

    def __init__(
        self,
        on_text: Optional[Callable[[str], None]] = None,
        on_status: Optional[Callable[[StatusUpdate], None]] = None,
        on_error: Optional[Callable[[RecognitionError], None]] = None,
        listen_timeout: float = 3.0,
        phrase_time_limit: float = 15.0,
        ambient_duration: float = 0.6,
        energy_threshold: int = 300,
    ) -> None:
        self._on_text = on_text
        self._on_status = on_status
        self._on_error = on_error

        self.listen_timeout = listen_timeout
        self.phrase_time_limit = phrase_time_limit
        self.ambient_duration = ambient_duration
        self.energy_threshold = energy_threshold

        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._worker: Optional[threading.Thread] = None
        self._phrases: List[str] = []
        self._last_text: str = ""
        self._is_running: bool = False

        self.recognizer = sr.Recognizer() if sr is not None else None
        if self.recognizer is not None:
            self.recognizer.energy_threshold = self.energy_threshold
            self.recognizer.dynamic_energy_threshold = True
            self.recognizer.pause_threshold = 0.8
            self.recognizer.non_speaking_duration = 0.5

    @property
    def is_listening(self) -> bool:
        """Return True while the background recognition loop is active."""
        with self._state_lock:
            return self._is_running

    @property
    def last_text(self) -> str:
        """Return the most recently recognized phrase."""
        with self._state_lock:
            return self._last_text

    def get_phrases(self) -> List[str]:
        """Return a copy of all recognized phrases since the last clear."""
        with self._state_lock:
            return list(self._phrases)

    def get_full_text(self) -> str:
        """Return all recognized speech joined as clean newline-separated text."""
        with self._state_lock:
            return "\n".join(self._phrases)

    def clear_text(self) -> None:
        """Reset stored phrases and last recognized text."""
        with self._state_lock:
            self._phrases.clear()
            self._last_text = ""

    def start(
        self,
        language: str = "en-US",
        device_index: Optional[int] = None,
    ) -> bool:
        """Start continuous speech recognition on a background thread.

        Returns True if the worker thread was started, False if already running
        or required dependencies are missing.
        """
        deps_ok, deps_message = check_dependencies()
        if not deps_ok:
            self._emit_error("missing_dependency", deps_message)
            self._emit_status("error", "Missing required audio libraries")
            return False

        with self._state_lock:
            if self._is_running:
                return False
            self._stop_event.clear()
            self._is_running = True

        self._worker = threading.Thread(
            target=self._listen_loop,
            args=(language, device_index),
            name="SignSpeak-STT-Worker",
            daemon=True,
        )
        self._worker.start()
        return True

    def stop(self) -> None:
        """Signal the background recognition loop to stop gracefully."""
        if not self.is_listening and self._worker is None:
            return
        self._stop_event.set()
        self._emit_status("stopping", "Stopping microphone...")

    def recognize_audio(self, audio_data: "sr.AudioData", language: str = "en-US") -> str:
        """Transcribe a single ``sr.AudioData`` object using Google Speech Recognition."""
        if self.recognizer is None:
            raise RuntimeError("SpeechRecognition is not installed.")
        return self.recognizer.recognize_google(audio_data, language=language).strip()

    # ------------------------------------------------------------------
    # Internal worker thread logic
    # ------------------------------------------------------------------
    def _listen_loop(self, language: str, device_index: Optional[int]) -> None:
        assert sr is not None and self.recognizer is not None
        stopped_by_error = False

        try:
            # Verify at least one input device exists before opening stream
            available_mics = list_input_microphones()
            if not available_mics:
                stopped_by_error = True
                self._emit_error(
                    "no_microphone",
                    "No microphone was detected on this laptop. "
                    "Please connect or enable a microphone and try again.",
                )
                self._emit_status("error", "No microphone detected")
                return

            if device_index is not None:
                valid_indices = {idx for idx, _ in available_mics}
                if device_index not in valid_indices:
                    device_index = None

            self._emit_status("calibrating", "Opening microphone and adjusting for background noise...")

            with sr.Microphone(device_index=device_index) as source:
                if self._stop_event.is_set():
                    return

                self.recognizer.adjust_for_ambient_noise(
                    source, duration=self.ambient_duration
                )

                while not self._stop_event.is_set():
                    self._emit_status("listening", "Listening... Speak clearly into the microphone.")

                    try:
                        audio = self.recognizer.listen(
                            source,
                            timeout=self.listen_timeout,
                            phrase_time_limit=self.phrase_time_limit,
                        )
                    except sr.WaitTimeoutError:
                        if self._stop_event.is_set():
                            break
                        self._emit_status(
                            "warning",
                            "No speech detected. Still listening — please speak into the microphone.",
                        )
                        # Brief pause prevents tight spin if user is away
                        self._stop_event.wait(0.15)
                        continue

                    if self._stop_event.is_set():
                        break

                    self._emit_status("processing", "Processing speech...")

                    try:
                        text = self.recognize_audio(audio, language=language)
                    except sr.UnknownValueError:
                        if self._stop_event.is_set():
                            break
                        self._emit_status(
                            "warning",
                            "No speech recognized. Please speak more clearly and try again.",
                        )
                        continue
                    except sr.RequestError as exc:
                        stopped_by_error = True
                        self._emit_error(
                            "network_error",
                            "Could not reach Google Speech Recognition. "
                            "Please check your internet connection and try again.\n"
                            f"Details: {exc}",
                        )
                        self._emit_status("error", "Speech service unavailable")
                        break

                    if self._stop_event.is_set():
                        break

                    if text:
                        with self._state_lock:
                            self._phrases.append(text)
                            self._last_text = text
                        self._emit_text(text)
                        self._emit_status("listening", "Speech recognized! Continue speaking or press Stop.")
                    else:
                        self._emit_status("warning", "No speech detected. Please try again.")

        except PermissionError as exc:
            stopped_by_error = True
            self._emit_error(
                "permission_error",
                "Microphone permission was denied.\n"
                "On Windows: Open Settings → Privacy & security → Microphone, "
                "enable microphone access for desktop apps / VS Code, and try again.\n"
                f"Details: {exc}",
            )
            self._emit_status("error", "Microphone permission denied")
        except AttributeError as exc:
            stopped_by_error = True
            self._emit_error(
                "missing_dependency",
                "PyAudio could not initialize the microphone interface. "
                "Make sure PyAudio is installed for this Python interpreter.\n"
                "Run: pip install PyAudio\n"
                f"Details: {exc}",
            )
            self._emit_status("error", "PyAudio initialization failed")
        except OSError as exc:
            stopped_by_error = True
            err_msg = str(exc).lower()
            if "permission" in err_msg or "denied" in err_msg or "access" in err_msg:
                code = "permission_error"
                msg = (
                    "Microphone access is blocked or already in use by another app.\n"
                    "On Windows: Check Settings → Privacy & security → Microphone "
                    "and close other apps using the mic.\n"
                    f"Details: {exc}"
                )
                status_text = "Microphone access denied"
            elif "no default input" in err_msg or "invalid input" in err_msg or "device" in err_msg:
                code = "no_microphone"
                msg = (
                    "The selected microphone could not be opened or was disconnected.\n"
                    "Please check your laptop audio input settings and try again.\n"
                    f"Details: {exc}"
                )
                status_text = "Microphone connection error"
            else:
                code = "permission_error"
                msg = (
                    "Unable to access the laptop microphone. "
                    "Check microphone permissions and ensure it is connected.\n"
                    f"Details: {exc}"
                )
                status_text = "Microphone error"
            self._emit_error(code, msg)
            self._emit_status("error", status_text)
        except Exception as exc:
            stopped_by_error = True
            self._emit_error(
                "api_error",
                f"An unexpected error occurred during speech recognition:\n{exc}",
            )
            self._emit_status("error", "Unexpected recognition error")
        finally:
            with self._state_lock:
                self._is_running = False
                self._stop_event.clear()
            if not stopped_by_error:
                self._emit_status("stopped", "Microphone stopped. Click Start Recording to resume.")

    def _emit_text(self, text: str) -> None:
        if self._on_text is not None:
            self._on_text(text)

    def _emit_status(self, state: str, message: str) -> None:
        if self._on_status is not None:
            self._on_status(StatusUpdate(state=state, message=message))

    def _emit_error(self, code: str, message: str) -> None:
        if self._on_error is not None:
            self._on_error(RecognitionError(code=code, message=message))


# ---------------------------------------------------------------------------
# Reusable Tkinter UI Frame (embeddable into the main SignSpeak app)
# ---------------------------------------------------------------------------
class SpeechToTextFrame(tk.Frame):
    """Modern SignSpeak Speech-to-Text UI panel.

    Can be embedded inside any Tkinter container (``tk.Tk``, ``tk.Toplevel``,
    ``tk.Frame``, or ``ttk.Notebook`` tab) for seamless integration with the
    Sign-to-Text and Text-to-Speech modules.
    """

    _PLACEHOLDER = "Your recognized speech will appear here when you start recording..."

    def __init__(
        self,
        master: tk.Misc,
        on_text_recognized: Optional[Callable[[str], None]] = None,
        show_header: bool = True,
        engine: Optional[SpeechToTextEngine] = None,
        **kwargs,
    ) -> None:
        super().__init__(master, bg=THEME["bg"], **kwargs)

        self._external_on_text = on_text_recognized
        self._font = _pick_font_family()
        self._event_queue: "queue.Queue[Tuple[str, object]]" = queue.Queue()
        self._has_content = False
        self._phrase_count = 0
        self._pulse_step = 0
        self._pulse_active = False
        self._current_status_state = "idle"
        self._copy_reset_after_id: Optional[str] = None
        self._poll_after_id: Optional[str] = None
        self._pulse_after_id: Optional[str] = None
        self._mic_map: dict[str, Optional[int]] = {}
        self._lang_map: dict[str, str] = {label: code for label, code in SUPPORTED_LANGUAGES}

        # Wire core engine callbacks through a thread-safe queue
        self.engine = engine or SpeechToTextEngine(
            on_text=lambda text: self._event_queue.put(("text", text)),
            on_status=lambda status: self._event_queue.put(("status", status)),
            on_error=lambda err: self._event_queue.put(("error", err)),
        )
        # If a custom engine was passed without callbacks, avoid overwriting silently
        if engine is not None:
            if engine._on_text is None:
                engine._on_text = lambda text: self._event_queue.put(("text", text))
            if engine._on_status is None:
                engine._on_status = lambda status: self._event_queue.put(("status", status))
            if engine._on_error is None:
                engine._on_error = lambda err: self._event_queue.put(("error", err))

        self._build_styles()
        self._build_ui(show_header=show_header)
        self._refresh_microphones()
        self._check_startup_dependencies()

        self._poll_after_id = self.after(50, self._poll_events)
        self._pulse_after_id = self.after(140, self._animate_pulse)

    # ------------------------------------------------------------------
    # Styling & Layout
    # ------------------------------------------------------------------
    def _build_styles(self) -> None:
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        style.configure(
            "SignSpeak.TCombobox",
            fieldbackground=THEME["card"],
            background=THEME["card"],
            foreground=THEME["text"],
            bordercolor=THEME["border"],
            lightcolor=THEME["border"],
            darkcolor=THEME["border"],
            padding=6,
            font=(self._font, 10),
        )
        style.map(
            "SignSpeak.TCombobox",
            fieldbackground=[("readonly", THEME["card"])],
            foreground=[("readonly", THEME["text"])],
            bordercolor=[("focus", THEME["teal"])],
        )

    def _build_ui(self, show_header: bool) -> None:
        if show_header:
            self._build_header()

        body = tk.Frame(self, bg=THEME["bg"])
        body.pack(fill="both", expand=True, padx=24, pady=20)
        body.columnconfigure(0, weight=1)
        body.rowconfigure(2, weight=1)

        self._build_status_card(body)
        self._build_latest_banner(body)
        self._build_transcript_card(body)
        self._build_controls_bar(body)

    def _build_header(self) -> None:
        header = tk.Frame(self, bg=THEME["navy"], height=78)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        inner = tk.Frame(header, bg=THEME["navy"])
        inner.pack(fill="both", expand=True, padx=24)

        left = tk.Frame(inner, bg=THEME["navy"])
        left.pack(side="left", anchor="center", pady=14)

        # Rounded-style logo badge ("SL") matching the prototype document
        logo_box = tk.Frame(left, bg=THEME["teal"], width=44, height=44)
        logo_box.pack(side="left", padx=(0, 14))
        logo_box.pack_propagate(False)
        tk.Label(
            logo_box,
            text="SL",
            bg=THEME["teal"],
            fg="#FFFFFF",
            font=(self._font, 14, "bold"),
        ).pack(expand=True)

        title_stack = tk.Frame(left, bg=THEME["navy"])
        title_stack.pack(side="left")

        title_row = tk.Frame(title_stack, bg=THEME["navy"])
        title_row.pack(anchor="w")

        tk.Label(
            title_row,
            text="SignSpeak",
            bg=THEME["navy"],
            fg="#FFFFFF",
            font=(self._font, 17, "bold"),
        ).pack(side="left")

        tk.Label(
            title_row,
            text="  |  Speech-to-Text Module",
            bg=THEME["navy"],
            fg="#99F6E4",
            font=(self._font, 13, "normal"),
        ).pack(side="left", pady=(2, 0))

        tk.Label(
            title_stack,
            text="Real-Time Sign Language Recognition & Audio Communication App",
            bg=THEME["navy"],
            fg="#CBD5E1",
            font=(self._font, 9),
        ).pack(anchor="w")

        # Right module pill badge
        pill = tk.Label(
            inner,
            text="AUDIO  →  TEXT",
            bg=THEME["blue_bg"],
            fg=THEME["blue"],
            font=(self._font, 8, "bold"),
            padx=12,
            pady=5,
        )
        pill.pack(side="right", anchor="center")

    def _build_status_card(self, parent: tk.Frame) -> None:
        card = tk.Frame(
            parent,
            bg=THEME["card"],
            highlightbackground=THEME["border"],
            highlightthickness=1,
        )
        card.grid(row=0, column=0, sticky="ew", pady=(0, 14))
        card.columnconfigure(0, weight=1)

        top_row = tk.Frame(card, bg=THEME["card"])
        top_row.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 10))

        # Status indicator dot + text
        status_left = tk.Frame(top_row, bg=THEME["card"])
        status_left.pack(side="left", fill="x", expand=True)

        self._status_canvas = tk.Canvas(
            status_left,
            width=18,
            height=18,
            bg=THEME["card"],
            highlightthickness=0,
        )
        self._status_canvas.pack(side="left", padx=(0, 8))
        self._status_dot = self._status_canvas.create_oval(
            3, 3, 15, 15, fill=THEME["gray_dot"], outline=""
        )

        self._status_label = tk.Label(
            status_left,
            text="Microphone: Ready",
            bg=THEME["card"],
            fg=THEME["text"],
            font=(self._font, 11, "bold"),
        )
        self._status_label.pack(side="left")

        self._status_badge = tk.Label(
            status_left,
            text="IDLE",
            bg=THEME["bg"],
            fg=THEME["text_muted"],
            font=(self._font, 8, "bold"),
            padx=8,
            pady=2,
        )
        self._status_badge.pack(side="left", padx=(10, 0))

        # Subtle activity indicator bars on right side of status row
        self._wave_canvas = tk.Canvas(
            top_row,
            width=66,
            height=22,
            bg=THEME["card"],
            highlightthickness=0,
        )
        self._wave_canvas.pack(side="right")
        self._wave_bars: List[int] = []
        for i in range(6):
            x0 = 6 + i * 10
            bar = self._wave_canvas.create_rectangle(
                x0, 9, x0 + 5, 13, fill=THEME["border_strong"], outline=""
            )
            self._wave_bars.append(bar)

        # Divider
        tk.Frame(card, bg=THEME["border"], height=1).grid(
            row=1, column=0, sticky="ew", padx=18
        )

        # Device & language selector row + message banner
        settings_row = tk.Frame(card, bg=THEME["card"])
        settings_row.grid(row=2, column=0, sticky="ew", padx=18, pady=(10, 12))

        tk.Label(
            settings_row,
            text="Microphone:",
            bg=THEME["card"],
            fg=THEME["text_muted"],
            font=(self._font, 9, "bold"),
        ).pack(side="left", padx=(0, 6))

        self._mic_var = tk.StringVar(value="Default System Microphone")
        self._mic_combo = ttk.Combobox(
            settings_row,
            textvariable=self._mic_var,
            state="readonly",
            width=30,
            style="SignSpeak.TCombobox",
        )
        self._mic_combo.pack(side="left", padx=(0, 8))

        self._refresh_btn = tk.Button(
            settings_row,
            text="↻",
            command=self._refresh_microphones,
            bg=THEME["bg"],
            fg=THEME["text"],
            activebackground=THEME["border"],
            activeforeground=THEME["text"],
            relief="flat",
            bd=0,
            font=(self._font, 11, "bold"),
            padx=8,
            pady=3,
            cursor="hand2",
        )
        self._refresh_btn.pack(side="left", padx=(0, 18))

        tk.Label(
            settings_row,
            text="Language:",
            bg=THEME["card"],
            fg=THEME["text_muted"],
            font=(self._font, 9, "bold"),
        ).pack(side="left", padx=(0, 6))

        self._lang_var = tk.StringVar(value=SUPPORTED_LANGUAGES[0][0])
        self._lang_combo = ttk.Combobox(
            settings_row,
            textvariable=self._lang_var,
            values=[label for label, _ in SUPPORTED_LANGUAGES],
            state="readonly",
            width=18,
            style="SignSpeak.TCombobox",
        )
        self._lang_combo.pack(side="left")

        # Live hint / feedback bar
        self._message_bar = tk.Frame(card, bg=THEME["bg"])
        self._message_bar.grid(row=3, column=0, sticky="ew")

        self._message_label = tk.Label(
            self._message_bar,
            text="Click 'Start Recording' and speak into your laptop microphone.",
            bg=THEME["bg"],
            fg=THEME["text_muted"],
            font=(self._font, 9),
            anchor="w",
            justify="left",
            wraplength=760,
            padx=18,
            pady=8,
        )
        self._message_label.pack(fill="x")

    def _build_latest_banner(self, parent: tk.Frame) -> None:
        banner = tk.Frame(
            parent,
            bg=THEME["card"],
            highlightbackground=THEME["border"],
            highlightthickness=1,
        )
        banner.grid(row=1, column=0, sticky="ew", pady=(0, 14))

        accent = tk.Frame(banner, bg=THEME["teal"], width=5)
        accent.pack(side="left", fill="y")

        content = tk.Frame(banner, bg=THEME["card"])
        content.pack(side="left", fill="both", expand=True, padx=16, pady=12)

        tk.Label(
            content,
            text="LATEST OUTPUT",
            bg=THEME["card"],
            fg=THEME["teal"],
            font=(self._font, 8, "bold"),
        ).pack(anchor="w")

        self._latest_label = tk.Label(
            content,
            text="Recognized Speech: —",
            bg=THEME["card"],
            fg=THEME["text"],
            font=(self._font, 13, "bold"),
            anchor="w",
            justify="left",
            wraplength=740,
        )
        self._latest_label.pack(anchor="w", fill="x", pady=(2, 0))

    def _build_transcript_card(self, parent: tk.Frame) -> None:
        card = tk.Frame(
            parent,
            bg=THEME["card"],
            highlightbackground=THEME["border"],
            highlightthickness=1,
        )
        card.grid(row=2, column=0, sticky="nsew", pady=(0, 14))
        card.columnconfigure(0, weight=1)
        card.rowconfigure(1, weight=1)

        head = tk.Frame(card, bg=THEME["card"])
        head.grid(row=0, column=0, sticky="ew", padx=18, pady=(12, 8))

        tk.Label(
            head,
            text="RECOGNIZED SPEECH TRANSCRIPT",
            bg=THEME["card"],
            fg=THEME["text_muted"],
            font=(self._font, 9, "bold"),
        ).pack(side="left")

        self._stats_label = tk.Label(
            head,
            text="0 phrases  •  0 words",
            bg=THEME["card"],
            fg=THEME["text_muted"],
            font=(self._font, 9),
        )
        self._stats_label.pack(side="right")

        text_container = tk.Frame(
            card,
            bg="#F8FAFC",
            highlightbackground=THEME["border"],
            highlightthickness=1,
        )
        text_container.grid(row=1, column=0, sticky="nsew", padx=18, pady=(0, 16))
        text_container.columnconfigure(0, weight=1)
        text_container.rowconfigure(0, weight=1)

        self._text_area = scrolledtext.ScrolledText(
            text_container,
            wrap=tk.WORD,
            font=(self._font, 12),
            bg="#F8FAFC",
            fg=THEME["text_muted"],
            insertbackground=THEME["text"],
            selectbackground=THEME["blue_bg"],
            selectforeground=THEME["text"],
            relief="flat",
            bd=0,
            padx=14,
            pady=12,
            height=9,
            spacing2=4,
            spacing3=6,
        )
        self._text_area.grid(row=0, column=0, sticky="nsew")
        self._show_placeholder()

    def _build_controls_bar(self, parent: tk.Frame) -> None:
        controls = tk.Frame(parent, bg=THEME["bg"])
        controls.grid(row=3, column=0, sticky="ew")

        left = tk.Frame(controls, bg=THEME["bg"])
        left.pack(side="left")

        right = tk.Frame(controls, bg=THEME["bg"])
        right.pack(side="right")

        self._start_btn = self._make_button(
            left,
            text="●  Start Recording",
            command=self.start_recording,
            bg=THEME["emerald"],
            fg="#FFFFFF",
            hover_bg=THEME["emerald_hover"],
            width=18,
        )
        self._start_btn.pack(side="left", padx=(0, 10))

        self._stop_btn = self._make_button(
            left,
            text="■  Stop Recording",
            command=self.stop_recording,
            bg=THEME["red"],
            fg="#FFFFFF",
            hover_bg=THEME["red_hover"],
            width=18,
            state="disabled",
        )
        self._stop_btn.pack(side="left")

        self._copy_btn = self._make_button(
            right,
            text="Copy Text",
            command=self.copy_text,
            bg=THEME["slate_btn"],
            fg="#FFFFFF",
            hover_bg=THEME["slate_btn_hover"],
            width=13,
        )
        self._copy_btn.pack(side="left", padx=(0, 10))

        self._clear_btn = self._make_button(
            right,
            text="Clear Text",
            command=self.clear_text,
            bg=THEME["card"],
            fg=THEME["text"],
            hover_bg=THEME["border"],
            width=13,
            border_color=THEME["border_strong"],
        )
        self._clear_btn.pack(side="left")

    def _make_button(
        self,
        parent: tk.Misc,
        text: str,
        command: Callable[[], None],
        bg: str,
        fg: str,
        hover_bg: str,
        width: int = 14,
        state: str = "normal",
        border_color: Optional[str] = None,
    ) -> tk.Button:
        btn = tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg if state == "normal" else THEME["disabled_bg"],
            fg=fg if state == "normal" else THEME["disabled_fg"],
            activebackground=hover_bg,
            activeforeground=fg,
            disabledforeground=THEME["disabled_fg"],
            font=(self._font, 10, "bold"),
            relief="flat",
            bd=0,
            highlightthickness=1 if border_color else 0,
            highlightbackground=border_color or bg,
            padx=16,
            pady=10,
            width=width,
            cursor="hand2" if state == "normal" else "arrow",
            state=state,
        )
        btn._normal_bg = bg  # type: ignore[attr-defined]
        btn._normal_fg = fg  # type: ignore[attr-defined]
        btn._hover_bg = hover_bg  # type: ignore[attr-defined]

        def on_enter(_event: tk.Event) -> None:
            if str(btn["state"]) == "normal":
                btn.configure(bg=hover_bg)

        def on_leave(_event: tk.Event) -> None:
            if str(btn["state"]) == "normal":
                btn.configure(bg=bg)

        btn.bind("<Enter>", on_enter)
        btn.bind("<Leave>", on_leave)
        return btn

    def _set_button_enabled(self, btn: tk.Button, enabled: bool) -> None:
        if enabled:
            btn.configure(
                state="normal",
                bg=btn._normal_bg,  # type: ignore[attr-defined]
                fg=btn._normal_fg,  # type: ignore[attr-defined]
                cursor="hand2",
            )
        else:
            btn.configure(
                state="disabled",
                bg=THEME["disabled_bg"],
                fg=THEME["disabled_fg"],
                cursor="arrow",
            )

    # ------------------------------------------------------------------
    # Public actions (also usable programmatically by main SignSpeak app)
    # ------------------------------------------------------------------
    def start_recording(self) -> None:
        """Start continuous microphone capture and speech recognition."""
        deps_ok, deps_message = check_dependencies()
        if not deps_ok:
            self._apply_status(StatusUpdate("error", "Missing required packages"))
            messagebox.showerror("SignSpeak — Missing Dependencies", deps_message, parent=self)
            return

        language_code = self._lang_map.get(self._lang_var.get(), "en-US")
        device_index = self._mic_map.get(self._mic_var.get(), None)

        started = self.engine.start(language=language_code, device_index=device_index)
        if started:
            self._set_button_enabled(self._start_btn, False)
            self._set_button_enabled(self._stop_btn, True)
            self._mic_combo.configure(state="disabled")
            self._lang_combo.configure(state="disabled")
            self._refresh_btn.configure(state="disabled")
            self._apply_status(
                StatusUpdate("calibrating", "Starting microphone and preparing recognition...")
            )

    def stop_recording(self) -> None:
        """Stop microphone recording gracefully."""
        if not self.engine.is_listening:
            return
        self._set_button_enabled(self._stop_btn, False)
        self.engine.stop()

    def clear_text(self) -> None:
        """Clear all recognized text from both the engine and UI."""
        self.engine.clear_text()
        self._has_content = False
        self._phrase_count = 0
        self._latest_label.configure(text="Recognized Speech: —")
        self._show_placeholder()
        self._update_stats()
        self._set_message("Transcript cleared.", THEME["bg"], THEME["text_muted"])

    def copy_text(self) -> None:
        """Copy recognized text to the system clipboard."""
        text = self.get_recognized_text().strip()
        if not text:
            self._set_message(
                "Nothing to copy yet. Record some speech first.",
                THEME["amber_bg"],
                THEME["amber"],
            )
            return

        self.clipboard_clear()
        self.clipboard_append(text)
        self.update_idletasks()

        self._copy_btn.configure(text="✓  Copied!")
        self._set_message(
            "Recognized speech copied to clipboard.",
            THEME["emerald_bg"],
            THEME["emerald"],
        )
        if self._copy_reset_after_id is not None:
            self.after_cancel(self._copy_reset_after_id)
        self._copy_reset_after_id = self.after(1800, self._reset_copy_button)

    def get_recognized_text(self) -> str:
        """Return the current text inside the transcript area (excluding placeholder)."""
        if not self._has_content:
            return ""
        return self._text_area.get("1.0", "end-1c").strip()

    def shutdown(self) -> None:
        """Cleanly stop threads and cancel scheduled Tkinter callbacks."""
        self.engine.stop()
        for attr in ("_poll_after_id", "_pulse_after_id", "_copy_reset_after_id"):
            after_id = getattr(self, attr, None)
            if after_id is not None:
                try:
                    self.after_cancel(after_id)
                except tk.TclError:
                    pass
                setattr(self, attr, None)

    # ------------------------------------------------------------------
    # Internal UI state updates
    # ------------------------------------------------------------------
    def _reset_copy_button(self) -> None:
        self._copy_reset_after_id = None
        try:
            self._copy_btn.configure(text="Copy Text")
        except tk.TclError:
            pass

    def _show_placeholder(self) -> None:
        self._text_area.configure(state="normal", fg=THEME["text_muted"])
        self._text_area.delete("1.0", tk.END)
        self._text_area.insert("1.0", self._PLACEHOLDER)

    def _append_recognized_text(self, text: str) -> None:
        if not self._has_content:
            self._text_area.delete("1.0", tk.END)
            self._text_area.configure(fg=THEME["text"])
            self._has_content = True
        else:
            self._text_area.insert(tk.END, "\n")

        self._text_area.insert(tk.END, text)
        self._text_area.see(tk.END)

        self._phrase_count += 1
        self._latest_label.configure(text=f"Recognized Speech: {text}")
        self._update_stats()

        # Notify main SignSpeak application if integrated
        if self._external_on_text is not None:
            self._external_on_text(text)

    def _update_stats(self) -> None:
        full = self.get_recognized_text()
        word_count = len(full.split()) if full else 0
        phrase_word = "phrase" if self._phrase_count == 1 else "phrases"
        word_label = "word" if word_count == 1 else "words"
        self._stats_label.configure(
            text=f"{self._phrase_count} {phrase_word}  •  {word_count} {word_label}"
        )

    def _set_message(self, message: str, bg: str, fg: str) -> None:
        self._message_bar.configure(bg=bg)
        self._message_label.configure(text=message, bg=bg, fg=fg)

    def _apply_status(self, status: StatusUpdate) -> None:
        state = status.state
        self._current_status_state = state

        mapping = {
            "idle": ("Microphone: Ready", "IDLE", THEME["gray_dot"], THEME["bg"], THEME["text_muted"], False),
            "calibrating": ("Microphone: Calibrating", "SETUP", THEME["amber"], THEME["amber_bg"], THEME["amber"], True),
            "listening": ("Microphone: Listening", "LIVE", THEME["emerald"], THEME["emerald_bg"], THEME["emerald"], True),
            "processing": ("Microphone: Processing", "WORKING", THEME["blue"], THEME["blue_bg"], THEME["blue"], True),
            "warning": ("Microphone: Listening", "NO SPEECH", THEME["amber"], THEME["amber_bg"], THEME["amber"], True),
            "stopping": ("Microphone: Stopping", "STOPPING", THEME["amber"], THEME["amber_bg"], THEME["amber"], False),
            "stopped": ("Microphone: Stopped", "STOPPED", THEME["gray_dot"], THEME["bg"], THEME["text_muted"], False),
            "error": ("Microphone: Error", "ERROR", THEME["red"], THEME["red_bg"], THEME["red"], False),
        }

        title, badge, dot_color, msg_bg, msg_fg, pulse = mapping.get(
            state,
            ("Microphone: Ready", "IDLE", THEME["gray_dot"], THEME["bg"], THEME["text_muted"], False),
        )

        self._pulse_active = pulse
        self._status_label.configure(text=title)
        self._status_canvas.itemconfigure(self._status_dot, fill=dot_color)
        self._status_badge.configure(text=badge, bg=msg_bg, fg=msg_fg)
        self._set_message(status.message, msg_bg, msg_fg)

        if state in ("stopped", "error", "idle"):
            self._set_button_enabled(self._start_btn, True)
            self._set_button_enabled(self._stop_btn, False)
            self._mic_combo.configure(state="readonly")
            self._lang_combo.configure(state="readonly")
            self._refresh_btn.configure(state="normal")
            self._reset_wave_bars()

    def _refresh_microphones(self) -> None:
        self._mic_map = {"Default System Microphone": None}
        labels = ["Default System Microphone"]

        for index, name in list_input_microphones():
            label = f"{name} (#{index})"
            self._mic_map[label] = index
            labels.append(label)

        self._mic_combo.configure(values=labels)
        if self._mic_var.get() not in self._mic_map:
            self._mic_var.set(labels[0])

    def _check_startup_dependencies(self) -> None:
        deps_ok, deps_message = check_dependencies()
        if not deps_ok:
            self._apply_status(StatusUpdate("error", deps_message.replace("\n", " ")))

    def _poll_events(self) -> None:
        try:
            while True:
                kind, payload = self._event_queue.get_nowait()
                if kind == "text":
                    self._append_recognized_text(str(payload))
                elif kind == "status" and isinstance(payload, StatusUpdate):
                    self._apply_status(payload)
                elif kind == "error" and isinstance(payload, RecognitionError):
                    self._handle_error(payload)
        except queue.Empty:
            pass

        self._poll_after_id = self.after(50, self._poll_events)

    def _handle_error(self, error: RecognitionError) -> None:
        self._set_button_enabled(self._start_btn, True)
        self._set_button_enabled(self._stop_btn, False)
        self._mic_combo.configure(state="readonly")
        self._lang_combo.configure(state="readonly")
        self._refresh_btn.configure(state="normal")
        self._set_message(error.message.replace("\n", " "), THEME["red_bg"], THEME["red"])

        titles = {
            "missing_dependency": "Missing Audio Dependencies",
            "no_microphone": "Microphone Not Found",
            "permission_error": "Microphone Access Error",
            "network_error": "Speech Recognition Connection Error",
            "api_error": "Speech Recognition Error",
        }
        messagebox.showerror(
            f"SignSpeak — {titles.get(error.code, 'Error')}",
            error.message,
            parent=self,
        )

    def _reset_wave_bars(self) -> None:
        for i, bar in enumerate(self._wave_bars):
            x0 = 6 + i * 10
            self._wave_canvas.coords(bar, x0, 9, x0 + 5, 13)
            self._wave_canvas.itemconfigure(bar, fill=THEME["border_strong"])

    def _animate_pulse(self) -> None:
        if self._pulse_active:
            color = THEME["emerald"] if self._current_status_state == "listening" else (
                THEME["blue"] if self._current_status_state == "processing" else THEME["amber"]
            )
            self._pulse_step = (self._pulse_step + 1) % 6
            heights = [3, 6, 9, 6, 4, 3]
            for i, bar in enumerate(self._wave_bars):
                x0 = 6 + i * 10
                h = heights[(i + self._pulse_step) % len(heights)]
                self._wave_canvas.coords(bar, x0, 11 - h, x0 + 5, 11 + h)
                self._wave_canvas.itemconfigure(bar, fill=color)

        self._pulse_after_id = self.after(140, self._animate_pulse)


# ---------------------------------------------------------------------------
# Standalone Application Window
# ---------------------------------------------------------------------------
class SpeechToTextApp:
    """Standalone desktop window hosting the SignSpeak Speech-to-Text module."""

    def __init__(self, root: Optional[tk.Tk] = None) -> None:
        _enable_windows_dpi_awareness()
        self.root = root or tk.Tk()
        self.root.title("SignSpeak — Speech-to-Text Module")
        self.root.geometry("860x645")
        self.root.minsize(720, 540)
        self.root.configure(bg=THEME["bg"])

        # Pack footer first so expanding panel never pushes it off-screen
        footer = tk.Frame(self.root, bg=THEME["bg"])
        footer.pack(fill="x", side="bottom", padx=24, pady=(0, 12))
        tk.Label(
            footer,
            text="SignSpeak  •  Group 2 College Project  •  Speech-to-Text Module (Google Speech Recognition)",
            bg=THEME["bg"],
            fg=THEME["text_muted"],
            font=(_pick_font_family(), 8),
        ).pack(side="left")

        timestamp = datetime.now().strftime("%Y")
        tk.Label(
            footer,
            text=f"© {timestamp} SignSpeak",
            bg=THEME["bg"],
            fg=THEME["text_muted"],
            font=(_pick_font_family(), 8),
        ).pack(side="right")

        self.panel = SpeechToTextFrame(self.root, show_header=True)
        self.panel.pack(fill="both", expand=True)

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self) -> None:
        self.panel.shutdown()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    """Launch the standalone SignSpeak Speech-to-Text desktop app."""
    app = SpeechToTextApp()
    app.run()


if __name__ == "__main__":
    main()
