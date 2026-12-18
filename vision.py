import asyncio
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import webbrowser
from datetime import datetime

import cv2
import numpy as np
from google import genai
import sounddevice as sd            # microphone + speakers (prebuilt wheels, no compiler needed)
import speech_recognition as sr

try:
    import edge_tts          # natural neural voices (needs internet)
    HAS_EDGE = True
except Exception:
    HAS_EDGE = False


# ==================== CONFIG ==================== #
ASSISTANT_NAME = "Vision"
CREATOR_NAME = "Omer Abdullah"
GEMINI_MODEL = "gemini-3.5-flash-lite"  # optimized for quick everyday replies
MEMORY_FILE = "memory.json"
CONTACTS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "contacts.json")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(tempfile.gettempdir(), "vision_state.txt")   # interface.py reads this
INTERFACE_PATH = os.path.join(SCRIPT_DIR, "interface.py")
INTERFACE_ARGS = []                   # e.g. ["--hd"] for Full HD, ["--sd"] for lighter/faster

# ---- Voice ----
TTS_ENGINE = "edge"                     # Natural online voice; falls back to Windows speech if unavailable
EDGE_VOICE = "en-IN-PrabhatNeural"       # Indian English neural voice
EDGE_RATE = "-12%"
EDGE_PITCH = "-18Hz"
EDGE_VOLUME = "+50%"
PLAY_VOLUME = 2.5                     # playback multiplier for Edge TTS
ULTRON_EFFECT = False                 # optional audio effect when SoX is installed
ULTRON_FX = ["compand", "0.02,0.2", "6:-70,-60,-20", "-5", "-90", "0.1",
             "pitch", "-80",
             "chorus", "0.7", "0.9", "55", "0.4", "0.25", "2", "-t",
             "equalizer", "2800", "1.0q", "+3",
             "bass", "+3",
             "pad", "0", "0.5",
             "reverb", "20", "50", "60",
             "norm", "-0.5"]
SOX_PATH = shutil.which("sox")
VOICE_CANDIDATES = ["Ralph", "Daniel", "Alex", "Fred"]   # macOS fallback voices
VOICE_RATE = 150

# ---- Double clap ----
CLAP_THRESHOLD = 2000
CLAP_MIN_INTERVAL = 0.1
CLAP_MAX_INTERVAL = 0.8
CLAP_DEBOUNCE = 0.05
AUDIO_CHUNK = 1024
AUDIO_RATE = 44100
AUDIO_CHANNELS = 1
SPEECH_RATE = 16000                   # sample rate used for speech recognition

# ---- Listening ----
WAKE_LISTEN_TIMEOUT = 3
WAKE_PHRASE_TIME = 3
COMMAND_LISTEN_TIMEOUT = 5
COMMAND_PHRASE_TIME = 8
MAX_AUDIO_FAILURES = 3
CALIBRATION_INTERVAL = 120
WAKE_PHRASES = ["hi vision", "hi visions", "hey vision", "hey visions", "hello vision", "a vision", "hey vishon", "hey vizhan"]

# ==================== STATE ==================== #
conversation_mode = False
clap_trigger_event = threading.Event()
clap_listener_stop = threading.Event()
audio_lock = threading.Lock()
audio_failure_count = 0
last_calibration_time = 0
interface_proc = None


def pick_voice():
    try:
        out = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=5).stdout
        for name in VOICE_CANDIDATES:
            if re.search(rf"^{re.escape(name)}\s", out, re.MULTILINE):
                return name
    except Exception:
        pass
    return None


VOICE = pick_voice()


def set_speaking(flag):
    """Tell the interface whether Vision is speaking (interface turns red)."""
    try:
        with open(STATE_FILE, "w") as f:
            f.write("speaking" if flag else "idle")
    except Exception:
        pass


set_speaking(False)

# ==================== SPEECH RECOGNIZER ==================== #
class _SoundDeviceReader:
    """Gives SpeechRecognition the .read(n) -> bytes call it expects."""

    def __init__(self, raw_stream):
        self._raw = raw_stream

    def read(self, size):
        data, _overflowed = self._raw.read(size)
        return bytes(data)


class SoundDeviceMicrophone(sr.AudioSource):
    """Drop-in replacement for sr.Microphone that uses sounddevice instead of PyAudio."""

    def __init__(self, sample_rate=SPEECH_RATE, chunk_size=1024):
        self.SAMPLE_RATE = sample_rate
        self.SAMPLE_WIDTH = 2                  # 16-bit audio
        self.CHUNK = chunk_size
        self.stream = None
        self._raw = None

    def __enter__(self):
        self._raw = sd.RawInputStream(samplerate=self.SAMPLE_RATE, blocksize=self.CHUNK,
                                      channels=1, dtype="int16")
        self._raw.start()
        self.stream = _SoundDeviceReader(self._raw)
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            if self._raw is not None:
                self._raw.stop()
                self._raw.close()
        finally:
            self._raw = None
            self.stream = None


def create_recognizer():
    r = sr.Recognizer()
    r.pause_threshold = 0.8
    r.phrase_threshold = 0.3
    r.non_speaking_duration = 0.5
    r.energy_threshold = 150
    r.dynamic_energy_threshold = True
    return r


recognizer = create_recognizer()


def calibrate_microphone_once(force=False):
    global last_calibration_time
    now = time.time()
    if not force and last_calibration_time and (now - last_calibration_time) < CALIBRATION_INTERVAL:
        return
    try:
        print("Calibrating microphone for ambient noise...")
        with audio_lock:
            with SoundDeviceMicrophone() as source:
                recognizer.adjust_for_ambient_noise(source, duration=1.2)
        recognizer.energy_threshold = max(80, min(250, recognizer.energy_threshold))
        last_calibration_time = time.time()
        print(f"Microphone calibrated (energy threshold {int(recognizer.energy_threshold)})")
    except Exception as e:
        print(f"Microphone calibration warning: {e}")


def reset_audio_pipeline(reason="audio recovery"):
    global recognizer, audio_failure_count
    print(f"[Audio] Resetting recognizer: {reason}")
    recognizer = create_recognizer()
    audio_failure_count = 0


def note_audio_failure(reason):
    global audio_failure_count
    audio_failure_count += 1
    print(f"[Audio] warning ({audio_failure_count}/{MAX_AUDIO_FAILURES}): {reason}")
    if audio_failure_count >= MAX_AUDIO_FAILURES:
        reset_audio_pipeline(reason)


def safe_listen(timeout=5, phrase_time=6, mode="command"):
    """Open the microphone for one bounded listen cycle, then release it."""
    try:
        with audio_lock:
            with SoundDeviceMicrophone() as source:
                print(f"Listening ({mode})...")
                audio = recognizer.listen(source, timeout=max(1, int(timeout)),
                                          phrase_time_limit=max(1, int(phrase_time)))
        text = recognizer.recognize_google(audio, language="en-IN").strip()
        if text:
            global audio_failure_count
            audio_failure_count = 0
            print(f"Heard ({mode}): {text}")
        return text
    except sr.WaitTimeoutError:
        return ""
    except sr.UnknownValueError:
        note_audio_failure("speech was not understood")
    except sr.RequestError as e:
        note_audio_failure(f"recognition service error: {e}")
    except OSError as e:
        note_audio_failure(f"microphone error: {e}")
    except Exception as e:
        note_audio_failure(f"unexpected listen error: {e}")
    return ""


def listen_for_command(timeout=COMMAND_LISTEN_TIMEOUT, phrase_time=COMMAND_PHRASE_TIME):
    return safe_listen(timeout, phrase_time, "command")


def listen_for_wake_word():
    return safe_listen(WAKE_LISTEN_TIMEOUT, WAKE_PHRASE_TIME, "wake")


# ==================== MEMORY ==================== #
def load_memory():
    default = {"name": "", "notes": [], "last_conversation": []}
    try:
        if not os.path.exists(MEMORY_FILE):
            with open(MEMORY_FILE, "w", encoding="utf-8") as f:
                json.dump(default, f, indent=4)
        with open(MEMORY_FILE, "r", encoding="utf-8") as f:
            memory = json.load(f)
        for key, val in default.items():
            memory.setdefault(key, val)
        return memory
    except Exception as e:
        print("Memory load error:", e)
        return default


def save_memory(memory):
    try:
        with open(MEMORY_FILE, "w", encoding="utf-8") as f:
            json.dump(memory, f, indent=4)
    except Exception as e:
        print("Memory save error:", e)


def save_conversation(user_text, vision_reply):
    memory = load_memory()
    memory["last_conversation"].append({
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "user": user_text,
        "vision": vision_reply,
    })
    memory["last_conversation"] = memory["last_conversation"][-10:]
    save_memory(memory)


# ==================== INTERFACE (interface.py runs as a separate process) ==================== #
def interface_running():
    return interface_proc is not None and interface_proc.poll() is None


def open_interface():
    global interface_proc
    if interface_running():
        return True
    if not os.path.exists(INTERFACE_PATH):
        speak("Sir, I could not find the interface file")
        return False
    try:
        interface_proc = subprocess.Popen([sys.executable, INTERFACE_PATH] + INTERFACE_ARGS, cwd=SCRIPT_DIR)
        print("Interface opened")
        return True
    except Exception as e:
        print("Interface start error:", e)
        speak("Sir, the interface failed to start")
        return False


def close_interface():
    global interface_proc
    if interface_running():
        try:
            interface_proc.terminate()
            interface_proc.wait(timeout=3)
        except Exception:
            try:
                interface_proc.kill()
            except Exception:
                pass
        interface_proc = None
        return True
    interface_proc = None
    return False


def shutdown_app():
    set_speaking(False)
    close_interface()
    threading.Timer(0.5, os._exit, args=(0,)).start()


# ==================== SPEAK ==================== #
def _tmp(suffix):
    f = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    f.close()
    return f.name


def _rm(*paths):
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.remove(p)
            except Exception:
                pass


async def _edge_save(text, path):
    comm = edge_tts.Communicate(text, EDGE_VOICE, rate=EDGE_RATE, pitch=EDGE_PITCH, volume=EDGE_VOLUME)
    await comm.save(path)


def play_audio_file(path):
    """Play an audio file: afplay on macOS, sounddevice everywhere else (Windows included)."""
    if sys.platform == "darwin":
        subprocess.run(["afplay", "-v", str(PLAY_VOLUME), path], check=True)
        return
    import soundfile as sf               # reads MP3 and WAV
    data, rate = sf.read(path, dtype="float32")
    data = np.clip(data * min(PLAY_VOLUME, 2.0), -1.0, 1.0)
    sd.play(data, rate)
    sd.wait()


def speak_edge(text):
    """Neural voice -> optional sox effect -> playback. Returns False on failure."""
    mp3 = wav = fx = None
    try:
        mp3 = _tmp(".mp3")
        asyncio.run(_edge_save(text, mp3))
        play_path = mp3
        if shutil.which("afconvert"):
            wav = _tmp(".wav")
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@44100", mp3, wav], check=True)
            play_path = wav
            if ULTRON_EFFECT and SOX_PATH:
                fx = _tmp(".wav")
                subprocess.run([SOX_PATH, wav, fx] + ULTRON_FX, check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                play_path = fx
        set_speaking(True)
        play_audio_file(play_path)
        return True
    except Exception as e:
        print("Edge voice failed (check internet / edge-tts), falling back to system voice:", e)
        return False
    finally:
        _rm(mp3, wav, fx)


def speak_system(text):
    """Built-in offline voice: `say` on macOS, Windows Speech (SAPI) on Windows."""
    set_speaking(True)
    if sys.platform == "darwin":
        cmd = ["say"] + (["-v", VOICE] if VOICE else []) + ["-r", str(VOICE_RATE), text]
        subprocess.run(cmd)
    elif sys.platform.startswith("win"):
        # The text goes through an environment variable so quotes in it cannot break the command.
        ps = ("Add-Type -AssemblyName System.Speech; "
              "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
              "$s.Speak($env:VISION_TEXT)")
        subprocess.run(["powershell", "-NoProfile", "-Command", ps],
                       env={**os.environ, "VISION_TEXT": text})
    else:
        print("No offline voice available on this system.")


def speak(text):
    try:
        text = str(text).replace("\n", " ").strip().lstrip("-")
        if not text:
            return
        print("vision:", text)
        if not (TTS_ENGINE == "edge" and HAS_EDGE and speak_edge(text)):
            speak_system(text)
    except Exception as e:
        print("Speech error:", e)
    finally:
        set_speaking(False)


def time_greeting():
    hour = datetime.now().hour
    return "Good morning" if hour < 12 else "Good afternoon" if hour < 17 else "Good evening"


# ==================== AI CHAT (Ollama) ==================== #
def ask_local_ai(prompt):
    """Send a text request to Gemini. The API key is read from GEMINI_API_KEY."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        print("Gemini error: GEMINI_API_KEY is not set in this terminal.")
        return "Sorry Sir, Gemini is not configured. Set the GEMINI_API_KEY environment variable and restart Vision."

    try:
        memory = load_memory()
        name = memory.get("name", "").strip()
        notes = memory.get("notes", [])
        system = (f"You are {ASSISTANT_NAME}, a helpful personal AI assistant created by {CREATOR_NAME}. "
                  "Speak calmly and naturally. Address the user as Sir.\n"
                  f"User name: {name or 'Unknown'}\n"
                  f"Important notes: {notes[-5:] if notes else []}\n"
                  "Reply naturally and briefly unless detail is needed.")
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=f"System instructions:\n{system}\n\nUser request:\n{prompt}",
        )
        answer = (response.text or "").strip()
        return answer or "Sorry Sir, Gemini returned an empty response."
    except Exception as e:
        print("Gemini API error:", e)
        return "Sorry Sir, Gemini is not responding. Check your internet connection, API key, and model name."


# ==================== BASIC ACTIONS ==================== #
def open_path(path):
    """Open a file or folder with the system's default app."""
    if sys.platform == "darwin":
        subprocess.run(["open", path])
    elif sys.platform.startswith("win"):
        os.startfile(path)
    else:
        subprocess.run(["xdg-open", path])


def find_folder(name):
    """Find a folder by name. Spotlight on macOS; a short folder walk on Windows/Linux."""
    if sys.platform == "darwin":
        result = subprocess.run(["mdfind", name], capture_output=True, text=True)
        folders = [f for f in result.stdout.strip().split("\n") if os.path.isdir(f)]
        return folders[0] if folders else None
    home = os.path.expanduser("~")
    roots = [os.path.join(home, d) for d in ("Desktop", "Documents", "Downloads")] + [home]
    wanted = name.lower()
    for root in roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, _ in os.walk(root):
            depth = dirpath[len(root):].count(os.sep)
            if depth >= 3:
                dirnames[:] = []
                continue
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for d in dirnames:
                if d.lower() == wanted:
                    return os.path.join(dirpath, d)
    return None


def open_folder_anywhere(name):
    try:
        folder = find_folder(name)
        if folder:
            speak("Opening folder")
            open_path(folder)
        else:
            speak("Folder not found Sir")
    except Exception as e:
        print("Folder search error:", e)
        speak("Error while opening folder")


def create_folder(name):
    try:
        path = os.path.join(os.path.expanduser("~/Desktop"), name)
        if os.path.exists(path):
            speak("Folder already exists")
        else:
            os.makedirs(path)
            speak(f"Folder {name} created successfully")
    except Exception as e:
        print("Folder error:", e)
        speak("Error creating folder")


def play_song(song):
    """Open Spotify search for a song; fall back to Spotify Web if needed."""
    if not song:
        speak("Please tell me the song name.")
        return
    encoded = urllib.parse.quote(song)
    speak(f"Searching Spotify for {song}")
    try:
        if sys.platform.startswith("win"):
            os.startfile(f"spotify:search:{encoded}")
        else:
            webbrowser.open(f"https://open.spotify.com/search/{encoded}")
    except Exception:
        webbrowser.open(f"https://open.spotify.com/search/{encoded}")


def take_screenshot():
    os.makedirs("screenshots", exist_ok=True)
    path = f"screenshots/screenshot_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.png"
    if sys.platform == "darwin":
        subprocess.run(["screencapture", "-x", path])   # built into macOS
    else:
        from PIL import ImageGrab                       # Pillow, Windows/Linux
        ImageGrab.grab().save(path)
    open_path(path)
    return path


def take_photo():
    try:
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            speak("Camera not found")
            return None
        speak("Opening camera. Get ready.")
        time.sleep(3)
        ret, frame = camera.read()
        camera.release()
        if not ret:
            speak("Failed to capture photo")
            return None
        os.makedirs("photos", exist_ok=True)
        path = f"photos/photo_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.jpg"
        cv2.imwrite(path, frame)
        open_path(path)
        speak("Photo captured successfully")
        return path
    except Exception as e:
        print("Camera error:", e)
        speak("Error while taking photo")
        return None


PERMISSION_HINT = "Sorry Sir, I could not do that. Please allow Accessibility and Automation permission for Terminal."
VOLUME_STEP = 10


def run_osascript(script):
    try:
        result = subprocess.run(["osascript", "-e", script], capture_output=True, text=True, timeout=10)
        if result.returncode != 0:
            print("osascript error:", result.stderr.strip())
            return None
        return result.stdout.strip()
    except Exception as e:
        print("osascript exception:", e)
        return None


def _to_int(value, default=None):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


VK_VOLUME_MUTE, VK_VOLUME_DOWN, VK_VOLUME_UP = 0xAD, 0xAE, 0xAF
_win_muted = False


def _win_volume_key(vk, presses):
    """Windows has no API to read or set the exact level here, so we send media keys (2% each)."""
    import ctypes
    for _ in range(presses):
        ctypes.windll.user32.keybd_event(vk, 0, 0, 0)
        ctypes.windll.user32.keybd_event(vk, 0, 2, 0)   # KEYEVENTF_KEYUP


def control_volume_windows(mode, step):
    global _win_muted
    if mode == "mute":
        if not _win_muted:
            _win_volume_key(VK_VOLUME_MUTE, 1)
            _win_muted = True
        speak("Muting")
        return "Muted"
    if mode == "unmute":
        if _win_muted:
            _win_volume_key(VK_VOLUME_MUTE, 1)
            _win_muted = False
        speak("Unmuted")
        return "Unmuted"
    if mode == "set":
        target = max(0, min(100, step if step is not None else 50))
        _win_volume_key(VK_VOLUME_DOWN, 50)            # go to 0 first
        _win_volume_key(VK_VOLUME_UP, target // 2)
        reply = f"Volume set to about {target} percent"
    elif mode in ("up", "down"):
        presses = max(1, (step if step is not None else VOLUME_STEP) // 2)
        _win_volume_key(VK_VOLUME_UP if mode == "up" else VK_VOLUME_DOWN, presses)
        reply = f"Volume {'increased' if mode == 'up' else 'decreased'}"
    else:
        speak("Should I increase or decrease the volume?")
        return "Volume direction not clear"
    if _win_muted:
        _win_muted = False
    speak(reply)
    return reply


def control_volume(mode, value=None):
    mode = str(mode or "").lower()
    step = _to_int(value)
    if sys.platform.startswith("win"):
        return control_volume_windows(mode, step)
    if mode == "mute":
        speak("Muting")
        run_osascript("set volume with output muted")
        return "Muted"
    if mode == "unmute":
        run_osascript("set volume without output muted")
        speak("Unmuted")
        return "Unmuted"

    current = _to_int(run_osascript("output volume of (get volume settings)"), 50)
    if mode == "set":
        target = step if step is not None else current
    elif mode == "up":
        target = current + (step if step is not None else VOLUME_STEP)
    elif mode == "down":
        target = current - (step if step is not None else VOLUME_STEP)
    else:
        speak("Should I increase or decrease the volume?")
        return "Volume direction not clear"

    target = max(0, min(100, target))
    if run_osascript(f"set volume output volume {target}") is None:
        speak(PERMISSION_HINT)
        return "Volume change failed"
    if target > 0:
        run_osascript("set volume without output muted")
    reply = f"Volume set to {target} percent"
    speak(reply)
    return reply


def get_battery_status():
    try:
        if sys.platform.startswith("win"):
            import psutil
            battery = psutil.sensors_battery()
            if battery is None:
                reply = "I could not read the battery level"
            else:
                state = "charging" if battery.power_plugged else "not charging"
                reply = f"Battery is at {round(battery.percent)} percent and {state}"
            speak(reply)
            return reply
        out = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True, timeout=5).stdout
        m = re.search(r"(\d+)%", out)
        if not m:
            reply = "I could not read the battery level"
        else:
            charging = re.search(r"\bcharging\b|\bfinishing charge\b", out) and "discharging" not in out
            reply = f"Battery is at {m.group(1)} percent and {'charging' if charging else 'not charging'}"
    except Exception as e:
        print("Battery error:", e)
        reply = "I could not read the battery level"
    speak(reply)
    return reply


def open_anything(target):
    """Open a URL, existing path, or installed Start-menu app by its spoken name."""
    target = str(target or "").strip().strip('"').strip()
    if not target:
        speak("Tell me the app, file, folder, or website to open.")
        return "Nothing to open"

    if re.match(r"^https?://", target, re.I):
        webbrowser.open(target)
        return f"Opening {target}"

    if re.match(r"^(www\.)?[a-z0-9][a-z0-9.-]*\.[a-z]{2,}(/.*)?$", target, re.I):
        url = target if target.lower().startswith("www.") else "www." + target
        webbrowser.open("https://" + url)
        return f"Opening {target}"

    known_folders = {
        "desktop": "Desktop", "downloads": "Downloads", "documents": "Documents",
        "pictures": "Pictures", "music": "Music", "videos": "Videos",
    }
    folder_name = known_folders.get(target.casefold())
    if folder_name:
        folder_path = os.path.join(os.path.expanduser("~"), folder_name)
        if os.path.isdir(folder_path):
            open_path(folder_path)
            return f"Opening {folder_name}"

    candidate = os.path.expandvars(os.path.expanduser(target))
    if os.path.exists(candidate):
        open_path(os.path.abspath(candidate))
        return f"Opening {target}"

    if sys.platform.startswith("win"):
        # Pass the spoken app name as data; never execute it as a shell command.
        ps = ("$q = $env:VISION_APP_QUERY; "
              "$a = Get-StartApps | Where-Object { $_.Name -like ('*' + $q + '*') } "
              "| Select-Object -First 1; "
              "if ($a) { Start-Process explorer.exe -ArgumentList ('shell:AppsFolder\\' + $a.AppID); exit 0 } "
              "else { exit 3 }")
        try:
            result = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps],
                capture_output=True, text=True, timeout=8,
                env={**os.environ, "VISION_APP_QUERY": target},
            )
            if result.returncode == 0:
                return f"Opening {target}"
        except Exception as e:
            print("Windows app search error:", e)

        executable = shutil.which(target)
        if executable:
            os.startfile(executable)
            return f"Opening {target}"

    webbrowser.open("https://www.google.com/search?q=" + urllib.parse.quote(target))
    return f"I could not find {target} as an installed app, so I searched the web for it."


def close_app_window(target):
    """Ask Windows to close a matching visible window (apps can still prompt to save)."""
    target = str(target or "").strip().casefold()
    if not target or target in {"all", "everything", "all apps", "everything open"}:
        return "Name one app to close; I will not close every open window."
    if not sys.platform.startswith("win"):
        return "Closing apps by window title is currently supported on Windows only."

    try:
        import ctypes
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        matches = []
        enum_proc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

        def visit(hwnd, _):
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            title_buffer = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, title_buffer, length + 1)
            title = title_buffer.value
            if target in title.casefold():
                matches.append((hwnd, title))
            return True

        user32.EnumWindows(enum_proc(visit), 0)
        if not matches:
            return f"I could not find an open window with {target} in its title."
        for hwnd, _title in matches:
            user32.PostMessageW(hwnd, 0x0010, 0, 0)  # WM_CLOSE; lets the app handle unsaved work
        return f"Sent a close request to {len(matches)} window(s) matching {target}. Save prompts may appear."
    except Exception as e:
        print("Window close error:", e)
        return "I could not close that window."


def call_contact(name):
    """Confirm a local contact before handing a tel: link to Windows."""
    name = str(name or "").strip()
    try:
        with open(CONTACTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        contacts = data.get("contacts", []) if isinstance(data, dict) else []
    except FileNotFoundError:
        contacts = []
    except Exception as e:
        print("Contacts file error:", e)
        speak("I could not read contacts.json")
        return "Contacts file could not be read"

    match = next((c for c in contacts if str(c.get("name", "")).casefold() == name.casefold()), None)
    if not match:
        speak(f"I do not have a saved number for {name}. Add this person to contacts.json first.")
        return f"No saved contact named {name}"

    phone = re.sub(r"[\s().-]", "", str(match.get("phone", "")))
    digits = re.sub(r"\D", "", phone)
    if not (7 <= len(digits) <= 15) or (phone.count("+") > 1) or ("+" in phone and not phone.startswith("+")):
        speak(f"The saved phone number for {name} does not look valid. Check contacts.json.")
        return "Saved phone number is invalid"

    speak(f"Do you want me to open the call app for {name}, ending in {digits[-4:]}? Say yes to continue.")
    answer = listen_for_command(timeout=7, phrase_time=4).strip().casefold()
    answer = re.sub(r"[^a-z ]", "", answer)
    if answer not in {"yes", "yes call", "confirm", "go ahead", "do it"}:
        speak("Call cancelled.")
        return "Call cancelled"

    if not sys.platform.startswith("win"):
        speak("I can only open a Windows tel phone handler from this version.")
        return "Phone handler is only supported on Windows"
    try:
        os.startfile("tel:" + urllib.parse.quote(phone, safe="+"))
        speak("I opened your phone app. Complete the call there if it asks.")
        return f"Opened the call handler for {name}"
    except Exception as e:
        print("Phone handler error:", e)
        speak("No Windows calling app is registered. Set up Phone Link or another tel app, then try again.")
        return "No Windows tel phone handler is registered"


def open_app(app_name):
    if app_name == "spotify":
        reply = "Opening Spotify"
        speak(reply)
        try:
            if sys.platform.startswith("win"):
                os.startfile("spotify:")
            else:
                webbrowser.open("https://open.spotify.com")
        except Exception:
            webbrowser.open("https://open.spotify.com")
    elif app_name == "youtube":
        reply = "Opening YouTube"
        speak(reply)
        webbrowser.open("https://youtube.com")
    elif app_name == "safari":
        if sys.platform != "darwin":
            reply = "Sorry Sir, Safari is only available on a Mac"
        else:
            reply = "Opening Safari"
            speak(reply)
            subprocess.run(["open", "-a", "Safari"])
    elif app_name == "chrome":
        reply = "Opening Chrome"
        speak(reply)
        if sys.platform == "darwin":
            subprocess.run(["open", "-a", "Google Chrome"])
        elif sys.platform.startswith("win"):
            subprocess.Popen(["cmd", "/c", "start", "", "chrome"])
        else:
            webbrowser.open("https://www.google.com")
    else:
        reply = "Sorry Sir, I do not know that app"
        speak(reply)
    return reply


def introduce_yourself():
    name = load_memory().get("name", "").strip()
    known = f" I remember you, {name}." if name else ""
    speak(f"Hello. I am {ASSISTANT_NAME}. Created by {CREATOR_NAME}.{known} "
          "I am not just an assistant. I am fast, intelligent, and always watching. What is your command?")


# ==================== ACTIVE MODE ==================== #
def enter_active_mode():
    global conversation_mode
    conversation_mode = True


def exit_active_mode():
    global conversation_mode
    conversation_mode = False
    print("Vision is idle. Say 'Hi Vision' or clap twice to wake.")


def run_active_listening_loop():
    print("[Active mode] Continuous listening ON...")
    while conversation_mode:
        command = listen_for_command()
        if command:
            process_command(command)
        else:
            time.sleep(0.05)


# ==================== COMMAND UNDERSTANDING ==================== #
FILLER_PHRASES = ["can you", "could you", "would you", "will you", "can u", "please", "kindly",
                  "zara", "jara", "ek baar", "yaar", "bhai", "mere liye", "for me", "hey", "okay", "ok", "vision"]
OPEN_WORDS = ["open", "launch", "start", "run", "kholo", "khol", "kholna", "kholiye", "kholdo",
              "khol do", "khol de", "chalu", "chalao", "chala do", "chalana"]
CLOSE_WORDS = ["close", "quit", "exit", "band karo", "band kar do", "close down"]
CALL_WORDS = ["call", "phone", "ring"]
APP_ALIASES = {
    "youtube": ["youtube", "you tube"],
    "safari": ["safari"],
    "chrome": ["google chrome", "chrome", "crome"],
    "spotify": ["spotify"],
}
PLAY_WORDS = ["play", "bajao", "baja do", "bajana", "sunao", "suna do", "sunna", "lagao", "laga do"]
SONG_WORDS = ["song", "songs", "gana", "gaana", "gaane", "music"]
SEARCH_WORDS = ["search", "find", "look up", "dhundo", "dhundh", "dhoondo", "khojo", "khoj"]
CREATE_WORDS = ["create", "make", "new", "generate", "banao", "bana do", "bana", "naya", "nayi"]
CLEAR_WORDS = ["clear", "reset", "delete", "erase", "wipe", "mita", "hata", "bhula", "saaf"]
INTERFACE_WORDS = ["interface", "hologram", "holo gram", "holographic", "holo"]
VOLUME_WORDS = ["volume", "sound", "awaaz", "awaz", "avaaz", "aawaz"]
UP_WORDS = ["increase", "up", "raise", "badhao", "badha", "badhana", "zyada", "jyada", "tez", "louder", "more", "higher", "high"]
DOWN_WORDS = ["decrease", "down", "lower", "reduce", "kam", "kamm", "kum", "dheema", "dheemi", "less", "quieter", "low"]
NUM_WORDS = {"zero": 0, "ten": 10, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
             "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100}
QUESTION_STARTS = ("what", "why", "how", "who", "when", "where", "which", "tell me", "explain",
                   "kya", "kaun", "kyun", "kyu", "kaise", "kitna", "kitne", "kab", "kahan", "batao")

SLEEP_RE = re.compile(r"\b(?:go to sleep|sleep mode|sleep now|sleep vision|vision sleep|stop listening|"
                      r"so jao|so ja|chup ho jao|chup ho ja|chup raho|take a break)\b")
STOP_RE = re.compile(r"\b(?:(?:stop|exit|quit|shut ?down|terminate|close|band)\s+(?:karo\s+)?vision|"
                     r"vision\s+(?:stop|exit|quit|shut ?down|terminate|band(?:\s+(?:karo|ho\s+jao|kar\s+do))?)|"
                     r"exit program|quit program)\b")


def _pattern(words):
    return r"\b(?:" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")\b"


def has_any(text, words):
    return re.search(_pattern(words), text) is not None


def strip_words(text, words):
    return re.sub(r"\s+", " ", re.sub(_pattern(words), " ", text)).strip()


def prepare_command(text):
    """Returns (raw, cmd): raw = lowercase without punctuation, cmd = raw without filler words."""
    raw = re.sub(r"[.,!?;:\"]", " ", text.lower())
    raw = re.sub(r"\s+", " ", raw).strip()
    return raw, strip_words(raw, FILLER_PHRASES)


def find_app(text):
    best, best_len = None, 0
    for app_name, aliases in APP_ALIASES.items():
        for alias in aliases:
            if re.search(rf"\b{re.escape(alias)}\b", text) and len(alias) > best_len:
                best, best_len = app_name, len(alias)
    return best


def starts_with_action(text, action_words):
    """Require an action verb at the start to avoid mistaking questions for commands."""
    text = text.strip()
    for lead_in in ("i want to ", "i would like to ", "i need you to "):
        if text.startswith(lead_in):
            text = text[len(lead_in):].lstrip()
            break
    return any(text == word or text.startswith(word + " ") for word in action_words)


def looks_like_question(cmd):
    return cmd.startswith(QUESTION_STARTS) or cmd.endswith(" kya hai")


def parse_level_request(cmd):
    """Returns (mode, value): ('set', 0-100) / ('up'|'down', step|None) / (None, None)."""
    direction = "down" if has_any(cmd, DOWN_WORDS) else "up" if has_any(cmd, UP_WORDS) else None
    m = re.search(r"\bby\s+(\d{1,3})\b", cmd) or re.search(r"\b(\d{1,3})\s+(?:percent\s+)?se\b", cmd)
    if m and direction:
        return direction, min(100, int(m.group(1)))
    m = re.search(r"\b(\d{1,3})\b", cmd)
    if m:
        return "set", min(100, int(m.group(1)))
    for word, num in NUM_WORDS.items():
        if re.search(rf"\b{word}\b", cmd):
            return "set", num
    if has_any(cmd, ["full", "max", "maximum"]):
        return "set", 100
    if has_any(cmd, ["half"]):
        return "set", 50
    if has_any(cmd, ["min", "minimum"]):
        return "set", 0
    return (direction, None) if direction else (None, None)


def detect_intent(cmd, raw):
    """Rule-based intent detection. Returns (intent, args) or (None, {})."""
    toks = cmd.split()
    app_found = find_app(cmd)

    if SLEEP_RE.search(raw) or ("sleep" in toks and len(toks) <= 3):
        return "sleep", {}
    if STOP_RE.search(raw):
        return "stop", {}

    if has_any(cmd, ["battery"]):
        return "battery", {}

    if has_any(cmd, INTERFACE_WORDS):
        if has_any(cmd, ["close", "stop", "exit", "quit", "hide", "off", "band", "hatao", "hata", "kill"]):
            return "interface", {"action": "close"}
        return "interface", {"action": "open"}

    if has_any(cmd, CALL_WORDS):
        contact = strip_words(cmd, CALL_WORDS + ["my", "the", "contact", "please", "on phone"])
        if contact:
            return "call_contact", {"name": contact}

    if has_any(cmd, ["unmute"]):
        return "volume", {"mode": "unmute", "value": None}
    if has_any(cmd, ["mute"]):
        return "volume", {"mode": "mute", "value": None}
    if has_any(cmd, VOLUME_WORDS):
        mode, value = parse_level_request(cmd)
        if mode:
            return "volume", {"mode": mode, "value": value}

    # memory: name
    if has_any(cmd, ["my name", "mera naam", "mera name", "call me"]):
        if has_any(cmd, ["what", "kya", "do you know", "batao", "pata", "who"]):
            return "get_name", {}
        m = re.search(r"(?:my name is|my name's|call me|mera naam|mera name)\s+(.+?)(?:\s+(?:hai|he|h|hain))?$", cmd)
        return "set_name", {"name": m.group(1).strip() if m else ""}

    # memory: notes / history
    m = re.search(r"\b(?:remember this|remember that|yaad rakho|yaad rakhna|note this|note down|note kar lo|note karo|note kar)\b\s*(?:ki\s+|that\s+)?(.*)$", cmd)
    if m:
        return "add_note", {"note": m.group(1).strip()}
    if has_any(cmd, ["notes"]):
        return ("clear_notes", {}) if has_any(cmd, CLEAR_WORDS) else ("show_notes", {})
    if has_any(cmd, ["what did we talk about", "last conversation", "previous conversation", "chat history",
                     "humne kya baat", "hamne kya baat", "pichli baat", "pehle kya baat"]):
        return "history", {}
    if has_any(cmd, ["memory"]) and has_any(cmd, CLEAR_WORDS):
        return "clear_memory", {}

    if has_any(cmd, ["tell me about yourself", "introduce yourself", "who are you", "what are you",
                     "apne bare mein", "apne baare mein", "apna parichay", "tum kaun ho", "aap kaun ho",
                     "kaun ho tum", "kaun ho aap"]):
        return "introduce", {}

    if has_any(cmd, ["screenshot", "screen shot", "screen capture", "capture screen", "capture the screen"]):
        return "screenshot", {}
    if has_any(cmd, ["photo", "picture", "selfie", "pic"]) and (
        has_any(cmd, ["take", "click", "capture", "nikalo", "nikal", "khicho", "kheencho", "le lo", "lo", "lena", "kar"])
        or "selfie" in toks
    ):
        return "take_photo", {}

    # folders
    if has_any(cmd, ["folder"]) and has_any(cmd, CREATE_WORDS):
        name = ""
        m = re.search(r"(?:named|called)\s+(.+)$", cmd)
        if m:
            name = m.group(1)
        else:
            m = re.search(r"(.+?)\s+(?:naam|name)\s+(?:ka|ki|se)\s+folder", cmd)
            if m:
                name = strip_words(m.group(1), CREATE_WORDS + ["a", "the", "ek", "folder"])
        return "create_folder", {"name": strip_words(name, ["folder", "on desktop", "desktop"]) if name else ""}
    if has_any(cmd, ["folder"]) and has_any(cmd, OPEN_WORDS + ["show", "dikhao", "dikha do", "find", "dhundo"]):
        name = strip_words(cmd, OPEN_WORDS + ["show", "dikhao", "dikha do", "find", "dhundo", "folder", "the", "my", "a",
                                              "ka", "ki", "ko", "me", "mein", "wala", "mera", "meri", "mujhe"])
        return "open_folder", {"name": name}

    # search
    if has_any(cmd, SEARCH_WORDS):
        platform = "youtube" if app_found == "youtube" else "google"
        query = strip_words(cmd, SEARCH_WORDS + ["youtube", "you tube", "google", "on", "in", "for", "at", "about",
                                                 "par", "pe", "per", "mein", "me", "se", "ko", "ka", "ki", "karo",
                                                 "kar", "do", "de", "kardo", "the", "a"])
        return "search", {"platform": platform, "query": query}

    if starts_with_action(cmd, CLOSE_WORDS):
        target = strip_words(cmd, CLOSE_WORDS + ["the", "app", "application", "window", "please", "for me"])
        if target:
            return "close_app", {"target": target}

    # play song
    if has_any(cmd, PLAY_WORDS) or (has_any(cmd, SONG_WORDS) and has_any(cmd, OPEN_WORDS)):
        song = strip_words(cmd, PLAY_WORDS + OPEN_WORDS + SONG_WORDS + [
            "video", "youtube", "you tube", "on", "pe", "par", "per", "mujhe", "ek", "the", "a", "for", "me", "mein",
            "ka", "ki", "ko", "do", "de", "karo", "kar", "hai", "chahiye", "suna", "baja", "laga", "chala"])
        return "play_song", {"song": song}

    # open app
    if app_found and (starts_with_action(cmd, OPEN_WORDS) or cmd in [a for al in APP_ALIASES.values() for a in al]):
        return "open_app", {"app": app_found}
    if starts_with_action(cmd, OPEN_WORDS):
        target = strip_words(cmd, OPEN_WORDS + ["the", "a", "an", "app", "application", "program", "please", "i want to", "for me"])
        if target:
            return "open_anything", {"target": target}

    return None, {}


# ==================== INTENT EXECUTION ==================== #
def ask_followup(question, timeout=8, phrase_time=8):
    speak(question)
    return listen_for_command(timeout=timeout, phrase_time=phrase_time)


def execute_intent(intent, args, original_command):
    reply = ""

    if intent == "open_app":
        reply = open_app(args.get("app"))
    elif intent == "open_anything":
        reply = open_anything(args.get("target"))
        speak(reply)
    elif intent == "close_app":
        reply = close_app_window(args.get("target"))
        speak(reply)
    elif intent == "call_contact":
        reply = call_contact(args.get("name"))

    elif intent == "interface":
        if str(args.get("action", "open")).lower() == "close":
            reply = "Interface closed" if close_interface() else "The interface is not running"
            speak(reply)
        elif interface_running():
            reply = "The interface is already running"
            speak(reply)
        else:
            reply = "Activating interface"
            speak(reply)
            open_interface()

    elif intent == "open_folder":
        name = str(args.get("name", "")).strip() or ask_followup("Which folder should I open?")
        if name:
            open_folder_anywhere(name.lower())
            reply = f"Tried to open folder {name}"
        else:
            reply = "I did not get the folder name"
            speak(reply)

    elif intent == "play_song":
        song = str(args.get("song", "")).strip()
        play_song(song)
        reply = f"Play request processed for {song}"

    elif intent == "search":
        platform = str(args.get("platform", "google")).lower()
        query = str(args.get("query", "")).strip() or ask_followup("What should I search for?", 8, 10)
        if query:
            encoded = urllib.parse.quote(query)
            if platform == "youtube":
                webbrowser.open(f"https://www.youtube.com/results?search_query={encoded}")
                reply = f"Searching YouTube for {query}"
            else:
                webbrowser.open(f"https://www.google.com/search?q={encoded}")
                reply = f"Searching Google for {query}"
        else:
            reply = "I did not get the search query"
        speak(reply)

    elif intent == "screenshot":
        path = take_screenshot()
        reply = f"Screenshot taken and saved at {path}"
        speak("Screenshot taken")

    elif intent == "take_photo":
        path = take_photo()
        reply = f"Photo captured and saved at {path}" if path else "Photo capture failed"

    elif intent == "create_folder":
        name = str(args.get("name", "")).strip() or ask_followup("What should I name the folder?", 10, 12)
        if name:
            create_folder(name.lower().strip())
            reply = f"Folder creation processed for {name}"
        else:
            reply = "I did not get the folder name"
            speak(reply)

    elif intent == "set_name":
        name = str(args.get("name", "")).strip().title()
        if name:
            memory = load_memory()
            memory["name"] = name
            save_memory(memory)
            reply = f"Okay Sir, I will remember that your name is {name}"
        else:
            reply = "Please tell me your name properly"
        speak(reply)

    elif intent == "get_name":
        name = load_memory().get("name", "").strip()
        reply = f"Your name is {name}" if name else "I do not know your name yet"
        speak(reply)

    elif intent == "add_note":
        note = str(args.get("note", "")).strip()
        if note:
            memory = load_memory()
            memory["notes"].append(note)
            save_memory(memory)
            reply = "Okay Sir, I saved that in memory"
        else:
            reply = "Please say something to remember"
        speak(reply)

    elif intent == "show_notes":
        notes = load_memory().get("notes", [])
        if notes:
            speak("Your saved notes are")
            for i, note in enumerate(notes, start=1):
                speak(f"Note {i}: {note}")
            reply = "Notes read"
        else:
            reply = "You do not have any saved notes"
            speak(reply)

    elif intent == "clear_notes":
        memory = load_memory()
        memory["notes"] = []
        save_memory(memory)
        reply = "All your notes have been cleared"
        speak(reply)

    elif intent == "history":
        conversations = load_memory().get("last_conversation", [])
        if conversations:
            speak("Here are your last conversations. Check the terminal.")
            for item in conversations:
                print("-" * 50)
                print("Time:", item.get("time", "Unknown"))
                print("You:", item.get("user", ""))
                print("Vision:", item.get("vision", ""))
            reply = "Conversations shown"
        else:
            reply = "No previous conversation found"
            speak(reply)

    elif intent == "clear_memory":
        save_memory({"name": "", "notes": [], "last_conversation": []})
        reply = "Memory cleared successfully"
        speak(reply)

    elif intent == "introduce":
        introduce_yourself()
        reply = "Introduction completed"

    elif intent == "volume":
        reply = control_volume(args.get("mode"), args.get("value"))

    elif intent == "battery":
        reply = get_battery_status()

    elif intent == "sleep":
        reply = "Understood Sir. Going to sleep. Say Hey Vision to wake me up."
        speak(reply)
        exit_active_mode()

    elif intent == "stop":
        reply = "Shutting down. Goodbye Sir"
        speak(reply)
        save_conversation(original_command, reply)
        raise SystemExit

    return reply


def process_command(command):
    original = command.strip()
    try:
        raw, cmd = prepare_command(original)
        intent, args = detect_intent(cmd, raw)

        if intent is None:
            if len(cmd.split()) < 2:
                print(f"Ignored short/noisy input: {cmd}")
                return
            intent, args = "chat", {}

        print(f"[Intent] {intent} {args}")

        if intent == "chat":
            reply = ask_local_ai(original)
            speak(reply)
        else:
            reply = execute_intent(intent, args, original)

        save_conversation(original, reply)

    except SystemExit:
        raise
    except Exception as e:
        print("Command error:", e)
        speak("Error Sir")
        save_conversation(original, "Error Sir")


# ==================== DOUBLE CLAP DETECTION ==================== #
def calculate_rms(data):
    count = len(data) // 2
    if count == 0:
        return 0
    shorts = struct.unpack(f"{count}h", data)
    return math.sqrt(sum(s * s for s in shorts) / count)


def check_clap_device_available():
    try:
        device = sd.query_devices(kind="input")       # raises if there is no microphone
        print(f"[Clap detector] Using input device: {device.get('name', 'Unknown')}")
        return True
    except Exception as e:
        print(f"[Clap detector] No microphone found: {e}")
        return False


def detect_double_clap():
    """Monitor for a double clap while Vision is idle."""
    try:
        stream = sd.RawInputStream(samplerate=AUDIO_RATE, blocksize=AUDIO_CHUNK,
                                   channels=AUDIO_CHANNELS, dtype="int16")
        stream.start()
    except Exception as e:
        print(f"[Clap detector] Could not open audio stream: {e}")
        return

    def close_stream():
        for fn in (stream.stop, stream.close):
            try:
                fn()
            except Exception:
                pass

    print("Clap detector running. Clap twice to wake Vision...")
    clap_count, first_clap_time, last_clap_time = 0, 0.0, 0.0
    read_failures = 0

    while True:
        if clap_listener_stop.is_set():
            close_stream()
            return
        try:
            raw, _overflowed = stream.read(AUDIO_CHUNK)
            data = bytes(raw)
        except Exception:
            read_failures += 1
            if read_failures >= 10:
                print("[Clap detector] Microphone stream failed repeatedly; reopening it.")
                close_stream()
                return
            time.sleep(0.01)
            continue
        read_failures = 0

        now = time.time()
        if calculate_rms(data) > CLAP_THRESHOLD:
            if now - last_clap_time < CLAP_DEBOUNCE:
                continue
            last_clap_time = now
            if clap_count == 0:
                clap_count, first_clap_time = 1, now
            else:
                elapsed = now - first_clap_time
                if elapsed < CLAP_MIN_INTERVAL:
                    continue
                if elapsed <= CLAP_MAX_INTERVAL:
                    print("Double clap confirmed!")
                    clap_trigger_event.set()
                    close_stream()
                    return
                clap_count, first_clap_time = 1, now      # too slow: treat as a new first clap
        elif clap_count == 1 and (now - first_clap_time) > CLAP_MAX_INTERVAL:
            clap_count = 0


# ==================== MAIN ==================== #
def is_wake_phrase(text):
    t = re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", text.lower())).strip()
    return any(p in t for p in WAKE_PHRASES) or t in ("vision", "hey vision")


def start_vision():
    """Idle mode accepts either a double clap or a spoken wake phrase."""
    calibrate_microphone_once(force=True)
    microphone_available = check_clap_device_available()

    if microphone_available:
        print("Vision is idle. Say 'Hi Vision' or clap twice to wake.")
    else:
        print("No microphone detected. Check your microphone and restart Vision.")
        return

    while True:
        clap_trigger_event.clear()
        clap_listener_stop.clear()
        clap_thread = threading.Thread(target=detect_double_clap, daemon=True)
        clap_thread.start()

        try:
            # Listen for speech while the clap monitor watches for two claps.
            heard = listen_for_wake_word()
            woke_by_clap = clap_trigger_event.is_set()
        finally:
            clap_listener_stop.set()
            clap_thread.join(timeout=1.0)

        if not woke_by_clap and (not heard or not is_wake_phrase(heard)):
            continue

        clap_trigger_event.clear()
        print("[Wake] Vision activated.")
        open_interface()
        speak(f"Hi {CREATOR_NAME}, I am listening.")
        enter_active_mode()
        run_active_listening_loop()
        # When the user says sleep, return here and listen for either wake method again.


def startup_script_path():
    startup_dir = os.path.join(os.environ.get("APPDATA", ""),
                               r"Microsoft\Windows\Start Menu\Programs\Startup")
    return os.path.join(startup_dir, "Vision Assistant.vbs")


def install_startup():
    """Create a per-user Windows logon launcher for Vision."""
    if not sys.platform.startswith("win"):
        print("Automatic startup setup is only supported on Windows.")
        return
    startup_file = startup_script_path()
    os.makedirs(os.path.dirname(startup_file), exist_ok=True)
    pythonw = os.path.join(os.path.dirname(sys.executable), "pythonw.exe")
    if not os.path.isfile(pythonw):
        pythonw = sys.executable
    def vbs_escape(value):
        return value.replace('"', '""')
    vbs = (
        'Set shell = CreateObject("WScript.Shell")\r\n'
        f'shell.CurrentDirectory = "{vbs_escape(SCRIPT_DIR)}"\r\n'
        f'shell.Run """{vbs_escape(pythonw)}"" ""{vbs_escape(os.path.abspath(__file__))}""", 0, False\r\n'
    )
    with open(startup_file, "w", encoding="utf-8") as f:
        f.write(vbs)
    print(f"Vision will start when you sign in to Windows. Startup entry: {startup_file}")


def remove_startup():
    startup_file = startup_script_path()
    if os.path.exists(startup_file):
        os.remove(startup_file)
        print("Vision was removed from Windows startup.")
    else:
        print("No Vision startup entry was found.")


def main():
    if "--install-startup" in sys.argv:
        install_startup()
        return
    if "--remove-startup" in sys.argv:
        remove_startup()
        return

    # pythonw has no console. Keep startup diagnostics in a log file.
    if sys.stdout is None:
        log = open(os.path.join(SCRIPT_DIR, "vision.log"), "a", encoding="utf-8")
        sys.stdout = log
        sys.stderr = log
    try:
        start_vision()
    except (SystemExit, KeyboardInterrupt):
        pass
    finally:
        shutdown_app()


if __name__ == "__main__":
    main()
