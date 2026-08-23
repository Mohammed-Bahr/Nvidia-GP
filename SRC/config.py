"""
Central configuration for Arabic Whisper Flow.
Everything here can be overridden with an environment variable of the
same name prefixed with AWF_, e.g.:
    AWF_HOTKEY=KEY_F9 python main.py
"""
import os  # lets us read environment variables and build file paths

# ---------------------------------------------------------------------------
# Hotkey (push-to-talk): hold to record, release to transcribe.
# Must be a valid evdev key name. Some safe choices that rarely collide
# with normal typing: KEY_RIGHTALT, KEY_RIGHTCTRL, KEY_F9, KEY_PAUSE
# ---------------------------------------------------------------------------
# Read the env var AWF_HOTKEY if set; otherwise fall back to "KEY_F8".
# "KEY_F8" is an evdev constant name -- hotkey.py checks it exists in
# evdev.ecodes and converts it to a numeric Linux key code.
HOTKEY = os.environ.get("AWF_HOTKEY", "KEY_F8")

# Leave empty to auto-detect every keyboard that exposes the hotkey.
# /dev/input/eventN numbering shuffles across reboots/replugs, so a hardcoded
# path WILL silently break -- only set this (e.g. "/dev/input/event5", found
# via `evtest`) if auto-detection picks up something wrong.
# Empty string = "auto-detect" mode; a path like /dev/input/event5 forces
# one specific device.
KEYBOARD_DEVICE_PATH = os.environ.get("AWF_KEYBOARD_DEVICE", "")

# ---------------------------------------------------------------------------
# Whisper (transcription) settings
# ---------------------------------------------------------------------------
# Fine-tuned whisper-small from ../whisper_finetuned (converted to openai-whisper
# .pt format by convert_finetuned_to_openai.py). Override with any stock name
# ("large-v3", "large-v3-turbo", "medium", ...) via AWF_WHISPER_MODEL.
# Build the default model path relative to THIS file's location:
#   <repo>/SRC/config.py -> <repo>/whisper_finetuned/model.pt
# Using dirname(__file__) means it works no matter which folder you launch from.
_FINETUNED_PT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),   # .../Nvidia-GP/SRC
    "..",                                         # go up one level -> Nvidia-GP/
    "whisper_finetuned",                          # the fine-tune output dir
    "model.pt",                                   # the converted checkpoint
)
# Default to the local fine-tuned checkpoint; AWF_WHISPER_MODEL overrides it
# with either another path or a stock whisper name like "medium".
WHISPER_MODEL = os.environ.get("AWF_WHISPER_MODEL", _FINETUNED_PT)

# Force Whisper to decode as Arabic (ISO 639-1 code). Whisper would usually
# auto-detect, but pinning it avoids occasional wrong-language guesses.
WHISPER_LANGUAGE = "ar"

# ---------------------------------------------------------------------------
# Cleanup (second pass) -- deterministic, rule-based Arabic post-processing:
# Arabic punctuation normalization (، ؛ ؟), tashkeel stripping, spacing fixes,
# optional filler-word removal. Never adds or removes words.
# AWF_SKIP_CLEANUP=1 types the raw Whisper transcript instead.
# Each flag reads its env var and compares to "1": env vars are always
# strings, so "1" means enabled, anything else means disabled.
# ---------------------------------------------------------------------------
STRIP_TASHKEEL = os.environ.get("AWF_STRIP_TASHKEEL", "1") == "1"          # remove diacritics (َ ُ ِ ...)
NORMALIZE_PUNCTUATION = os.environ.get("AWF_NORMALIZE_PUNCTUATION", "1") == "1"  # , -> ، etc.
REMOVE_FILLERS = os.environ.get("AWF_REMOVE_FILLERS", "0") == "1"          # drop يعني/ايه... (off by default)
SKIP_CLEANUP = os.environ.get("AWF_SKIP_CLEANUP", "0") == "1"              # bypass cleanup entirely

# ---------------------------------------------------------------------------
# Output: where the final text goes.
#   "paste"     clipboard copy + synthesized Ctrl+V at cursor (best for
#               Arabic -- ydotool's keymap-based typing mangles non-ASCII)
#   "clipboard" copy to OS clipboard only, you paste manually
#   "type"      ydotool types it character by character (ASCII-safe only)
#   "both"      paste at cursor AND leave a copy on the clipboard
# ---------------------------------------------------------------------------
OUTPUT_MODE = os.environ.get("AWF_OUTPUT_MODE", "both")

# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000  # Hz -- Whisper was trained on 16 kHz audio, so we record natively at that rate (no resampling needed)
CHANNELS = 1         # mono -- one microphone channel is all speech needs

# Whisper decoding tweaks (Arabic-tuned):
# - initial_prompt biases decoding toward real Arabic script and reduces
#   random transliterations/hallucinated English.
# - condition_on_previous_text=False: each push-to-talk clip is independent,
#   and conditioning on prior Arabic output is a known repetition-loop trap.
# This sentence is fed to Whisper as a hint before every transcription.
INITIAL_PROMPT = os.environ.get(
    "AWF_INITIAL_PROMPT",
    "هذا تسجيل صوتي باللغة العربية الفصحى.",  # "This is a voice recording in Modern Standard Arabic."
)
