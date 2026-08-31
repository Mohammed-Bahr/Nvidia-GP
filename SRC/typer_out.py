"""
Types text at wherever the cursor currently has focus -- Windows
implementation.

The original version shelled out to `ydotool`, which only exists on
Linux (it injects events via the kernel uinput subsystem). On Windows
there's no equivalent CLI tool, and simulating Arabic/RTL text one
keystroke at a time is unreliable across apps. Instead, this copies the
text to the clipboard and sends Ctrl+V -- the same thing you'd do by
hand, and the most reliable way to get non-ASCII text into an arbitrary
Windows app. It restores your previous clipboard contents afterward.

Install:
    pip install keyboard pyperclip
"""
import time

import keyboard
import pyperclip


def type_text(text: str):
    if not text:
        return

    try:
        previous_clipboard = pyperclip.paste()
    except Exception:
        previous_clipboard = None  # e.g. clipboard held non-text data

    try:
        pyperclip.copy(text)
    except Exception as e:
        print(f"[typer] couldn't access the clipboard ({e})")
        print(f"[typer] Transcribed text (not typed, printed instead):\n{text}")
        return

    time.sleep(0.05)  # let the clipboard settle before pasting
    keyboard.send("ctrl+v")

    if previous_clipboard is not None:
        time.sleep(0.2)  # let the target app finish reading the clipboard
        try:
            pyperclip.copy(previous_clipboard)
        except Exception:
            pass