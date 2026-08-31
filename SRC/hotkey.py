"""
Global push-to-talk hotkey -- Windows implementation.

The original version used evdev to read raw kernel input events, which
only exists on Linux. On Windows there's no equivalent device file, so
this uses the `keyboard` library instead, which installs a low-level
Windows keyboard hook (via the Win32 API) that catches key presses
system-wide even when this app doesn't have focus.

Install:
    pip install keyboard

Note: on some systems `keyboard` needs to run from a terminal opened
normally (not as a restricted user) to install its global hook. If the
hotkey silently does nothing, try running your terminal "as administrator"
once to confirm that's not the issue.
"""
import threading

import keyboard


class HotkeyListener(threading.Thread):
    def __init__(self, key_name, on_press, on_release):
        super().__init__(daemon=True)
        self.key_name = key_name
        self.on_press = on_press
        self.on_release = on_release
        self._pressed = False
        self._stop_event = threading.Event()

        # Validate the key name early so bad config fails loudly instead
        # of silently doing nothing.
        try:
            keyboard.key_to_scan_codes(key_name)
        except ValueError:
            raise ValueError(
                f"'{key_name}' is not a valid key name for the `keyboard` "
                f"library. Examples: 'f8', 'f9', 'right ctrl', 'pause', "
                f"'right alt'. See https://github.com/boppreh/keyboard "
                f"for the full list of names."
            )

    def _handle_press(self, event):
        if not self._pressed:
            self._pressed = True
            self.on_press()

    def _handle_release(self, event):
        if self._pressed:
            self._pressed = False
            self.on_release()

    def run(self):
        keyboard.on_press_key(self.key_name, self._handle_press, suppress=False)
        keyboard.on_release_key(self.key_name, self._handle_release, suppress=False)
        # keyboard's hook runs on its own internal thread; just block this
        # thread until stop() is called.
        self._stop_event.wait()

    def stop(self):
        keyboard.unhook_all()
        self._stop_event.set()