"""
Global push-to-talk hotkey, implemented by reading raw kernel input events
via evdev rather than a display-server hook (pynput/xdotool-style global
hotkeys don't reliably work under Wayland -- evdev bypasses that entirely
and works the same under X11 or Wayland).

Requires your user to be in the 'input' group:
    sudo usermod -aG input $USER
    (log out and back in for it to take effect)
"""
import selectors  # lets one thread watch MANY device files at once (like select() but object-oriented)
import threading  # so the listener can run as its own background thread

import evdev  # library for reading Linux kernel input devices (/dev/input/eventN) directly
from evdev import ecodes, list_devices  # ecodes = name->number map for keys; list_devices = enumerate input devices

import config


class HotkeyListener(threading.Thread):
    """A background thread that watches keyboards and fires on_press/on_release."""

    def __init__(self, key_name, on_press, on_release):
        # threading.Thread setup: daemon=True means this thread won't keep
        # the program alive after main() exits.
        super().__init__(daemon=True)
        # Validate the configured key name (e.g. "KEY_F8") exists in evdev's
        # table of known keys; fail fast with a clear error if it doesn't.
        if not hasattr(ecodes, key_name):
            raise ValueError(f"'{key_name}' is not a valid evdev key name")
        # Convert the name to its numeric Linux key code (KEY_F8 -> 66).
        self.key_code = getattr(ecodes, key_name)
        self.on_press = on_press      # callback invoked when the key goes down
        self.on_release = on_release  # callback invoked when the key goes up
        self._devices = self._find_keyboards()  # open all matching keyboard devices now
        self._running = True          # flipped False by stop() to end the loop

    def _find_keyboards(self):
        """Open every keyboard device that reports our chosen hotkey."""
        # If a specific device was forced in config, use ONLY that one.
        if config.KEYBOARD_DEVICE_PATH:
            return [evdev.InputDevice(config.KEYBOARD_DEVICE_PATH)]

        devices = []  # will hold one InputDevice per matching keyboard
        for path in list_devices():            # e.g. /dev/input/event0..N
            try:
                dev = evdev.InputDevice(path)  # open the device (needs 'input' group membership)
            except OSError:
                continue                       # unreadable device (permissions) -- just skip it
            # capabilities() returns what events a device can emit; we want
            # only devices whose EV_KEY list contains our hotkey's code,
            # which filters out mice, webcams, and power buttons.
            caps = dev.capabilities().get(ecodes.EV_KEY, [])
            if self.key_code in caps:
                devices.append(dev)

        if not devices:
            # Nothing matched: give actionable fixes instead of a bare crash.
            raise RuntimeError(
                "No accessible keyboard device exposes the configured hotkey.\n"
                "Fixes to try:\n"
                "  1) sudo usermod -aG input $USER   (then log out & back in)\n"
                "  2) run `evtest` to find the right /dev/input/eventX and set "
                "AWF_KEYBOARD_DEVICE to it\n"
                "  3) pick a different AWF_HOTKEY that your keyboard actually has"
            )
        return devices

    def run(self):
        """Thread body: poll all keyboards forever and dispatch press/release."""
        sel = selectors.DefaultSelector()       # one epoll handle watching every device
        for dev in self._devices:
            sel.register(dev, selectors.EVENT_READ)  # wake us when a device has data

        while self._running:
            # Block up to 1s for input. The timeout is what lets us notice
            # _running became False and exit promptly.
            for key, _ in sel.select(timeout=1):
                dev = key.fileobj               # the InputDevice that has events waiting
                try:
                    for event in dev.read():    # drain ALL queued events from that device
                        # Ignore non-key events (mouse motion, syn events...)
                        # and keys that aren't ours (every other letter typed).
                        if event.type != ecodes.EV_KEY or event.code != self.key_code:
                            continue
                        # value: 1=down, 0=up, 2=auto-repeat (holding the key
                        # floods the OS with repeats -- those must not retrigger
                        # on_press, which would wipe the buffer mid-recording)
                        if event.value == 1:
                            self.on_press()     # key down -> start recording
                        elif event.value == 0:
                            self.on_release()   # key up -> stop + transcribe
                        # value == 2 (auto-repeat) is deliberately ignored.
                except (OSError, BlockingIOError):
                    continue                    # device vanished (unplugged) -- skip it this round

    def stop(self):
        self._running = False  # next 1s timeout ends the loop cleanly
