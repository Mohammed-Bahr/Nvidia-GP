"""
Delivers the final text: clipboard copy and/or paste at the cursor.

Why paste instead of typing character-by-character? The installed ydotool
(0.x) injects raw uinput key events through a US keymap, so non-ASCII Arabic
characters get dropped or garbled. Pasting from the OS clipboard is
layout-agnostic, instant, and preserves every Unicode codepoint.

Clipboard tool is auto-detected: wl-copy/wl-paste on Wayland,
xclip (or xsel) on X11. Ctrl+V is injected via ydotool, which works under
both X11 and Wayland because it goes through uinput at kernel level.

Requires:
    sudo dnf install ydotool wl-clipboard      # Wayland session
    # or xclip for an X11 session
    sudo systemctl enable --now ydotool        # starts the ydotoold daemon
"""

import os  # for uid lookup (ydotool socket path) and env vars
import shutil  # shutil.which() = "is this program installed and on PATH?"
import subprocess  # runs external commands: wl-copy, xclip, ydotool

import config


class _DeliveryError(Exception):
    """Raised internally when any delivery step fails; caught by type_text()."""
    pass


def _run(cmd, **kwargs):
    """Run an external command quietly: hide output, raise on nonzero exit."""
    return subprocess.run(
        cmd,
        stdout=subprocess.DEVNULL,  # discard stdout
        stderr=subprocess.DEVNULL,  # discard stderr
        check=True,                 # CalledProcessError if exit code != 0
        **kwargs,                   # extra args like input=...
    )


def _copy_to_clipboard(text: str):
    """Put text on the system clipboard; raises _DeliveryError on failure."""
    if shutil.which("wl-copy"):     # Wayland clipboard tool present?
        # wl-copy forks a daemon that serves paste requests; detach its stdio
        # so subprocess.run doesn't block on it.
        proc = subprocess.Popen(
            ["wl-copy", text],          # text passed as argument -- no shell quoting issues with Arabic
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,     # detach from our process group (wl-copy stays alive as a daemon)
        )
        proc.wait(timeout=5)            # wait briefly for it to take ownership of the clipboard
        return
    if shutil.which("xclip"):           # X11 fallback #1
        # feed text via stdin; -selection clipboard targets Ctrl+C/Ctrl+V clipboard
        _run(["xclip", "-selection", "clipboard"], input=text.encode("utf-8"))
        return
    if shutil.which("xsel"):            # X11 fallback #2
        _run(["xsel", "--clipboard", "--input"], input=text.encode("utf-8"))
        return
    raise _DeliveryError(
        "no clipboard tool found (install wl-clipboard or xclip)"
    )


def _paste_at_cursor():
    """Synthesize Ctrl+V via ydotool so the text lands wherever focus is."""
    if shutil.which("ydotool") is None:
        raise _DeliveryError("ydotool not found (sudo dnf install ydotool)")
    # ydotool talks to its daemon through a unix socket. Default location:
    # /run/user/<your-uid>/.ydotool_socket (overridable via YDOTOOL_SOCKET).
    socket_path = os.environ.get(
        "YDOTOOL_SOCKET", f"/run/user/{os.getuid()}/.ydotool_socket"
    )
    if not os.path.exists(socket_path):
        raise _DeliveryError(
            f"ydotool socket not found at {socket_path}; is ydotoold running? "
            "(sudo systemctl enable --now ydotool)"
        )
    # key 29=CTRL down, 47=V down/up, 29 up  (works on old and new ydotool)
    # Format "code:value": 1=press, 0=release. Sequence: hold CTRL, tap V, release CTRL.
    _run(["ydotool", "key", "29:1", "47:1", "47:0", "29:0"])


def _type_text_ydotool(text: str):
    """Legacy char-by-char route. Only reliable for ASCII; kept as fallback."""
    try:
        _run(["ydotool", "type", "--", text])  # "--" ends option parsing so text starting with "-" is safe
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise _DeliveryError(f"ydotool type failed ({e})")


def type_text(text: str):
    """
    Deliver `text` according to config.OUTPUT_MODE:
      paste     -> clipboard + Ctrl+V
      clipboard -> clipboard only
      type      -> ydotool types it out (ASCII-safe)
      both      -> paste AND keep a copy on the clipboard
    On any failure the text is printed to the terminal instead of being lost.
    """
    if not text:
        return                        # nothing to deliver

    mode = getattr(config, "OUTPUT_MODE", "both")  # read mode defensively
    delivered = False                  # becomes True once text landed somewhere
    errors = []                        # collect problems to report at the end

    if mode in ("paste", "both"):
        try:
            _copy_to_clipboard(text)   # step 1: put text on clipboard
            _paste_at_cursor()         # step 2: synthesize Ctrl+V in the focused window
            delivered = True
        except (_DeliveryError, subprocess.SubprocessError) as e:
            errors.append(f"paste failed: {e}")

    if mode == "clipboard":
        try:
            _copy_to_clipboard(text)
            delivered = True
        except (_DeliveryError, subprocess.SubprocessError) as e:
            errors.append(f"clipboard copy failed: {e}")

    if mode == "type":
        try:
            _type_text_ydotool(text)
            delivered = True
        except _DeliveryError as e:
            errors.append(str(e))

    # Fallback chain: paste-mode failure degrades to plain clipboard copy,
    # then to just printing -- the transcript is never silently lost.
    if not delivered:
        try:
            _copy_to_clipboard(text)   # last-chance attempt: at least get it onto the clipboard
            delivered = True
            print("[typer] fell back to clipboard-only delivery")
        except (_DeliveryError, subprocess.SubprocessError) as e:
            errors.append(f"clipboard fallback failed: {e}")

    if not delivered:
        # Absolute worst case: print the transcript so nothing is lost.
        print("[typer] could not deliver text automatically:")
        for err in errors:
            print(f"[typer]   - {err}")
        print(f"[typer] Transcript:\n{text}")
    elif errors:
        # Delivered OK, but mention anything that went wrong along the way.
        for err in errors:
            print(f"[typer] {err}")
