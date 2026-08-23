"""
Arabic Whisper Flow -- entry point.

Flow:
  hold hotkey  -> gui shows "recording", mic frames are buffered
  release key  -> gui shows "processing", audio is transcribed by the
                  fine-tuned Whisper model on a background thread
                  -> rule-based Arabic cleanup (tashkeel strip, Arabic
                     punctuation ، ؛ ؟, spacing)
                  -> text is copied to the clipboard and pasted at the
                     cursor via ydotool Ctrl+V (Unicode-safe for Arabic)
                  -> gui hides

See README.md for one-time setup (permissions, ydotool, ffmpeg, etc).
"""
import threading  # lets us run transcription on a background thread so the GUI never freezes
import tkinter as tk  # GUI toolkit -- hosts the always-on-top overlay window

import config  # our central settings (hotkey name, model path, output mode...)
from recorder import Recorder  # microphone buffering (start/stop capture)
from transcriber import Transcriber  # Whisper model wrapper (audio in -> text out)
from arabic_clean import clean_transcript  # rule-based Arabic text post-processing
from typer_out import type_text  # delivers final text: clipboard + paste at cursor
from hotkey import HotkeyListener  # background thread reading raw keyboard events
from gui import OverlayGUI  # the small animated pill shown while recording


def main():
    # --- create the Tk root window and the overlay drawn inside it ---
    root = tk.Tk()                 # the hidden master window Tkinter needs
    gui = OverlayGUI(root)         # pill widget; starts withdrawn (invisible)

    # --- open the microphone stream once, up front ---
    recorder = Recorder()          # stream runs continuously; callback buffers frames only while recording

    # --- load the AI model into GPU/CPU memory ---
    print("[main] loading Whisper model, this can take a while on first run...")
    transcriber = Transcriber()  # loaded once, reused for every recording

    # Guards against overlapping runs: pressing the hotkey again while a
    # transcription is still in flight would otherwise interleave typing
    # and race the GUI state. New presses during processing are ignored.
    # All hotkey callbacks run on the single listener thread, so a plain
    # bool + the lock's atomic acquire are enough for correctness.
    processing_lock = threading.Lock()  # held from key-release until typing finishes
    session_active = False              # True between an accepted press and its release

    def process_recording(audio):
        """Runs on a background thread: transcript -> clean -> type."""
        nonlocal session_active      # we reassign this variable from main()'s scope
        try:
            raw_text = transcriber.transcribe(audio)  # 1) audio -> Arabic text via Whisper
            if not raw_text:                          # nothing intelligible was said
                print("[main] no speech detected")
                root.after(0, gui.hide)               # schedule hide on the GUI thread (Tk is not thread-safe)
                return
            print(f"[main] raw transcript: {raw_text}")
            final_text = clean_transcript(raw_text)   # 2) punctuation/tashkeel/spacing fixes
            print(f"[main] final transcript: {final_text}")
            type_text(final_text)                     # 3) clipboard + Ctrl+V at cursor
        finally:
            # Always release the lock and reset state, even if something crashed,
            # otherwise the app would refuse all future recordings.
            processing_lock.release()
            session_active = False
            root.after(0, gui.hide)                   # hide the pill when done

    def on_press():
        """Called by the listener thread every time the hotkey goes DOWN."""
        nonlocal session_active
        # Try to take the lock WITHOUT waiting. If it's already taken,
        # a previous clip is still being processed -> ignore this press.
        if not processing_lock.acquire(blocking=False):
            return  # still working on the previous clip
        session_active = True                         # remember this press is valid
        root.after(0, gui.show_recording)             # show red "recording" pill (thread-safe via after)
        recorder.start()                              # begin buffering mic frames

    def on_release():
        """Called by the listener thread every time the hotkey goes UP."""
        nonlocal session_active
        if not session_active:
            return  # press was ignored, so this release belongs to no session
        audio = recorder.stop()                       # stop buffering, join frames into one numpy array
        if audio.size == 0:                           # zero-length recording (instant tap)
            processing_lock.release()                 # give the lock back immediately
            session_active = False
            root.after(0, gui.hide)                   # nothing to do, just hide the pill
            return
        # Hand the heavy work (Whisper + cleanup + typing) to a daemon thread;
        # daemon=True means it dies automatically if the main program exits.
        threading.Thread(target=process_recording, args=(audio,), daemon=True).start()
        root.after(0, gui.show_processing)            # switch pill to blue "processing" animation

    listener = HotkeyListener(config.HOTKEY, on_press, on_release)
    listener.start()                                  # spawns the evdev-reading thread

    print(f"[main] Ready. Hold '{config.HOTKEY}' to talk, release to transcribe & type.")
    print(f"[main] Output mode: {config.OUTPUT_MODE}. Press Ctrl+C in this terminal to quit.")

    try:
        root.mainloop()   # blocks here forever, pumping Tk events (animations live on this loop)
    finally:
        # Runs on Ctrl+C or any exit: shut down hardware cleanly.
        listener.stop()   # signal the hotkey thread to stop
        recorder.close()  # close the microphone stream


if __name__ == "__main__":  # only run main() when executed directly, not when imported
    main()
