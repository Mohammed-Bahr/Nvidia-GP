# Arabic Whisper Flow (`SRC`)

This directory contains a local Linux desktop application for push-to-talk Arabic dictation:

```text
hold hotkey → record microphone → release → Whisper transcription
           → Arabic cleanup → clipboard/paste at the cursor
```

Whisper runs locally. Cleanup is deterministic string processing, not a second model, and text is delivered through the operating-system clipboard and `ydotool`.

## Files

| File | Responsibility |
| --- | --- |
| `main.py` | Application entry point and orchestration |
| `config.py` | Settings and `AWF_*` environment overrides |
| `hotkey.py` | Global keyboard listener using Linux `evdev` |
| `recorder.py` | Persistent microphone stream and audio buffer |
| `transcriber.py` | Loads and runs OpenAI Whisper |
| `arabic_clean.py` | Rule-based Arabic post-processing |
| `typer_out.py` | Clipboard, paste, and legacy typing output |
| `gui.py` | Always-on-top recording/processing overlay |
| `convert_finetuned_to_openai.py` | Converts Hugging Face Whisper weights to OpenAI `.pt` |
| `setup.sh` | Fedora setup and launch script |
| `requirements.txt` | Python dependencies |
| `README.md` | This guide |

`__pycache__/` and `.ruff_cache/` are generated caches, not application source.

## Overall architecture

`main.py` creates the Tkinter root and `OverlayGUI`, opens the microphone through `Recorder`, and loads Whisper once through `Transcriber`. It then creates a `HotkeyListener` with press/release callbacks.

The lifecycle of one dictation is:

1. Key down: acquire the processing lock, show the recording overlay, and call `Recorder.start()`.
2. While held: the persistent audio callback copies microphone blocks into an in-memory list.
3. Key up: call `Recorder.stop()`; show processing, then start a daemon worker thread.
4. Worker: transcribe, clean, and deliver the text.
5. Finally: release the lock and hide the overlay, even if a later step fails.

The lock rejects a new session while the previous clip is processing. The Tkinter event loop stays in the main thread; worker callbacks use `root.after(...)` to update the GUI safely.

```text
HotkeyListener.on_press → Recorder.start → GUI recording
HotkeyListener.on_release → Recorder.stop → GUI processing
                              ↓
                Transcriber.transcribe
                              ↓
                    clean_transcript
                              ↓
                        type_text
                              ↓
                         GUI hide
```

## Runtime files

### `config.py`

This is the central configuration module. Values are read at import time, so environment variables must be set before starting Python.

| Setting | Default | Meaning |
| --- | --- | --- |
| `HOTKEY` | `KEY_F8` | Valid Linux `evdev` key name |
| `KEYBOARD_DEVICE_PATH` | empty | Auto-detect keyboards, or force `/dev/input/eventN` |
| `WHISPER_MODEL` | `../whisper_finetuned/model.pt` | Stock Whisper name or local OpenAI `.pt` |
| `WHISPER_LANGUAGE` | `ar` | Arabic transcription |
| `OUTPUT_MODE` | `both` | `paste`, `clipboard`, `type`, or `both` |
| `SAMPLE_RATE` | `16000` | Microphone rate expected by Whisper |
| `CHANNELS` | `1` | Mono audio |
| `INITIAL_PROMPT` | Arabic sentence | Biases decoding toward Arabic script |

Cleanup switches are controlled by `1`: `AWF_STRIP_TASHKEEL=0` keeps diacritics, `AWF_NORMALIZE_PUNCTUATION=0` keeps original punctuation, `AWF_REMOVE_FILLERS=1` removes configured fillers, and `AWF_SKIP_CLEANUP=1` uses the raw transcript after trimming.

### `hotkey.py`

`HotkeyListener` is a daemon thread reading raw kernel input events with `evdev`, avoiding display-server-specific global-hotkey APIs. It validates the key, opens the configured device or scans for devices exposing it, and uses a selector for readable events. Value `1` calls `on_press`, value `0` calls `on_release`, and value `2` (auto-repeat) is ignored. The user normally needs the Linux `input` group. `stop()` ends the loop.

### `recorder.py`

`Recorder` opens one `sounddevice.InputStream` during initialization and keeps it running. The PortAudio callback receives float32 blocks and copies them into `_frames` only while `_recording` is true. This avoids opening-delay clipping at the start of speech.

`start()` clears old frames and enables recording. `stop()` disables recording, concatenates blocks into a one-dimensional mono `numpy.float32` array, clears the buffer, and returns it. No recording returns an empty array. A lock protects state shared by the callback and hotkey thread. `close()` stops and closes the stream. A microphone-opening failure is printed and later clips will be empty.

### `transcriber.py`

`Transcriber` selects CUDA when available and CPU otherwise, then loads `config.WHISPER_MODEL` once with `whisper.load_model()`. Each call converts audio to float32 and uses fp16 only on CUDA.

Decoding forces Arabic transcription, uses `condition_on_previous_text=False`, an Arabic initial prompt, no-speech/hallucination thresholds, and `beam_size=5`. Independent clips avoid repetition loops caused by conditioning on previous Arabic output. CUDA out-of-memory during load or inference triggers a CPU reload/retry. The model must be an OpenAI-Whisper checkpoint; a Hugging Face `safetensors` checkpoint is not accepted directly.

### `arabic_clean.py`

This module has no model, GPU, or network dependency and intentionally does not reorder words. It strips Arabic diacritics/Quranic marks/tatweel, optionally removes standalone fillers such as `يعني`, `آه`, `طب`, and `طيب`, converts Latin punctuation `, ; ? %` to `، ؛ ؟ ٪`, fixes punctuation spacing, collapses repeated spaces, and trims the result.

`clean_transcript()` applies these steps according to `config.py`. With `SKIP_CLEANUP`, it only trims. Unexpected errors are caught and the raw transcript is returned. The filler set should stay synchronized with the older root-project lists.

### `typer_out.py`

Arabic is delivered by clipboard paste rather than character-by-character `ydotool type`, because keymap-based injection can corrupt non-ASCII text. Clipboard selection prefers `wl-copy` (Wayland), then `xclip` or `xsel` (X11). Paste checks `ydotool` and its per-user socket, then injects Ctrl+V using key codes; `YDOTOOL_SOCKET` can override the socket path.

`type_text()` supports `paste` (copy plus Ctrl+V), `clipboard` (copy only), `type` (legacy character typing), and `both` (the paste route, also leaving the clipboard populated). Failures degrade to clipboard-only and finally terminal output, so text is not silently discarded.

### `gui.py`

`OverlayGUI` creates a borderless, always-on-top Tkinter window, initially hidden, 280×64 pixels, centered near the bottom of the primary screen. Rounded corners are a smooth Canvas polygon; a transparent color hides the outer corners where supported.

`show_recording()` displays `جاري التسجيل...` with five animated red bars. `show_processing()` displays `جاري التفريغ والتنظيم...` with three pulsing blue dots. Frames are redrawn and scheduled with `after()` at about 16 fps. `hide()` cancels animation and withdraws the window. It is intended to work on X11 and GNOME/Wayland through XWayland.

### `main.py`

This is the composition root. It owns the Tk event loop and wires every runtime module together. The hotkey thread and audio callback do not run Whisper; inference happens in a daemon worker so input and GUI handling remain responsive. On shutdown, `finally` stops the listener and closes the recorder.

## Checkpoint conversion

`convert_finetuned_to_openai.py` is a build-time utility. It expects `../whisper_finetuned/model.safetensors`, maps Hugging Face parameter names to OpenAI-Whisper names, adds fixed Whisper-small dimensions in `DIMS`, and writes `../whisper_finetuned/model.pt`.

The mapping covers encoder convolutions, positions, attention, feed-forward layers, norms, decoder self/cross attention, and token embeddings. OpenAI Whisper ties `decoder.proj_out.weight` to `decoder.token_embedding.weight`, so a separate output-projection tensor is intentionally omitted. Re-run the converter after every new fine-tune. It imports `safetensors`, which is not currently listed in `requirements.txt`; install it separately when using this utility.

## Installation and running

`setup.sh` is Fedora-oriented. It installs PortAudio, FFmpeg, `ydotool`, Wayland clipboard support, and Python headers; enables `ydotoold`; adds the current user to the `input` group; prepares the shared `.venv-1`; checks for CUDA PyTorch; and launches the app.

```bash
./setup.sh
./setup.sh --install-only
../.venv-1/bin/python main.py
```

The runtime additionally needs a working microphone, readable keyboard event devices, FFmpeg, Tkinter, and a running `ydotoold` daemon for automatic paste. Clipboard/terminal fallback remains available if paste dependencies are absent.

## Python dependencies

`requirements.txt` declares `openai-whisper` for model loading, `torch` for CPU/CUDA inference, `sounddevice` for PortAudio capture, `numpy` for audio arrays, `evdev` for raw keyboard events, and `transformers`/`sentencepiece` for retained compatibility/tooling. The runtime modules here do not use transformers for transcription or cleanup.

Named stock Whisper models may download on first use. The configured local `.pt` checkpoint must already exist.

## Troubleshooting and limitations

- **No accessible keyboard:** join the `input` group, log in again, or set `AWF_KEYBOARD_DEVICE` to the correct event device.
- **Empty recordings:** check PortAudio and microphone permissions; initialization errors are printed by `Recorder`.
- **CUDA OOM:** choose a smaller model or allow CPU fallback.
- **No paste:** verify `ydotoold`, its socket, and `wl-copy`, `xclip`, or `xsel`.
- **No overlay:** check Tk/XWayland or X11; output and transcription are separate from the overlay.

The implementation supports one global hotkey and one in-flight transcription. It has no settings UI or silence-based auto-stop, buffers a clip in memory until key release, and positions the overlay using the primary screen dimensions.
