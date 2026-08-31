# Running Arabic Whisper Flow on Windows

**Don't use WSL for this.** WSL is a separate Linux environment — it can't
see your physical keyboard as a global hotkey source, and it can't type
into Windows apps running outside it. This app needs to run as a normal
Windows program.

Two files had to be rewritten because the originals depended on
Linux-only tech:
- `hotkey.py` used `evdev` (reads `/dev/input/eventX`, Linux kernel only)
  → now uses the `keyboard` library, which installs a Windows keyboard hook.
- `typer_out.py` used `ydotool` (Linux uinput, CLI tool) → now copies the
  transcribed text to the clipboard and sends Ctrl+V, which is the most
  reliable way to inject Arabic/RTL text into an arbitrary Windows app.

Everything else (`gui.py`, `recorder.py`, `transcriber.py`, `formatter.py`,
`main.py`) is unchanged and already cross-platform.

## Steps

### 1. Install Python
Get Python 3.10 or 3.11 from python.org (not the Microsoft Store version —
it can cause packaging issues). During install, check **"Add python.exe to
PATH"**.

### 2. Install ffmpeg
Whisper needs `ffmpeg` on PATH.
```powershell
winget install ffmpeg
```
Close and reopen your terminal afterward so PATH updates.

### 3. Create the virtual environment
```powershell
cd path\to\this\folder
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-windows.txt
```
(Use `requirements-windows.txt`, not the original `requirements.txt` — it
drops `evdev`, which won't install on Windows, and adds `keyboard` +
`pyperclip`.)

### 4. Install PyTorch with CUDA (for your GPU)
The plain `torch` from step 3 may install CPU-only. Check
https://pytorch.org/get-started/locally/ for the exact command for your
CUDA version, e.g.:
```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### 5. Replace the two OS-specific files
Copy the new `hotkey.py`, `typer_out.py`, and `config.py` from this
folder into your app folder, overwriting the originals.

### 6. Microphone permission
Windows may block mic access for desktop apps by default. Check
**Settings → Privacy & security → Microphone** and make sure "Let apps
access your microphone" is on.

### 7. Run it
```powershell
python main.py
```
Hold **F8** (default), speak Arabic, release. The overlay bar should show
recording/processing state, and the text should appear wherever your
cursor is via clipboard-paste.

## Troubleshooting
- **Hotkey does nothing** — some setups need the terminal running the
  script to not be restricted; try running it once from a terminal opened
  normally. Also double check `AWF_HOTKEY` is a name `keyboard` recognizes
  (`f8`, `f9`, `right ctrl`, `pause`, `right alt`, etc.) — not the old
  evdev-style `KEY_F8`.
- **Nothing gets pasted** — make sure the app you're focused in accepts
  Ctrl+V (most do). If clipboard managers interfere, temporarily disable
  them to test.
- **`ffmpeg` not found** — reopen your terminal after installing it, or
  add its folder to PATH manually.
- **CUDA out of memory** — same behavior as before: the app falls back to
  CPU automatically, or set `AWF_WHISPER_MODEL=medium`.
- **`whisper_finetuned/model.pt` missing** — that file still needs to
  exist one folder up from this app folder, same as on Linux; copy it
  over or re-run `convert_finetuned_to_openai.py` (it's plain Python/torch,
  works unchanged on Windows).
