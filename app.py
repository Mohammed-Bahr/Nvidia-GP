import os
import time
import threading
import tempfile

import tkinter as tk
from tkinter import filedialog, messagebox

# Replacing standard ttk with ttkbootstrap for modern dark blue styling
import ttkbootstrap as ttk
from ttkbootstrap.constants import *

from dotenv import load_dotenv
import torch
import sounddevice as sd
import soundfile as sf

from groq import Groq
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM


# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = r"M:\checkpoint-2514-20260831T081806Z-1-001\checkpoint-2514"

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

WHISPER_MODEL = "whisper-large-v3"
LANGUAGE = "ar"
PROMPT="""

في التسجيل سيوجد لغتين اللغة العربية المصرية و اللغة الإنجليزية (English)
يجب عليك كتابة الكلمات المنطوقة في التسجيل بنفس لغتها المنطوقة في التسجيل
لا تترجم اي لغة للأخري

"""

SAMPLE_RATE = 16000
CHANNELS = 1


# ============================================================
# GLOBALS
# ============================================================

device = torch.device("cpu")

tokenizer = None
model = None
groq_client = None

selected_audio_path = None
recording = False
recording_chunks = []
recording_stream = None


# ============================================================
# LOAD MODELS
# ============================================================

def load_models():
    global tokenizer, model, groq_client

    start = time.perf_counter()

    update_status("Loading mT5 model...", busy=True)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSeq2SeqLM.from_pretrained(
        MODEL_PATH
    ).to(device)

    model.eval()

    load_time = time.perf_counter() - start

    if not GROQ_API_KEY:
        raise ValueError(
            "GROQ_API_KEY environment variable was not found."
        )

    groq_client = Groq(
        api_key=GROQ_API_KEY
    )

    update_status(
        f"Ready — mT5 loaded in {load_time:.2f} seconds",
        busy=False
    )


# ============================================================
# MT5 SUMMARIZATION
# ============================================================

def summarize(text):
    start = time.perf_counter()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        summary_ids = model.generate(
            **inputs,
            max_length=80,
            min_length=20,
            num_beams=4,
            early_stopping=True
        )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    elapsed = time.perf_counter() - start

    return summary, elapsed


# ============================================================
# GROQ WHISPER
# ============================================================

def transcribe_audio(audio_path):
    start = time.perf_counter()

    with open(audio_path, "rb") as audio_file:

        transcription = groq_client.audio.transcriptions.create(
            file=audio_file,
            model=WHISPER_MODEL,
            prompt=PROMPT,
            response_format="json",
            temperature=0.0
        )

    elapsed = time.perf_counter() - start

    return transcription.text, elapsed


# ============================================================
# PROCESS AUDIO
# ============================================================

def process_audio():

    if not selected_audio_path:
        messagebox.showwarning(
            "No Audio",
            "Please upload or record an audio file first."
        )
        return

    process_button.config(state="disabled")

    thread = threading.Thread(
        target=process_audio_worker,
        daemon=True
    )

    thread.start()


def process_audio_worker():

    try:

        update_status("Transcribing audio with Whisper...", busy=True)

        transcript, whisper_time = transcribe_audio(
            selected_audio_path
        )

        set_text(transcript_box, transcript)

        update_status("Generating summary with mT5...", busy=True)

        summary, mt5_time = summarize(
            transcript
        )

        set_text(summary_box, summary)

        update_status(
            f"Finished | "
            f"Whisper: {whisper_time:.2f}s | "
            f"mT5: {mt5_time:.2f}s",
            busy=False
        )

    except Exception as e:

        update_status("Error occurred", busy=False)

        root.after(
            0,
            lambda: messagebox.showerror(
                "Error",
                str(e)
            )
        )

    finally:

        root.after(
            0,
            lambda: process_button.config(
                state="normal"
            )
        )


# ============================================================
# UPLOAD AUDIO
# ============================================================

def upload_audio():

    global selected_audio_path

    file_path = filedialog.askopenfilename(
        title="Select Audio File",
        filetypes=[
            (
                "Audio Files",
                "*.wav *.mp3 *.m4a *.mp4 *.ogg *.webm"
            ),
            ("All Files", "*.*")
        ]
    )

    if file_path:

        selected_audio_path = file_path

        audio_label.config(
            text=f"Selected: {os.path.basename(file_path)}"
        )

        update_status(
            "Audio selected. Ready to process.",
            busy=False
        )


# ============================================================
# RECORD AUDIO
# ============================================================

def audio_callback(indata, frames, time_info, status):

    if status:
        print(status)

    if recording:
        recording_chunks.append(
            indata.copy()
        )


def start_recording():

    global recording
    global recording_chunks
    global recording_stream

    if recording:
        return

    recording = True
    recording_chunks = []

    recording_stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        callback=audio_callback
    )

    recording_stream.start()

    record_button.config(
        text="Stop Recording",
        bootstyle="danger",
        command=stop_recording
    )

    update_status("Recording...", busy=True)


def stop_recording():

    global recording
    global recording_stream
    global selected_audio_path

    if not recording:
        return

    recording = False

    recording_stream.stop()
    recording_stream.close()

    record_button.config(
        text="Record Audio",
        bootstyle="info-outline",
        command=start_recording
    )

    if not recording_chunks:

        messagebox.showwarning(
            "Recording Error",
            "No audio was recorded."
        )
        update_status("Ready", busy=False)

        return

    audio_data = torch.cat(
        [
            torch.from_numpy(chunk)
            for chunk in recording_chunks
        ]
    ).numpy()

    temp_path = os.path.join(
        tempfile.gettempdir(),
        f"recording_{int(time.time())}.wav"
    )

    sf.write(
        temp_path,
        audio_data,
        SAMPLE_RATE
    )

    selected_audio_path = temp_path

    audio_label.config(
        text="Selected: Recorded audio"
    )

    update_status(
        "Recording saved. Ready to process.",
        busy=False
    )


# ============================================================
# GUI HELPERS
# ============================================================

def update_status(text, busy=False):

    def update():
        status_label.config(text=text)
        if busy:
            status_spinner.grid()
            status_spinner.start(10)
        else:
            status_spinner.stop()
            status_spinner.grid_remove()

    root.after(0, update)


def set_text(widget, text):

    def update():
        widget.delete("1.0", tk.END)
        widget.insert(tk.END, text)
        # Apply Right-To-Left tag across the inserted Arabic text
        widget.tag_add("rtl", "1.0", tk.END)

    root.after(0, update)


# ============================================================
# GUI
# ============================================================

# Dark Blue theme ("superhero")
root = ttk.Window(themename="superhero")

root.title("Arabic Audio Summarizer")

root.geometry("900x750")
root.minsize(750, 650)


# Main frame

main_frame = ttk.Frame(
    root,
    padding=20
)

main_frame.pack(
    fill=tk.BOTH,
    expand=True
)


# Header Frame (Title Left, Status & Spinner Top-Right)

header_frame = ttk.Frame(main_frame)
header_frame.pack(
    fill=tk.X,
    pady=(0, 15)
)

title_label = ttk.Label(
    header_frame,
    text="Arabic Audio Summarizer",
    font=("Segoe UI", 22, "bold"),
    bootstyle="primary"
)
title_label.pack(
    side=tk.LEFT
)

# Top-Right Status & Spinner Container
status_frame = ttk.Frame(header_frame)
status_frame.pack(
    side=tk.RIGHT,
    anchor=tk.E
)

status_label = ttk.Label(
    status_frame,
    text="Starting...",
    bootstyle="info",
    font=("Segoe UI", 10, "italic")
)
status_label.pack(
    side=tk.LEFT,
    padx=(0, 8)
)

status_spinner = ttk.Progressbar(
    status_frame,
    mode="indeterminate",
    bootstyle="info-striped",
    length=70
)
status_spinner.pack(
    side=tk.LEFT
)
status_spinner.grid_remove()  # Hidden by default until busy=True


# Audio controls

controls_frame = ttk.Frame(main_frame)

controls_frame.pack(
    fill=tk.X,
    pady=10
)


upload_button = ttk.Button(
    controls_frame,
    text="Upload Audio",
    bootstyle="secondary-outline",
    command=upload_audio
)

upload_button.pack(
    side=tk.LEFT,
    padx=5
)


record_button = ttk.Button(
    controls_frame,
    text="Record Audio",
    bootstyle="info-outline",
    command=start_recording
)

record_button.pack(
    side=tk.LEFT,
    padx=5
)


process_button = ttk.Button(
    controls_frame,
    text="Transcribe and Summarize",
    bootstyle="primary",
    command=process_audio
)

process_button.pack(
    side=tk.LEFT,
    padx=5
)


# Selected audio

audio_label = ttk.Label(
    main_frame,
    text="No audio selected",
    bootstyle="muted"
)

audio_label.pack(
    anchor=tk.W,
    pady=(5, 15)
)


# Transcript

transcript_label = ttk.Label(
    main_frame,
    text="Transcript",
    font=("Segoe UI", 13, "bold")
)

transcript_label.pack(
    anchor=tk.W
)


transcript_box = tk.Text(
    main_frame,
    height=10,
    wrap=tk.WORD,
    font=("Traditional Arabic", 14),
    bg="#1a252f",
    fg="#ffffff",
    insertbackground="#ffffff",
    selectbackground="#3498db",
    relief="flat",
    highlightthickness=1,
    highlightbackground="#2c3e50",
    padx=10,
    pady=8
)

transcript_box.tag_configure("rtl", justify="right")

transcript_box.pack(
    fill=tk.BOTH,
    expand=True,
    pady=(5, 15)
)


# Summary

summary_label = ttk.Label(
    main_frame,
    text="Summary",
    font=("Segoe UI", 13, "bold")
)

summary_label.pack(
    anchor=tk.W
)


summary_box = tk.Text(
    main_frame,
    height=6,
    wrap=tk.WORD,
    font=("Traditional Arabic", 14),
    bg="#1a252f",
    fg="#ffffff",
    insertbackground="#ffffff",
    selectbackground="#3498db",
    relief="flat",
    highlightthickness=1,
    highlightbackground="#2c3e50",
    padx=10,
    pady=8
)

summary_box.tag_configure("rtl", justify="right")

summary_box.pack(
    fill=tk.BOTH,
    expand=True,
    pady=(5, 10)
)


# ============================================================
# STARTUP
# ============================================================

def startup():

    try:
        load_models()

    except Exception as e:

        messagebox.showerror(
            "Startup Error",
            str(e)
        )

        root.destroy()


threading.Thread(
    target=startup,
    daemon=True
).start()


root.mainloop()