"""
Central configuration for Arabic Whisper Flow (Windows build).
Everything here can be overridden with an environment variable of the
same name prefixed with AWF_, e.g.:
    set AWF_HOTKEY=f9 && python main.py
"""
import os

# ---------------------------------------------------------------------------
# Hotkey (push-to-talk): hold to record, release to transcribe.
# Must be a valid key name for the `keyboard` library, e.g. "f8", "f9",
# "right ctrl", "pause", "right alt". Avoid keys you type with often.
# ---------------------------------------------------------------------------
HOTKEY = os.environ.get("AWF_HOTKEY", "f8")

# ---------------------------------------------------------------------------
# ASR (transcription) settings -- Cohere Transcribe Arabic via transformers.
# This is a gated model: accept its terms on Hugging Face and run
# `huggingface-cli login` once before first use.
# ---------------------------------------------------------------------------
ASR_MODEL = os.environ.get("AWF_ASR_MODEL", "CohereLabs/cohere-transcribe-arabic-07-2026")
ASR_LANGUAGE = os.environ.get("AWF_ASR_LANGUAGE", "ar")

# ---------------------------------------------------------------------------
# Cleanup (second pass) -- your fine-tuned mT5 checkpoint. NOTE: this
# checkpoint was trained for SUMMARIZATION (see
# Fine_Tuned_Transcript_Processing.ipynb), so the output will be shorter
# than the raw transcript and will drop specific wording -- that's expected.
#
# The tokenizer was never saved into the checkpoint folder during training
# (Seq2SeqTrainer wasn't given a tokenizer/processing_class), so it's
# loaded separately from the base "google/mt5-small" and only the model
# weights come from your checkpoint.
# ---------------------------------------------------------------------------
MT5_MODEL = os.environ.get("AWF_MT5_MODEL", r"M:\Code\Nvidia-GP\checkpoint-2500")
MT5_TOKENIZER = os.environ.get("AWF_MT5_TOKENIZER", "google/mt5-small")
# Pipeline device: -1 = CPU, 0 = first GPU. CPU by default so the cleanup
# model never competes with the ASR model's GPU memory. Use
# AWF_FORMATTER_DEVICE=0 to force GPU.
FORMATTER_DEVICE = int(os.environ.get("AWF_FORMATTER_DEVICE", "-1"))
# If the model can't be loaded or errors out, the raw transcript is
# typed instead of failing the whole action.
SKIP_CLEANUP = os.environ.get("AWF_SKIP_CLEANUP", "0") == "1"

# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------
SAMPLE_RATE = 16000
CHANNELS = 1