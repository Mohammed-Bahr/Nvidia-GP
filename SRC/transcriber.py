"""
Loads Cohere Transcribe Arabic (transformers backend) ONCE at startup and
reuses it for every recording -- replaces the old openai-whisper backend.

Cohere Transcribe Arabic is a 2B-parameter Conformer encoder-decoder ASR
model, natively supported in `transformers` (no .pt conversion needed).

IMPORTANT: this is a gated model on Hugging Face. Before this will work:
  1. Visit https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026
     while logged in, and accept the terms.
  2. Log in locally so the download is authorized:
         huggingface-cli login
     (paste a token from https://huggingface.co/settings/tokens)

Install:
    pip install "transformers>=5.4.0" torch huggingface_hub soundfile librosa sentencepiece protobuf accelerate
"""
import numpy as np
import torch
from transformers import AutoProcessor, CohereAsrForConditionalGeneration

import config


class Transcriber:
    def __init__(self):
        self.model_name = config.ASR_MODEL
        self.language = config.ASR_LANGUAGE
        print(f"[transcriber] loading '{self.model_name}' ...")
        self.processor = AutoProcessor.from_pretrained(self.model_name)
        self.model = self._load_model("auto")
        print(f"[transcriber] ready on {self.model.device}")

    def _load_model(self, device_map):
        return CohereAsrForConditionalGeneration.from_pretrained(
            self.model_name, device_map=device_map
        )

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size == 0:
            return ""
        audio = audio.astype(np.float32)
        try:
            return self._run(audio)
        except torch.cuda.OutOfMemoryError:
            print("[transcriber] CUDA OOM, retrying on CPU")
            torch.cuda.empty_cache()
            self.model = self._load_model("cpu")
            return self._run(audio)

    def _run(self, audio: np.ndarray) -> str:
        inputs = self.processor(
            audio,
            sampling_rate=config.SAMPLE_RATE,
            return_tensors="pt",
            language=self.language,
        )
        audio_chunk_index = inputs.get("audio_chunk_index")
        inputs.to(self.model.device, dtype=self.model.dtype)

        outputs = self.model.generate(**inputs, max_new_tokens=256)
        text = self.processor.decode(
            outputs,
            skip_special_tokens=True,
            audio_chunk_index=audio_chunk_index,
            language=self.language,
        )
        if isinstance(text, list):
            text = " ".join(t.strip() for t in text if t)
        return text.strip()