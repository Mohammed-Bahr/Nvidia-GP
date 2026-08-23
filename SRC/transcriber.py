"""
Loads openai-whisper (torch backend) ONCE at startup and reuses it for
every recording -- reloading per-request would make each transcription
take much longer than it needs to.

No fine-tuning: this is the stock pretrained checkpoint, run as-is.
"""
import numpy as np  # audio arrives as a numpy array
import torch  # PyTorch -- needed for CUDA detection and OOM error handling
import whisper  # OpenAI's openai-whisper package (the .transcribe() API)

import config


class Transcriber:
    def __init__(self):
        # Prefer the GPU (much faster); fall back to CPU if none exists.
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_name = config.WHISPER_MODEL  # path to fine-tuned .pt or a stock name
        self.model = self._load_model(self.model_name, self.device)

    def _load_model(self, name, device):
        """Load the model onto `device`, falling back to CPU if VRAM runs out."""
        print(f"[transcriber] loading whisper '{name}' on {device} ...")
        try:
            model = whisper.load_model(name, device=device)  # reads .pt file (or downloads stock models) into GPU/CPU memory
            self.device = device                             # record where we actually ended up
            print(f"[transcriber] ready on {device}")
            return model
        except torch.cuda.OutOfMemoryError:
            # 6GB cards can't fit large-v3. Retry once on CPU rather than crash.
            if device == "cuda":
                print(
                    f"[transcriber] CUDA out of memory loading '{name}' "
                    f"(6GB cards can struggle with large models). Falling back to CPU. "
                    f"Consider AWF_WHISPER_MODEL=medium or a finetuned small for GPU speed."
                )
                return self._load_model(name, "cpu")  # recurse with device="cpu"
            raise  # already on CPU and still failing -> nothing left to try

    def transcribe(self, audio: np.ndarray) -> str:
        """One recording in (float32 mono @16kHz), transcript text out."""
        if audio.size == 0:
            return ""                       # empty clip -> empty string
        audio = audio.astype(np.float32)    # defensive copy of dtype
        fp16 = self.device == "cuda"        # half-precision math on GPU = ~2x faster; CPU needs fp32
        # Arabic-tuned decoding:
        # - condition_on_previous_text=False: each clip is independent;
        #   conditioning is the classic Whisper Arabic repetition-loop trap.
        # - initial_prompt biases the decoder toward real Arabic script.
        # - no_speech_threshold drops phantom words Whisper invents over
        #   leading/trailing silence while holding the key.
        kwargs = dict(
            language=config.WHISPER_LANGUAGE,          # force Arabic ("ar")
            fp16=fp16,                                 # half precision only makes sense on GPU
            task="transcribe",                         # (vs "translate", which would output English)
            condition_on_previous_text=False,          # don't feed previous clip's text back in
            no_speech_threshold=0.6,                   # drop segments Whisper thinks are silence
            logprob_threshold=-1.0,                    # discard very low-confidence decodes
            compression_ratio_threshold=2.4,           # catch repetition loops _recording(gibberish repeats)
            beam_size=5,                               # search 5 candidate outputs, pick best
        )
        prompt = getattr(config, "INITIAL_PROMPT", "")  # optional hint text
        if prompt:
            kwargs["initial_prompt"] = prompt          # steers decoder toward Arabic script
        try:
            result = self.model.transcribe(audio, **kwargs)
        except torch.cuda.OutOfMemoryError:
            # Model loaded fine but THIS clip was too long/big for remaining VRAM.
            print("[transcriber] CUDA OOM during transcription, retrying on CPU")
            torch.cuda.empty_cache()                   # release cached GPU blocks
            self.model = self._load_model(self.model_name, "cpu")  # permanently move to CPU
            kwargs["fp16"] = False                     # fp16 is invalid on most CPUs
            result = self.model.transcribe(audio, **kwargs)        # retry the same audio
        # result["text"] holds the decoded string; strip stray whitespace.
        return result.get("text", "").strip()
