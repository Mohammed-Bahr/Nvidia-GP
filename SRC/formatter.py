"""
Second pass over the raw transcript: your fine-tuned mT5 checkpoint
(trained on summarizdataset.csv) summarizes and cleans it -- this is
summarization, not light cleanup, so the output will be shorter than
what was said and will drop specific wording. That's intentional per
how the checkpoint was trained (see Fine_Tuned_Transcript_Processing.ipynb).

Pipeline, matching the training notebook exactly:
    1. remove_repeated_letters  (collapse "بكرةةةة" -> "بكرة")
    2. remove_diacritics
    3. remove_extra_spaces
    4. remove_fillers           ("يعني", "طيب", "تمام", etc.)
    5. prefix with "تلخيص: "    (the task prefix the model was trained on)
    6. generate (beam search, max_length=80, min_length=20)

If the model can't be loaded or errors, we fall back to the raw transcript
so the app never just does nothing.
"""
import re

import torch

import config

MT5_MODEL = config.MT5_MODEL          # path to your checkpoint-2500 folder
MT5_TOKENIZER = config.MT5_TOKENIZER  # base tokenizer, not saved in the checkpoint
FORMATTER_DEVICE = config.FORMATTER_DEVICE

_SUMMARY_PREFIX = "تلخيص: "

_FILLERS = [
    "يعني", "امم", "ااه", "آه", "بص", "بصي",
    "طيب", "طب", "ماشي", "تمام", "اوكي",
    "ممم", "اه", "همم",
]
_FILLER_PATTERN = re.compile(r'\b(?:' + '|'.join(_FILLERS) + r')\b')
_DIACRITICS_PATTERN = re.compile(r"""ّ|َ|ً|ُ|ٌ|ِ|ٍ|ْ|ـ""", re.VERBOSE)
_REPEATED_LETTER_PATTERN = re.compile(r'(.)\1{2,}')
_EXTRA_SPACE_PATTERN = re.compile(r'\s+')


def _remove_repeated_letters(text):
    return _REPEATED_LETTER_PATTERN.sub(r'\1', text)


def _remove_diacritics(text):
    return _DIACRITICS_PATTERN.sub('', text)


def _remove_extra_spaces(text):
    return _EXTRA_SPACE_PATTERN.sub(' ', text).strip()


def _remove_fillers(text):
    return _remove_extra_spaces(_FILLER_PATTERN.sub('', text))


def _preprocess(text):
    text = _remove_repeated_letters(text)
    text = _remove_diacritics(text)
    text = _remove_extra_spaces(text)
    return text


print(f"[formatter] Loading mT5 checkpoint ({MT5_MODEL})...")
_tokenizer = None
_model = None
_device = None
try:
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

    _tokenizer = AutoTokenizer.from_pretrained(MT5_TOKENIZER)
    _model = AutoModelForSeq2SeqLM.from_pretrained(MT5_MODEL)

    if FORMATTER_DEVICE >= 0 and torch.cuda.is_available():
        _device = torch.device(f"cuda:{FORMATTER_DEVICE}")
    else:
        _device = torch.device("cpu")
    _model.to(_device)
    _model.eval()
    print(f"[formatter] ready on {_device}")
except Exception as e:
    print(f"[formatter] failed to load mT5 checkpoint ({e}), will use raw transcript")


def clean_transcript(raw_text: str) -> str:
    if not raw_text.strip():
        return raw_text
    if config.SKIP_CLEANUP:
        return raw_text
    if _model is None or _tokenizer is None:
        return raw_text

    try:
        processed = _preprocess(raw_text)
        text_with_prefix = _SUMMARY_PREFIX + _remove_fillers(processed)

        inputs = _tokenizer(
            text_with_prefix,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(_device)

        with torch.no_grad():
            summary_ids = _model.generate(
                inputs["input_ids"],
                max_length=80,
                min_length=20,
                num_beams=4,
                early_stopping=True,
            )

        summary = _tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary.strip() or raw_text
    except Exception as e:
        print(f"[formatter] mT5 failed ({e}), using raw transcript instead")
        return raw_text