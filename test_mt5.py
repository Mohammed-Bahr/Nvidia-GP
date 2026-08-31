import time
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

print ("bismillah")
# ============================================================
# CONFIG
# ============================================================

MODEL_PATH = r"M:\checkpoint-2514-20260831T081806Z-1-001\checkpoint-2514"


# ============================================================
# LOAD MODEL
# ============================================================

print("=" * 60)
print("LOADING MODEL")
print("=" * 60)

start_time = time.perf_counter()

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSeq2SeqLM.from_pretrained(
    MODEL_PATH
)

model.eval()

load_time = time.perf_counter() - start_time

print(f"\nModel loaded successfully.")
print(f"Load time: {load_time:.2f} seconds")


# ============================================================
# SUMMARIZATION FUNCTION
# ============================================================

def summarize(text):
    start_time = time.perf_counter()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        summary_ids = model.generate(
            inputs["input_ids"],
            max_length=80,
            min_length=20,
            num_beams=4,
            early_stopping=True
        )

    summary = tokenizer.decode(
        summary_ids[0],
        skip_special_tokens=True
    )

    inference_time = time.perf_counter() - start_time

    return summary, inference_time


# ============================================================
# TEST
# ============================================================

test_text = """
صباح الخير يا مريم صباح النور يا احمد انا احمد وهتكلم عن التصميم
وانا مريم وهتكلم عن التسجيل تمام نراجع الشغل يوم الخميس
"""

print("\n" + "=" * 60)
print("INPUT")
print("=" * 60)

print(test_text)

summary, inference_time = summarize(test_text)

print("\n" + "=" * 60)
print("SUMMARY")
print("=" * 60)

print(summary)

print("\n" + "=" * 60)
print("PERFORMANCE")
print("=" * 60)

print(f"Model load time: {load_time:.2f} seconds")
print(f"Summarization time: {inference_time:.2f} seconds")