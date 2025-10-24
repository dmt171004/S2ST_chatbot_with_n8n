import os
import torch
import evaluate
import pandas as pd
import librosa
from tqdm import tqdm
from datasets import load_dataset
from transformers import WhisperProcessor, WhisperForConditionalGeneration

# ✅ Import bộ lọc nhiễu
from services.filter_service.denoise import process_audio

# ====== CONFIG ======
MODEL_NAME = "openai/whisper-medium"   # hoặc model bạn fine-tune
LANGUAGE = "vi"
TASK = "transcribe"
SAVE_DIR = "./storage/output_audio_commonvoice"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ====== 1. Load Dataset ======
print("🔹 Loading Common Voice Vietnamese dataset...")
dataset = load_dataset("mozilla-foundation/common_voice_17_0", "vi", split="test[:50]")  # test 50 mẫu để thử

# ====== 2. Load Whisper ======
print("🔹 Loading Whisper model and processor...")
processor = WhisperProcessor.from_pretrained(MODEL_NAME)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_NAME).to(DEVICE)

# ====== 3. WER Metric ======
wer_metric = evaluate.load("wer")
cer_metric = evaluate.load("cer")

# ====== 4. Evaluation ======
references = []
predictions = []

for i, sample in enumerate(tqdm(dataset, desc="Evaluating")):
    audio_path = sample["path"]
    ref_text = sample["sentence"]

    # --- Step 1: Filter / denoise ---
    enhanced_path = process_audio(audio_path, save_dir=SAVE_DIR)

    # --- Step 2: Load filtered audio ---
    y, sr = librosa.load(enhanced_path, sr=16000)

    # --- Step 3: Preprocess for Whisper ---
    input_features = processor(y, sampling_rate=sr, return_tensors="pt").input_features.to(DEVICE)

    # --- Step 4: Generate prediction ---
    predicted_ids = model.generate(input_features, task=TASK, language=LANGUAGE)
    pred_text = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]

    predictions.append(pred_text.strip().lower())
    references.append(ref_text.strip().lower())

# ====== 5. Compute Metrics ======
wer = wer_metric.compute(predictions=predictions, references=references)
cer = cer_metric.compute(predictions=predictions, references=references)

print("\n✅ Evaluation Results (after filtering):")
print(f"WER: {wer:.4f}")
print(f"CER: {cer:.4f}")

# ====== 6. Print Results to stdout (instead of saving CSV) ======
print("\n📄 Per-sample results:")
df = pd.DataFrame({"reference": references, "prediction": predictions})
# Print a compact table; for very large evaluations you may want to truncate or stream
print(df.to_string(index=False))

print("\n✅ Evaluation completed — results printed above.")
