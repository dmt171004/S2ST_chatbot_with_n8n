import os
import numpy as np
import soundfile as sf
from datasets import load_dataset
from tqdm import tqdm
from services.filter_service.denoise import process_audio


def is_silent(audio_array, threshold=0.01):
    """Kiểm tra xem file có phải toàn im lặng/nhiễu không."""
    if audio_array is None or len(audio_array) == 0:
        return True
    return np.mean(np.abs(audio_array)) < threshold


def prepare_dataset(lang="en", max_samples=40):
    """
    Tải dataset Common Voice dạng streaming, lọc ra các file có tiếng nói.
    """
    print("🔹 Đang tải dataset Common Voice (streaming mode)...")
    dataset = load_dataset(
        "mozilla-foundation/common_voice_17_0",
        lang,
        split="test",
        trust_remote_code=True,
        streaming=True
    )

    valid_samples = []
    count = 0

    print(f"🔍 Đang duyệt và lọc {max_samples} mẫu đầu có tiếng nói thực...")

    for sample in dataset:
        try:
            audio = sample["audio"]
            array = audio["array"]
            sr = audio["sampling_rate"]
            dur = len(array) / sr if sr > 0 else 0

            if dur > 1.5 and not is_silent(array):
                valid_samples.append((array, sr))

            count += 1
            if count >= max_samples:
                break
        except Exception as e:
            print(f"⚠️ Bỏ qua 1 mẫu lỗi: {e}")
            continue

    print(f"✅ Tổng số mẫu đã đọc: {count}")
    print(f"✅ Còn lại {len(valid_samples)} file hợp lệ (>=1.5s & có tiếng nói)")

    # Lưu file WAV ra thư mục input_audio
    os.makedirs("./storage/input_audio", exist_ok=True)
    paths = []
    for i, (array, sr) in enumerate(valid_samples[:10]):  # lấy tối đa 10 file để test nhanh
        path = f"./storage/input_audio/sample_{i}.wav"
        sf.write(path, array, sr)
        paths.append(path)

    print(f"📂 Đã lưu {len(paths)} file WAV vào ./storage/input_audio/")
    return paths


def run_all_test():
    print("🚀 Bắt đầu xử lý denoise cho các file thật...")
    audio_paths = prepare_dataset()

    os.makedirs("./storage/output_audio", exist_ok=True)

    for p in tqdm(audio_paths, desc="🔊 Đang xử lý audio"):
        try:
            out_path = process_audio(p, save_dir="./storage/output_audio")
            print(f"✅ Đã xử lý: {out_path}")
        except Exception as e:
            print(f"❌ Lỗi xử lý {p}: {e}")

    print("\n🎉 Hoàn tất! Kiểm tra folder ./storage/output_audio để xem kết quả.")


if __name__ == "__main__":
    run_all_test()
