"""Download FaceNet512 ONNX model from a public source."""

import os
import sys
import urllib.request

MODEL_URL = "https://huggingface.co/haikalmumtaz/facenet-onnx/resolve/main/facenet.onnx"
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
MODEL_PATH = os.path.join(MODEL_DIR, "facenet512.onnx")


def download():
    os.makedirs(MODEL_DIR, exist_ok=True)

    if os.path.exists(MODEL_PATH):
        print(f"[OK] Model already exists at {MODEL_PATH}")
        return

    print(f"[DL] Downloading FaceNet512 ONNX -> {MODEL_PATH}")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, _progress)
        print(f"\n[OK] Download complete ({os.path.getsize(MODEL_PATH) / 1e6:.1f} MB)")
    except Exception as e:
        print(f"\n[ERR] Download failed: {e}")
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        sys.exit(1)


def _progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    percent = min(downloaded / total_size * 100, 100) if total_size > 0 else 0
    filled = int(percent // 2)
    bar = "#" * filled + "-" * (50 - filled)
    sys.stdout.write(f"\r    [{bar}] {percent:.0f}%")
    sys.stdout.flush()


if __name__ == "__main__":
    download()
