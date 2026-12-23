#!/usr/bin/env python3
"""Ставит движок озвучки в папку .ozvuchka в домашней папке (Windows, macOS, Linux). Повторный запуск безопасен.

uv run --no-project --python 3.11 install.py            модель 1.7B, лучшее качество
uv run --no-project --python 3.11 install.py --small    плюс 0.6B, быстрее и легче
"""
import os, subprocess, sys
from pathlib import Path

for stream in (sys.stdout, sys.stderr):
    stream.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(os.environ.get("VOICE_ROOT", Path.home() / ".ozvuchka"))
PY = ROOT / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
MODELS = {"qwen3-tts-1.7b": ("Qwen/Qwen3-TTS-12Hz-1.7B-Base", "fd4b254389122332181a7c3db7f27e918eec64e3"),
          "qwen3-tts-0.6b": ("Qwen/Qwen3-TTS-12Hz-0.6B-Base", "5d83992436eae1d760afd27aff78a71d676296fc")}


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    if not PY.exists():
        subprocess.run(["uv", "venv", "--python", "3.11", str(ROOT / ".venv")], check=True)
    # --torch-backend=auto сам выбирает сборку под видеокарту NVIDIA или под процессор
    subprocess.run(["uv", "pip", "install", "--python", str(PY), "--torch-backend=auto",
                    "torch==2.10.0", "torchaudio==2.10.0", "qwen-tts==0.1.1", "faster-whisper"], check=True)
    env = {**os.environ, "HF_HUB_DISABLE_XET": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"}
    for name in ["qwen3-tts-1.7b"] + (["qwen3-tts-0.6b"] if "--small" in sys.argv else []):
        repo, rev = MODELS[name]
        subprocess.run([str(PY), "-c", "import sys; from huggingface_hub import snapshot_download as d; "
                        "d(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])", repo, rev,
                        str(ROOT / "models" / name)], check=True, env=env)
    subprocess.run([str(PY), "-c", "import torch; g = torch.cuda.is_available(); "
                    "print('GPU:', torch.cuda.get_device_name(0) if g else 'none, CPU')"], check=True)
    print("Готово. Python для озвучки:", PY)


if __name__ == "__main__":
    main()
