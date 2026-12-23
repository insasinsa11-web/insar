#!/usr/bin/env bash
# Ставит движок озвучки (Qwen3-TTS, Apache-2.0). Нужны uv, Python 3.11 и ffmpeg, ~8 ГБ места.
# С аргументом --studio дополнительно ставит VoiceStudio (AGPL-3.0).
# Сайты: pypi.org, download.pytorch.org, huggingface.co, us.aws.cdn.hf.co (и github.com для --studio).
set -euo pipefail
ROOT="${VOICE_ROOT:-/home/user/voice}"
STUDIO="${STUDIO_DIR:-/home/user/debpalash/voicestudio}"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
export HF_HUB_DISABLE_XET=1
mkdir -p "$ROOT"

pids=()
for f in torch-2.10.0 torchaudio-2.10.0 torchvision-0.25.0; do
  n="cp311-cp311-manylinux_2_28_x86_64.whl"
  curl -sfL --retry 3 -o "$TMP/$f+cpu-$n" "https://download.pytorch.org/whl/cpu/$f%2Bcpu-$n" & pids+=($!)
done
for p in "${pids[@]}"; do wait "$p"; done

[ -x "$ROOT/.venv/bin/python" ] || uv venv -q --python 3.11 "$ROOT/.venv"
uv pip install -q --python "$ROOT/.venv/bin/python" "$TMP"/torch-*.whl "$TMP"/torchaudio-*.whl qwen-tts==0.1.1 faster-whisper

VOICE_ROOT="$ROOT" "$ROOT/.venv/bin/python" - <<'P'
import os
from huggingface_hub import snapshot_download as dl
m = os.environ["VOICE_ROOT"] + "/models/"
dl("Qwen/Qwen3-TTS-12Hz-1.7B-Base", revision="fd4b254389122332181a7c3db7f27e918eec64e3", local_dir=m + "qwen3-tts-1.7b")
dl("Systran/faster-whisper-small", local_dir=m + "whisper-small")
P

if [ "${1:-}" = "--studio" ]; then
  [ -d "$STUDIO" ] || GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 https://github.com/debpalash/voicestudio "$STUDIO"
  cd "$STUDIO"
  uv sync --frozen --no-dev --no-group cuda --group cpu --python 3.11 \
    --no-install-package torch --no-install-package torchaudio --no-install-package torchvision
  uv pip install -q --python .venv/bin/python --no-deps "$TMP"/*.whl
fi
[ -e "$HOME/.ozvuchka" ] || ln -s "$ROOT" "$HOME/.ozvuchka"
echo "Готово: $ROOT"
